import os, time
t1 = time.time()

from PyPDF2 import PdfReader

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain.schema import Document
from langchain.prompts import PromptTemplate

import requests
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

print("Loading libraries took:", round(time.time() - t1, 2), "seconds")

# ------------------------
# LLM and embedding configuration
# ------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip('/')
# Use local embeddings for stability (no Ollama crashes)
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
LLM_SERVICE = "ollama"

print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
print("✅ Embedding model ready in", round(time.time() - t1, 2), "seconds")


CHUNK_SIZE = 1500       # in characters
CHUNK_OVERLAP = 200     # in characters
VECTOR_DB_DIR = "faiss_index"

# ------------------------
# Add document to FAISS
# ------------------------
def add_document(doc_path):
    print(f"Reading: {doc_path}")
    
    if doc_path.endswith(".pdf"):
        # PyPDF2-only extraction
        reader = PdfReader(doc_path)
        text = "\n".join([(page.extract_text() or "") for page in reader.pages])
    else:
        loader = TextLoader(doc_path)
        text = loader.load()[0].page_content

    # Simple character-based splitter (no external tokenizer)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )

    chunks = splitter.split_text(text)

    print(f"Splitting into {len(chunks)} chunks...")

    # Attach metadata to each chunk
    docs = [
        Document(page_content=chunk, metadata={"source": doc_path, "chunk_id": i})
        for i, chunk in enumerate(chunks)
    ]

    # Create and save FAISS vector store (local embeddings are stable)
    print(f"Creating vector embeddings for {len(docs)} chunks...")
    vector_store = FAISS.from_documents(docs, embedding_model)
    vector_store.save_local(VECTOR_DB_DIR)
    print("✅ Saved to FAISS vector store.")


# ------------------------
# Validate configuration
# ------------------------
def validate_config():
    # Validate Ollama LLM (embeddings are local, no Ollama needed)
    base_url = OLLAMA_BASE_URL
    model = os.getenv("OLLAMA_MODEL", "gpt-oss:20b-cloud")
    print(f"🔍 Checking Ollama model: {model}")
    try:
        res = requests.get(f"{base_url}/api/tags", timeout=5)
        if res.status_code != 200:
            raise ValueError("Ollama server is not healthy or model unavailable", res.text)
        models = res.json().get("models", [])
        available_models = [m.get("name") for m in models]
        if model not in available_models:
            pull_cmd = f"ollama pull {model}"
            raise ValueError(
                f"LLM model '{model}' not found on Ollama server. Available models: {available_models}. "
                f"Run: {pull_cmd} or set OLLAMA_MODEL to an installed model."
            )
        print(f"✅ Ollama server is healthy and LLM model '{model}' is available.")
    except requests.exceptions.RequestException as e:
        raise ConnectionError(f"Failed to connect to Ollama server at {base_url}. Make sure Ollama is running. Error: {str(e)}")


# ------------------------
# Get LLM
# ------------------------
def get_llm():
    # Use ChatOllama with GPT-OSS 20B Cloud model
    model_name = os.getenv("OLLAMA_MODEL", "gpt-oss:20b-cloud")
    return ChatOllama(
        base_url=OLLAMA_BASE_URL,
        model=model_name,
        temperature=0.4,
        num_ctx=4096,  # Context window
    )

# ------------------------
# Ask LLM
# ------------------------
def ask_llm(prompt, context):
    # ✅ Get LLM based on selected service
    llm = get_llm()

    # ✅ Prompt Template
    prompt_template = PromptTemplate(
        template="""You are a Document AI assistant. Use only the information present in the Context to answer.

Handle the user's question robustly:
- Treat minor spelling mistakes and typos in the question as if they were correctly spelled; infer the intended words.
- Use semantic understanding (paraphrases/synonyms) to find relevant details in the Context.
- Never use external knowledge or invent facts.

If no relevant information is available, respond exactly with:
"I'm sorry, I couldn't find any relevant information to answer your question based on the available documents."

Answer format (strict):
- Return a short, point-wise answer using numbered points (1., 2., 3., ...).
- Keep each point brief and focused on a single fact.
- If the answer is a single fact, return just one numbered point.
- Prefer precise values (names, dates, quantities, responsibilities, locations) when present in the Context.
- Do not repeat the question. Do not add disclaimers beyond the required message above.

Context:
{context}

Question: {question}""",
        input_variables=["context", "question"]
    )

    # Combine prompt + LLM using LCEL
    chain = prompt_template | llm

    # Inputs for the chain
    inputs = {"context": context, "question": prompt}

    # Track time
    start_time = time.time()
    first_token_time = None
    output = ""

    print("🧠 Answer (streaming):\n")

    try:
        for chunk in chain.stream(inputs):
            if first_token_time is None:
                first_token_time = time.time()
                print("⏱️ First token in:", round(first_token_time - start_time, 2), "seconds")
            
            # Handle ChatOllama response (AIMessage objects)
            if hasattr(chunk, 'content'):
                chunk_str = chunk.content
            elif isinstance(chunk, dict) and 'content' in chunk:
                chunk_str = chunk['content']
            elif isinstance(chunk, str):
                chunk_str = chunk
            else:
                chunk_str = str(chunk)
            
            print(chunk_str, end="", flush=True)
            output += chunk_str
    except Exception as e:
        print(f"\n❌ Error generating response: {str(e)}")
        raise

    end_time = time.time()
    print(f"\n\n⏱️ Total time: {round(end_time - start_time, 2)} seconds")

    return output.strip()

# ------------------------
# Main interaction loop
# ------------------------
def chat_with_docs():
    print("🔄 Loading vector store...")
    db = FAISS.load_local(VECTOR_DB_DIR, embedding_model, allow_dangerous_deserialization=True)

    print("✅ Ready. Type your questions (or 'exit'):\n")

    try:
        while True:
            user_input = input(">> ")
            if user_input.lower() in ["exit", "quit"]:
                break

            relevant_docs = db.similarity_search(user_input, k=5)

            content = "\n\n".join([doc.page_content for doc in relevant_docs])

            print("\n🔍 Relevant documents:\n", content)
            _ = ask_llm(user_input, content)

    except KeyboardInterrupt:
        print("\n👋 Exiting...")

# ------------------------
# Run this block to initialize
# ------------------------
if __name__ == "__main__":
    if not os.path.exists(VECTOR_DB_DIR):
        add_document("/Users/manansonpal/Desktop/Webo Demo (manan)/demo.pdf")

    # ✅ Validate configuration
    validate_config()

    chat_with_docs()