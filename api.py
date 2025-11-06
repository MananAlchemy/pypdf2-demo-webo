from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import os
import time

# Import functions from VectorStoreV2
from VectorStoreV2 import (
    embedding_model,
    VECTOR_DB_DIR,
    validate_config,
    get_llm
)
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate

app = FastAPI(
    title="PDF Q&A API",
    description="API for querying PDF documents using vector search and LLM",
    version="1.0.0"
)

# Global variables
db = None
llm = None

class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = 5  # Number of relevant documents to retrieve

class QueryResponse(BaseModel):
    answer: str
    relevant_docs: list
    processing_time: float

@app.on_event("startup")
async def startup_event():
    """Initialize the vector store and LLM on startup"""
    global db, llm
    
    print("🚀 Starting API server...")
    
    # Validate Ollama configuration
    validate_config()
    
    # Load vector store
    print("🔄 Loading vector store...")
    if not os.path.exists(VECTOR_DB_DIR):
        raise Exception(f"Vector store not found at {VECTOR_DB_DIR}. Please run VectorStoreV2.py first to build the index.")
    
    db = FAISS.load_local(VECTOR_DB_DIR, embedding_model, allow_dangerous_deserialization=True)
    print("✅ Vector store loaded")
    
    # Initialize LLM
    llm = get_llm()
    print("✅ LLM initialized")
    print("✅ API ready to accept queries")

def ask_llm(prompt: str, context: str) -> str:
    """Ask LLM with past tense prompt for historical study data"""
    
    prompt_template = PromptTemplate(
        template="""You are a Document AI assistant analyzing a completed clinical study. Use only the information present in the Context to answer. The study was conducted in the past, so frame all answers in past tense.

Handle the user's question robustly:
- Treat minor spelling mistakes and typos as if correctly spelled; infer intended words.
- Use semantic understanding (paraphrases/synonyms) to find relevant details.
- Never use external knowledge or invent facts.
- Remember: This was a completed study, so use past tense (was, were, conducted, performed, etc.).

If no relevant information is available, respond exactly with:
"I'm sorry, I couldn't find any relevant information to answer your question based on the available documents."

Answer format (strict):
- Return a well-written, point-wise answer using numbered points (1., 2., 3., ...).
- Write in past tense since the study was completed.
- Keep each point brief and focused on a single fact.
- If the answer is a single fact, return just one numbered point.
- Prefer precise values (names, dates, quantities, responsibilities, locations) when present.
- Write professionally and clearly.
- Do not repeat the question. Do not add disclaimers beyond the required message above.

Context:
{context}

Question: {question}""",
        input_variables=["context", "question"]
    )
    
    # Create chain
    chain = prompt_template | llm
    
    # Inputs
    inputs = {"context": context, "question": prompt}
    
    # Get response
    start_time = time.time()
    output = ""
    
    try:
        for chunk in chain.stream(inputs):
            # Handle ChatOllama response
            if hasattr(chunk, 'content'):
                chunk_str = chunk.content
            elif isinstance(chunk, dict) and 'content' in chunk:
                chunk_str = chunk['content']
            elif isinstance(chunk, str):
                chunk_str = chunk
            else:
                chunk_str = str(chunk)
            
            output += chunk_str
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")
    
    return output.strip()

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "PDF Q&A API is running",
        "vector_store_loaded": db is not None,
        "llm_initialized": llm is not None
    }

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """
    Query the PDF document and get an answer
    
    - **query**: The question to ask about the document
    - **k**: Number of relevant document chunks to retrieve (default: 5)
    """
    if db is None or llm is None:
        raise HTTPException(status_code=503, detail="Service not initialized. Please wait for startup to complete.")
    
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    start_time = time.time()
    
    try:
        # Search for relevant documents
        relevant_docs = db.similarity_search(request.query, k=request.k)
        
        # Extract content
        content = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Get answer from LLM
        answer = ask_llm(request.query, content)
        
        processing_time = round(time.time() - start_time, 2)
        
        return QueryResponse(
            answer=answer,
            relevant_docs=[doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content 
                          for doc in relevant_docs],
            processing_time=processing_time
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "vector_store": "loaded" if db is not None else "not loaded",
        "llm": "initialized" if llm is not None else "not initialized"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

