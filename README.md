# pypdf2-demo-webo

A Q&A system for PDF documents using PyPDF2 for extraction, FAISS for vector storage, and Ollama (GPT-OSS 20B Cloud) for answering questions.

## Features

- PDF text extraction using PyPDF2
- Vector embeddings using HuggingFace (BAAI/bge-small-en-v1.5)
- FAISS vector store for fast similarity search
- Q&A using Ollama GPT-OSS 20B Cloud model
- Handles spelling mistakes and semantic understanding
- Point-wise formatted answers

## Requirements

- Python 3.9+
- Ollama with `gpt-oss:20b-cloud` model installed
- Required Python packages (see installation)

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install PyPDF2 faiss-cpu transformers sentence-transformers requests \
  langchain langchain-community langchain-text-splitters langchain-huggingface \
  langchain-ollama fastapi uvicorn
```

2. Install Ollama model:
```bash
ollama pull gpt-oss:20b-cloud
```

3. Build the vector index (first time only):
```bash
python VectorStoreV2.py
```
This will extract the PDF and create the FAISS index.

## Usage

### Interactive CLI Mode

```bash
python VectorStoreV2.py
```

The script will:
1. Extract text from PDFs using PyPDF2
2. Create vector embeddings and build FAISS index
3. Start interactive Q&A session

Type your questions and get point-wise answers based on the PDF content.

### API Mode

Start the API server:
```bash
python api.py
```

Or with uvicorn:
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

#### API Endpoints

**POST `/query`** - Query the document
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "who was the principal investigator?", "k": 5}'
```

Response:
```json
{
  "answer": "1. Dr. Alpesh Rajput was the Principal Investigator...",
  "relevant_docs": ["...", "..."],
  "processing_time": 2.45
}
```

**GET `/health`** - Check API health
```bash
curl http://localhost:8000/health
```

**GET `/`** - API info
```bash
curl http://localhost:8000/
```

**API Documentation**: Visit `http://localhost:8000/docs` for interactive Swagger UI

## Configuration

- Default LLM: `gpt-oss:20b-cloud` (set via `OLLAMA_MODEL` env var)
- Default embedding: `BAAI/bge-small-en-v1.5` (set via `EMBEDDING_MODEL` env var)
- PDF path: Set in `VectorStoreV2.py` (default: `demo.pdf`)

