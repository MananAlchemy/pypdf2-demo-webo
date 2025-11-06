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
pip install PyPDF2 faiss-cpu transformers sentence-transformers requests \
  langchain langchain-community langchain-text-splitters langchain-huggingface \
  langchain-ollama
```

2. Install Ollama model:
```bash
ollama pull gpt-oss:20b-cloud
```

## Usage

```bash
python VectorStoreV2.py
```

The script will:
1. Extract text from PDFs using PyPDF2
2. Create vector embeddings and build FAISS index
3. Start interactive Q&A session

Type your questions and get point-wise answers based on the PDF content.

## Configuration

- Default LLM: `gpt-oss:20b-cloud` (set via `OLLAMA_MODEL` env var)
- Default embedding: `BAAI/bge-small-en-v1.5` (set via `EMBEDDING_MODEL` env var)
- PDF path: Set in `VectorStoreV2.py` (default: `demo.pdf`)

