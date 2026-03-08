# Local RAG: Production Grade

A fully local, modular framework that ingests your documents, indexes them in Weaviate, and answers questions using Llama 2 – all without any cloud dependencies.Provides a modular pipeline for ingesting local documents, indexing them in Weaviate, and answering questions using a local LLM (Llama 2).

## Features

- **Ingestion**: Uses `unstructured-ingest` to extract text from PDFs and other documents.
- **Chunking & Embeddings**: Splits documents into chunks and computes embeddings with `sentence-transformers`.
- **Vector Database**: Stores chunks in Weaviate (local Docker container).
- **Retrieval**: LangChain + Weaviate for similarity search.
- **Generation**: Local Llama 2 model via `llama-cpp-python`.
- **API**: Optional FastAPI server for remote queries.

## Project Structure
```text

├── app/
│ ├── api/               # FastAPI endpoints
│ ├── rag/               # RAG pipeline (embeddings, retriever, generator)
│ └── ingestion/         # Document loading, chunking, indexing
├── scripts/             # Utility scripts (ingest, download model)
├── docker/              # Docker Compose for Weaviate
├── data/                # Raw and processed documents
├── models/              # LLM model files
├── tests/               # (future)
├── .env                 # Environment variables
├── requirements.txt
└── README.md

```

## Setup

1. Clone repo

 ```bash
 git clone shrisha-rao/local-rag-app
 cd local-rag-app
 ```
 
2. Make `setup.sh` script executable and run it:
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```

## Run the Dashboard

1. Start Weaviate
   ```bash
   cd docker
   docker-compose up -d
   cd ..
   ```
   
2. Launch the Streamlit app
   ```bash
   streamlit run app/dashboard.py
   ```
3. Acces dashboard at: http://localhost:8501


## Configuration

All settings are managed via environment variables (see .env.example). You can override them in a .env file or directly in your shell.

## Notes

 - The embedding model (all-MiniLM-L6-v2) runs on CPU by default; set DEVICE=cuda or mps in .env for acceleration.

 - For GPU‑accelerated LLM inference, ensure llama-cpp-python is installed with the appropriate backend (e.g., CMAKE_ARGS="-DLLAMA_METAL=on" on Apple Silicon).

 - The ingestion script expects unstructured-ingest to be available in your PATH (installed via pip).
 
 
 
