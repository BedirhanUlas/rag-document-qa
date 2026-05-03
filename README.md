# RAG Document Q&A API

Production-ready Retrieval-Augmented Generation (RAG) API — upload PDF documents and ask natural language questions. Answers are grounded in retrieved context with **page-level source citations**.

Powered by **OpenAI embeddings + GPT-4o-mini** for generation and **ChromaDB** for vector storage. Served via **FastAPI** and containerized with Docker.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Client                               │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Application                        │
│                                                              │
│  POST /documents/ingest          POST /query                 │
│  ┌──────────────────────┐   ┌──────────────────────────┐    │
│  │  1. Parse PDF        │   │  1. Embed question        │    │
│  │  2. Chunk text       │   │  2. ChromaDB top-k search │    │
│  │  3. Embed chunks     │   │  3. Build context prompt  │    │
│  │  4. Store in Chroma  │   │  4. GPT-4o-mini generate  │    │
│  └──────────────────────┘   └──────────────────────────┘    │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  ChromaDB (persistent vector store, cosine similarity) │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
  OpenAI API
  text-embedding-3-small  ·  gpt-4o-mini
```

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI |
| Vector Store | ChromaDB (persistent, cosine similarity) |
| Embeddings | OpenAI `text-embedding-3-small` |
| LLM | OpenAI `gpt-4o-mini` |
| PDF Parsing | pdfplumber |
| Data Validation | Pydantic v2 |
| Server | Uvicorn (ASGI) |
| Containerization | Docker + Docker Compose |
| Testing | pytest |
| CI | GitHub Actions |
| Language | Python 3.11 |

## Quick Start

### Option 1: Docker (recommended)

```bash
git clone https://github.com/BedirhanUlas/rag-document-qa.git
cd rag-document-qa
echo "OPENAI_API_KEY=sk-..." > .env
docker-compose up --build
```

### Option 2: Local

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
uvicorn app.main:app --reload --port 8000
```

API: http://localhost:8000 · Docs: http://localhost:8000/docs

## API Reference

### `POST /documents/ingest`

Upload and index a PDF file.

```bash
curl -X POST http://localhost:8000/documents/ingest \
  -F "file=@report.pdf"
```

```json
{
  "doc_id": "3f7a1b2c-...",
  "filename": "report.pdf",
  "chunk_count": 47,
  "status": "indexed"
}
```

### `POST /query`

Ask a natural language question.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the key findings of the study?", "top_k": 5}'
```

```json
{
  "answer": "The study found three key outcomes: ...",
  "question": "What were the key findings of the study?",
  "latency_ms": 1243.7,
  "sources": [
    {
      "content": "The primary finding was...",
      "doc_id": "3f7a1b2c-...",
      "filename": "report.pdf",
      "page": 4,
      "score": 0.921
    }
  ]
}
```

### `GET /documents`

List all indexed documents.

### `DELETE /documents/{doc_id}`

Remove a document from the index.

### `GET /health`

```json
{
  "status": "ok",
  "embedding_model": "text-embedding-3-small",
  "chat_model": "gpt-4o-mini",
  "indexed_chunks": 312
}
```

## Project Structure

```
rag-document-qa/
├── app/
│   ├── main.py          # FastAPI routes + middleware
│   ├── config.py        # Settings (models, chunk size, paths)
│   ├── ingestion.py     # PDF parsing, chunking, embedding
│   ├── retrieval.py     # Query embedding + ChromaDB search
│   ├── generation.py    # Prompt building + GPT-4o-mini call
│   ├── vectorstore.py   # ChromaDB CRUD wrapper
│   └── schemas.py       # Pydantic request/response models
├── tests/
│   └── test_pipeline.py # Unit tests (mocked OpenAI)
├── .github/workflows/
│   └── ci.yml           # GitHub Actions CI
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Running Tests

```bash
OPENAI_API_KEY=sk-test pytest tests/ -v
```

## Use Cases

- **Research** — query academic papers, technical reports
- **Legal** — search contracts and legal documents
- **Finance** — extract insights from earnings reports
- **Internal knowledge base** — company policy and documentation Q&A

## License

MIT

## Author

**Bedirhan Ulas** — Data Scientist & ML Engineer  
[LinkedIn](https://www.linkedin.com/in/bedirhan-ulas) · [GitHub](https://github.com/BedirhanUlas)
