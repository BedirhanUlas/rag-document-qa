"""
RAG Document Q&A API

Upload PDF documents, index them into ChromaDB, and query with
natural language. Answers are grounded in retrieved context with
page-level source citations.
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.generation import generate_answer
from app.ingestion import ingest_pdf
from app.retrieval import retrieve
from app.schemas import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.vectorstore import delete_document, list_documents, total_chunks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    settings.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("RAG API startup complete.")
    yield
    logger.info("RAG API shutting down.")


app = FastAPI(
    title="RAG Document Q&A API",
    description=(
        "Upload PDF documents and ask natural language questions. "
        "Answers are grounded in retrieved context with page-level citations. "
        "Powered by OpenAI embeddings + GPT-4o-mini + ChromaDB."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 1)
    logger.info(
        f"[{request_id}] {request.method} {request.url.path} "
        f"→ {response.status_code} ({duration_ms}ms)"
    )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(duration_ms)
    return response


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": str(exc)},
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError):
    logger.error(f"Runtime error on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


@app.get("/", tags=["root"])
def root():
    return {
        "service": "RAG Document Q&A API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    """Service liveness check — returns model config and index size."""
    return HealthResponse(
        status="ok",
        embedding_model=settings.EMBEDDING_MODEL,
        chat_model=settings.CHAT_MODEL,
        indexed_chunks=total_chunks(),
    )


@app.post(
    "/documents/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
    summary="Upload and index a PDF document",
)
async def ingest_document(file: UploadFile = File(...)):
    """Upload a PDF file, chunk it, embed it, and store in ChromaDB.

    - Accepts PDF files up to 20 MB
    - Chunks text at ~500 words with 50-word overlap
    - Embeds using `text-embedding-3-small`
    - Returns a `doc_id` for use in targeted queries
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )

    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {settings.MAX_FILE_SIZE_MB} MB limit.",
        )

    save_path = settings.UPLOAD_DIR / file.filename
    save_path.write_bytes(content)

    try:
        doc_id, chunk_count = ingest_pdf(save_path, file.filename)
    finally:
        save_path.unlink(missing_ok=True)

    return IngestResponse(doc_id=doc_id, filename=file.filename, chunk_count=chunk_count)


@app.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["documents"],
    summary="List all indexed documents",
)
def list_docs():
    """Return a list of all documents currently in the vector index."""
    docs = list_documents()
    return DocumentListResponse(
        documents=[DocumentInfo(**d) for d in docs],
        total=len(docs),
    )


@app.delete(
    "/documents/{doc_id}",
    response_model=DeleteResponse,
    tags=["documents"],
    summary="Remove a document from the index",
)
def delete_doc(doc_id: str):
    """Delete all chunks for a given document ID from ChromaDB."""
    deleted = delete_document(doc_id)
    if deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found in index.",
        )
    return DeleteResponse(doc_id=doc_id, message=f"Deleted {deleted} chunks.")


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["query"],
    summary="Ask a question against indexed documents",
)
def query(request: QueryRequest):
    """Retrieve relevant context and generate a grounded answer.

    - Embeds the question and finds the top-k most similar chunks
    - Feeds context + question to GPT-4o-mini with a strict grounding prompt
    - Returns the answer and the source chunks with page numbers
    """
    t0 = time.perf_counter()

    if total_chunks() == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents indexed. Upload a PDF first via POST /documents/ingest.",
        )

    sources = retrieve(request.question, top_k=request.top_k, doc_ids=request.doc_ids)
    if not sources:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No relevant context found for this question.",
        )

    answer = generate_answer(request.question, sources)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    return QueryResponse(
        answer=answer,
        sources=sources,
        question=request.question,
        latency_ms=latency_ms,
    )
