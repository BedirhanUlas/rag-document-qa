from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    status: str = "indexed"


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    created_at: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total: int


class DeleteResponse(BaseModel):
    doc_id: str
    message: str


class Source(BaseModel):
    content: str
    doc_id: str
    filename: str
    page: int
    score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_ids: Optional[List[str]] = Field(
        default=None,
        description="Limit search to specific document IDs. Searches all if None.",
    )


class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    question: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    chat_model: str
    indexed_chunks: int
