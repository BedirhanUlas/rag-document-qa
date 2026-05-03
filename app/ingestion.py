"""
Document ingestion pipeline: PDF → chunks → embeddings → ChromaDB.
"""
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import pdfplumber
from openai import OpenAI

from app.config import settings
from app.vectorstore import add_chunks

logger = logging.getLogger(__name__)
_openai: OpenAI = None


def _get_client() -> OpenAI:
    global _openai
    if _openai is None:
        _openai = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai


def extract_pages(pdf_path: Path) -> List[Tuple[int, str]]:
    """Extract (page_number, text) tuples from a PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of (page_number, text) tuples — 1-indexed pages.

    Raises:
        ValueError: If PDF has no extractable text.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append((i, text))

    if not pages:
        raise ValueError("PDF contains no extractable text (may be scanned/image-only).")

    logger.info(f"Extracted text from {len(pages)} pages out of {i} total")
    return pages


def chunk_pages(pages: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """Split page text into overlapping chunks.

    Args:
        pages: List of (page_number, text) from extract_pages.

    Returns:
        List of (page_number, chunk_text) tuples.
    """
    chunks = []
    size = settings.CHUNK_SIZE
    overlap = settings.CHUNK_OVERLAP

    for page_num, text in pages:
        words = text.split()
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunk = " ".join(words[start:end])
            if chunk:
                chunks.append((page_num, chunk))
            if end == len(words):
                break
            start += size - overlap

    logger.info(f"Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts using OpenAI embeddings.

    Batches requests to stay within API limits.

    Args:
        texts: List of strings to embed.

    Returns:
        List of embedding vectors (same order as input).

    Raises:
        RuntimeError: If the OpenAI API call fails.
    """
    client = _get_client()
    all_embeddings = []
    batch_size = settings.MAX_BATCH_SIZE

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            response = client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])
        except Exception as exc:
            raise RuntimeError(f"Embedding API failed on batch {i // batch_size}: {exc}") from exc

    return all_embeddings


def ingest_pdf(pdf_path: Path, filename: str) -> Tuple[str, int]:
    """Full ingestion pipeline: parse → chunk → embed → store.

    Args:
        pdf_path: Local path to the uploaded PDF.
        filename: Original filename (stored in metadata).

    Returns:
        (doc_id, chunk_count) tuple.

    Raises:
        ValueError: If PDF has no extractable text.
        RuntimeError: If embedding or storage fails.
    """
    doc_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    pages = extract_pages(pdf_path)
    chunks = chunk_pages(pages)

    texts = [text for _, text in chunks]
    embeddings = embed_texts(texts)

    metadatas = [
        {
            "doc_id": doc_id,
            "filename": filename,
            "page": page_num,
            "created_at": created_at,
        }
        for page_num, _ in chunks
    ]

    add_chunks(doc_id, texts, embeddings, metadatas)
    return doc_id, len(chunks)
