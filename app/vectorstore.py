"""
ChromaDB wrapper — singleton client shared across requests.
"""
import logging
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings

logger = logging.getLogger(__name__)

_client: Optional[chromadb.PersistentClient] = None
_collection = None


def get_collection():
    """Return the shared ChromaDB collection, initializing on first call."""
    global _client, _collection
    if _collection is None:
        settings.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=str(settings.CHROMA_DIR),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB collection '{settings.COLLECTION_NAME}' ready — {_collection.count()} chunks indexed")
    return _collection


def add_chunks(
    doc_id: str,
    chunks: List[str],
    embeddings: List[List[float]],
    metadatas: List[dict],
) -> None:
    """Add document chunks to the vector store."""
    collection = get_collection()
    ids = [f"{doc_id}__chunk_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)
    logger.info(f"Stored {len(chunks)} chunks for doc_id={doc_id}")


def query_chunks(
    query_embedding: List[float],
    top_k: int,
    doc_ids: Optional[List[str]] = None,
):
    """Retrieve top-k most similar chunks, optionally filtered by doc_id."""
    collection = get_collection()
    where = {"doc_id": {"$in": doc_ids}} if doc_ids else None
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count() or 1),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return results


def delete_document(doc_id: str) -> int:
    """Delete all chunks belonging to a document. Returns number of chunks deleted."""
    collection = get_collection()
    existing = collection.get(where={"doc_id": doc_id})
    if not existing["ids"]:
        return 0
    collection.delete(ids=existing["ids"])
    logger.info(f"Deleted {len(existing['ids'])} chunks for doc_id={doc_id}")
    return len(existing["ids"])


def list_documents() -> List[dict]:
    """Return metadata summary for each unique document in the store."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    all_items = collection.get(include=["metadatas"])
    seen: dict[str, dict] = {}
    for meta in all_items["metadatas"]:
        doc_id = meta["doc_id"]
        if doc_id not in seen:
            seen[doc_id] = {
                "doc_id": doc_id,
                "filename": meta["filename"],
                "chunk_count": 0,
                "created_at": meta.get("created_at", ""),
            }
        seen[doc_id]["chunk_count"] += 1
    return list(seen.values())


def total_chunks() -> int:
    return get_collection().count()
