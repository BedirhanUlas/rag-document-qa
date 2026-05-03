"""
Retrieval: embed query → search ChromaDB → return ranked chunks.
"""
import logging
from typing import List, Optional

from openai import OpenAI

from app.config import settings
from app.schemas import Source
from app.vectorstore import query_chunks

logger = logging.getLogger(__name__)
_openai: OpenAI = None


def _get_client() -> OpenAI:
    global _openai
    if _openai is None:
        _openai = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai


def embed_query(question: str) -> List[float]:
    """Embed a single query string.

    Raises:
        RuntimeError: If the OpenAI API call fails.
    """
    client = _get_client()
    try:
        response = client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=[question],
        )
        return response.data[0].embedding
    except Exception as exc:
        raise RuntimeError(f"Query embedding failed: {exc}") from exc


def retrieve(
    question: str,
    top_k: int = settings.TOP_K,
    doc_ids: Optional[List[str]] = None,
) -> List[Source]:
    """Retrieve the most relevant chunks for a question.

    Args:
        question: Natural language question.
        top_k: Number of chunks to return.
        doc_ids: Optional filter — only search within these document IDs.

    Returns:
        List of Source objects ranked by cosine similarity.

    Raises:
        RuntimeError: If embedding or ChromaDB query fails.
    """
    query_embedding = embed_query(question)
    results = query_chunks(query_embedding, top_k=top_k, doc_ids=doc_ids)

    sources = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # ChromaDB cosine distance → similarity score
        score = round(1 - dist, 4)
        sources.append(
            Source(
                content=doc,
                doc_id=meta["doc_id"],
                filename=meta["filename"],
                page=meta["page"],
                score=score,
            )
        )

    logger.info(f"Retrieved {len(sources)} chunks for query (top score: {sources[0].score if sources else 'n/a'})")
    return sources
