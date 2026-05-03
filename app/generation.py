"""
Answer generation: build prompt from retrieved context → call LLM → return answer.
"""
import logging
from typing import List

from openai import OpenAI

from app.config import settings
from app.schemas import Source

logger = logging.getLogger(__name__)
_openai: OpenAI = None

SYSTEM_PROMPT = """You are a precise document Q&A assistant.
Answer the question using ONLY the provided context excerpts.
If the context does not contain enough information to answer, say so clearly — do not hallucinate.
Always cite the source page numbers when referencing specific information."""


def _get_client() -> OpenAI:
    global _openai
    if _openai is None:
        _openai = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai


def _build_context(sources: List[Source]) -> str:
    """Format retrieved sources into a numbered context block."""
    parts = []
    for i, src in enumerate(sources, start=1):
        parts.append(
            f"[{i}] Source: {src.filename} (page {src.page})\n{src.content}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(question: str, sources: List[Source]) -> str:
    """Generate a grounded answer from retrieved context.

    Args:
        question: The user's original question.
        sources: Retrieved and ranked context chunks.

    Returns:
        LLM-generated answer string.

    Raises:
        RuntimeError: If the OpenAI API call fails.
        ValueError: If no sources are provided.
    """
    if not sources:
        raise ValueError("No context available to generate an answer.")

    context = _build_context(sources)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    client = _get_client()
    try:
        response = client.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
            max_tokens=1024,
        )
        answer = response.choices[0].message.content.strip()
        logger.info(f"Generated answer ({len(answer)} chars) for: '{question[:60]}...'")
        return answer
    except Exception as exc:
        raise RuntimeError(f"Answer generation failed: {exc}") from exc
