"""
Unit tests for RAG pipeline components.
Uses mocks to avoid OpenAI API calls in CI.
"""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.ingestion import chunk_pages, extract_pages
from app.schemas import QueryRequest, Source


# ── Ingestion tests ────────────────────────────────────────────────────────

def test_chunk_pages_basic():
    pages = [(1, " ".join(["word"] * 600))]
    chunks = chunk_pages(pages)
    assert len(chunks) > 1
    for page_num, text in chunks:
        assert page_num == 1
        assert len(text.split()) <= 500 + 10  # small tolerance


def test_chunk_pages_short_text():
    pages = [(1, "Short text")]
    chunks = chunk_pages(pages)
    assert len(chunks) == 1
    assert chunks[0][1] == "Short text"


def test_chunk_pages_preserves_page_numbers():
    pages = [(1, " ".join(["a"] * 300)), (2, " ".join(["b"] * 300))]
    chunks = chunk_pages(pages)
    page_nums = {page for page, _ in chunks}
    assert 1 in page_nums
    assert 2 in page_nums


def test_chunk_pages_empty_input():
    assert chunk_pages([]) == []


# ── Schema validation tests ────────────────────────────────────────────────

def test_query_request_valid():
    req = QueryRequest(question="What is the capital of France?")
    assert req.top_k == 5
    assert req.doc_ids is None


def test_query_request_rejects_short_question():
    with pytest.raises(Exception):
        QueryRequest(question="Hi")


def test_query_request_custom_top_k():
    req = QueryRequest(question="Explain machine learning", top_k=10)
    assert req.top_k == 10


def test_source_model():
    src = Source(
        content="Sample text",
        doc_id="abc-123",
        filename="test.pdf",
        page=3,
        score=0.92,
    )
    assert src.page == 3
    assert src.score == 0.92


# ── Generation tests (mocked) ──────────────────────────────────────────────

def test_generate_answer_raises_on_empty_sources():
    from app.generation import generate_answer
    with pytest.raises(ValueError, match="No context"):
        generate_answer("What is X?", [])


@patch("app.generation._get_client")
def test_generate_answer_calls_openai(mock_get_client):
    from app.generation import generate_answer

    mock_client = MagicMock()
    mock_get_client.return_value = mock_client
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="The answer is 42."))]
    )

    sources = [Source(content="Context text", doc_id="x", filename="f.pdf", page=1, score=0.9)]
    answer = generate_answer("What is the answer?", sources)
    assert answer == "The answer is 42."
    mock_client.chat.completions.create.assert_called_once()
