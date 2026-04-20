"""
tests/test_rag_chain.py
------------------------
Basic unit tests for the RAG pipeline.
Run with: pytest tests/
"""

import pytest
from unittest.mock import MagicMock, patch


def test_chunk_documents():
    """Test that chunking splits documents correctly."""
    from src.ingestion import chunk_documents
    from langchain.schema import Document

    # Create a fake long document
    fake_doc = Document(
        page_content="This is a test insurance policy. " * 100,
        metadata={"source": "test.pdf", "page": 1}
    )
    chunks = chunk_documents([fake_doc], chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1, "Long document should be split into multiple chunks"
    for chunk in chunks:
        assert len(chunk.page_content) <= 300, "Chunks should not vastly exceed chunk_size"


def test_query_returns_answer_and_sources():
    """Test that query() returns expected keys."""
    from src.rag_chain import query

    # Mock the chain
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = {
        "answer": "The deductible is $500.",
        "source_documents": [
            MagicMock(
                page_content="Policy section 3.2: The deductible for collision is $500.",
                metadata={"source": "policy.pdf", "page": 3}
            )
        ]
    }

    result = query(mock_chain, "What is the deductible?")

    assert "answer" in result
    assert "sources" in result
    assert result["answer"] == "The deductible is $500."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["page"] == 3


def test_empty_question_raises():
    """API should reject empty questions."""
    import requests

    # This test requires the server to be running
    # Skip if server not available
    try:
        response = requests.post(
            "http://localhost:8000/query",
            json={"question": ""},
            timeout=5
        )
        assert response.status_code == 400
    except requests.exceptions.ConnectionError:
        pytest.skip("API server not running — skipping integration test")
