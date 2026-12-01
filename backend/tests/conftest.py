"""
GlassBox AI — Shared Test Fixtures

Provides reusable fixtures for unit and integration tests.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest

# Ensure backend/ is on the Python path when running tests from backend/
sys.path.insert(0, str(Path(__file__).parent.parent))

# Set dummy env vars before any app import so Settings() doesn't fail
os.environ.setdefault("GEMINI_API_KEY", "test-api-key")
os.environ.setdefault("GEMINI_MODEL", "gemini-3.5-flash-lite")
os.environ.setdefault("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")
os.environ.setdefault("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")


# ─────────────────────────────────────────────────────────────────────────────
# Real temporary ChromaDB collection fixture (integration tests)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def temp_chroma_collection():
    """
    A real ChromaDB PersistentClient collection backed by a temp directory.
    Used for integration tests that verify actual insertion and retrieval.
    Automatically cleaned up after the test.
    """
    import chromadb

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        client = chromadb.PersistentClient(path=tmpdir)
        collection = client.get_or_create_collection(
            name="test_collection",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        yield collection
        # Explicitly close/reset the client so HNSW file handles are released
        try:
            client.reset()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI TestClient
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def test_client():
    """FastAPI TestClient with mocked Gemini calls."""
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


# ─────────────────────────────────────────────────────────────────────────────
# Sample PDF bytes
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """
    Generate a minimal valid PDF containing extractable text.
    Uses PyMuPDF to create an in-memory PDF so tests don't need file I/O.
    """
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "GlassBox AI test document page 1.")
    page2 = doc.new_page()
    page2.insert_text((50, 50), "This is page two. Retrieval Augmented Generation (RAG) explained.")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def image_only_pdf_bytes() -> bytes:
    """Create a PDF with no extractable text (image-only / scanned simulation)."""
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()  # Blank page — no text inserted
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes
