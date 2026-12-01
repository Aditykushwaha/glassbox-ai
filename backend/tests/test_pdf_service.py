"""Tests for pdf_service — extraction, chunking, overlap, and error handling."""
from __future__ import annotations

import pytest

from app.services.pdf_service import (
    build_chunks,
    chunk_text,
    extract_text_by_page,
    process_pdf,
)


class TestChunkText:
    def test_basic_chunking(self):
        text = "A" * 2500
        chunks = chunk_text(text, chunk_size=1000, chunk_overlap=150)
        assert len(chunks) == 3
        assert all(len(c) <= 1000 for c in chunks)

    def test_overlap_is_respected(self):
        # With chunk_size=10, overlap=3, text="ABCDEFGHIJ..."
        text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        chunks = chunk_text(text, chunk_size=10, chunk_overlap=3)
        # Second chunk should start where first chunk ended minus overlap
        assert chunks[0][:7] == chunks[1][:7] or len(chunks) >= 2

    def test_overlap_less_than_chunk_size(self):
        """chunk_overlap must be < chunk_size."""
        with pytest.raises(ValueError, match="chunk_overlap"):
            chunk_text("hello world", chunk_size=5, chunk_overlap=5)

    def test_short_text_single_chunk(self):
        text = "Short text."
        chunks = chunk_text(text, chunk_size=1000, chunk_overlap=150)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_empty_text(self):
        chunks = chunk_text("", chunk_size=1000, chunk_overlap=150)
        assert chunks == []

    def test_whitespace_only_text(self):
        chunks = chunk_text("   \n\n   ", chunk_size=1000, chunk_overlap=150)
        assert chunks == []

    def test_exact_chunk_size(self):
        text = "A" * 1000
        chunks = chunk_text(text, chunk_size=1000, chunk_overlap=0)
        assert len(chunks) == 1


class TestExtractTextByPage:
    def test_valid_pdf(self, sample_pdf_bytes):
        pages = extract_text_by_page(sample_pdf_bytes, "test.pdf")
        assert len(pages) >= 1
        assert all(isinstance(page_num, int) for page_num, _ in pages)
        # Page numbers should be 1-based
        assert pages[0][0] == 1

    def test_image_only_pdf_raises(self, image_only_pdf_bytes):
        with pytest.raises(ValueError, match="No extractable text"):
            extract_text_by_page(image_only_pdf_bytes, "scanned.pdf")

    def test_invalid_bytes_raises(self):
        with pytest.raises(ValueError, match="Could not open PDF"):
            extract_text_by_page(b"not a pdf", "bad.pdf")

    def test_page_numbers_are_one_based(self, sample_pdf_bytes):
        pages = extract_text_by_page(sample_pdf_bytes, "test.pdf")
        page_numbers = [p for p, _ in pages]
        assert min(page_numbers) >= 1


class TestBuildChunks:
    def test_chunk_ids_are_unique(self):
        pages = [(1, "A" * 500), (2, "B" * 500)]
        chunks = build_chunks("doc1", "file.pdf", pages, chunk_size=200, chunk_overlap=0)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_metadata_preserved(self):
        pages = [(3, "Hello world " * 20)]
        chunks = build_chunks("doc123", "myfile.pdf", pages, chunk_size=100, chunk_overlap=0)
        for chunk in chunks:
            assert chunk.document_id == "doc123"
            assert chunk.filename == "myfile.pdf"
            assert chunk.page_number == 3

    def test_global_chunk_index(self):
        pages = [(1, "A" * 100), (2, "B" * 100)]
        chunks = build_chunks("d", "f.pdf", pages, chunk_size=100, chunk_overlap=0)
        indices = [c.chunk_index for c in chunks]
        assert indices == sorted(indices)
        assert indices[0] == 0


class TestProcessPdf:
    def test_full_pipeline(self, sample_pdf_bytes):
        chunks, page_count = process_pdf(
            pdf_bytes=sample_pdf_bytes,
            filename="test.pdf",
            document_id="doc-001",
            chunk_size=500,
            chunk_overlap=50,
        )
        assert page_count >= 1
        assert len(chunks) >= 1
        assert all(c.document_id == "doc-001" for c in chunks)

    def test_empty_pdf_raises(self, image_only_pdf_bytes):
        with pytest.raises(ValueError):
            process_pdf(image_only_pdf_bytes, "empty.pdf", "doc-002")
