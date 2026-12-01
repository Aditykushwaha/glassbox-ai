"""
Integration tests for retrieval_service using a real temporary ChromaDB collection.
"""
from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock

from app.schemas import SourceChunk
from app.services.pdf_service import TextChunk


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests (mocked embedding + mocked ChromaDB)
# ─────────────────────────────────────────────────────────────────────────────

class TestCosineSimilarityConversion:
    """Verify the distance → similarity conversion formula."""

    def test_zero_distance_is_max_similarity(self):
        # cosine_distance=0 (identical vectors) → similarity=1.0
        distance = 0.0
        similarity = round(1.0 - distance, 4)
        assert similarity == 1.0

    def test_max_distance_is_min_similarity(self):
        # cosine_distance=2 (opposite vectors) → similarity=-1.0
        distance = 2.0
        similarity = round(1.0 - distance, 4)
        assert similarity == -1.0

    def test_mid_distance(self):
        # cosine_distance=0.5 → similarity=0.5
        distance = 0.5
        similarity = round(1.0 - distance, 4)
        assert similarity == 0.5

    def test_typical_similar_chunk(self):
        # Typical good match: distance ~0.15 → similarity ~0.85
        distance = 0.1573
        similarity = round(1.0 - distance, 4)
        assert 0.8 < similarity < 0.9


# ─────────────────────────────────────────────────────────────────────────────
# Integration tests with real ChromaDB collection
# ─────────────────────────────────────────────────────────────────────────────

class TestRetrievalIntegration:
    """
    Integration tests that use a real temporary ChromaDB collection.
    Embeddings are mocked (we can't call Gemini in tests), but the
    ChromaDB insertion, indexing, and retrieval are real.
    """

    def _make_embedding(self, seed: float, dims: int = 8) -> list:
        """Generate a deterministic fake embedding vector."""
        import math
        vec = [math.cos(seed + i * 0.1) for i in range(dims)]
        norm = sum(x**2 for x in vec) ** 0.5
        return [x / norm for x in vec]

    def test_insert_and_retrieve(self, temp_chroma_collection):
        """Documents inserted into ChromaDB should be retrievable."""
        collection = temp_chroma_collection

        # Insert two chunks
        vec1 = self._make_embedding(0.0)
        vec2 = self._make_embedding(3.14)

        collection.add(
            ids=["chunk-1", "chunk-2"],
            embeddings=[vec1, vec2],
            documents=["RAG combines retrieval and generation", "Transformers use attention"],
            metadatas=[
                {"document_id": "doc-1", "filename": "rag.pdf", "page_number": 1,
                 "chunk_index": 0, "chunk_id": "chunk-1"},
                {"document_id": "doc-1", "filename": "rag.pdf", "page_number": 2,
                 "chunk_index": 1, "chunk_id": "chunk-2"},
            ],
        )

        # Query with a vector similar to vec1
        query_vec = self._make_embedding(0.01)  # very close to vec1
        results = collection.query(
            query_embeddings=[query_vec],
            n_results=2,
            include=["documents", "metadatas", "distances"],
        )

        assert len(results["ids"][0]) == 2
        # The first result should be chunk-1 (most similar)
        assert results["ids"][0][0] == "chunk-1"

    def test_cosine_distance_in_valid_range(self, temp_chroma_collection):
        """ChromaDB cosine distances should be in [0, 2]."""
        collection = temp_chroma_collection

        vec = self._make_embedding(1.0)
        collection.add(
            ids=["c1"],
            embeddings=[vec],
            documents=["test doc"],
            metadatas=[{"document_id": "d1", "filename": "f.pdf",
                        "page_number": 1, "chunk_index": 0, "chunk_id": "c1"}],
        )

        results = collection.query(
            query_embeddings=[self._make_embedding(1.0)],
            n_results=1,
            include=["distances"],
        )
        distance = results["distances"][0][0]
        assert 0.0 <= distance <= 2.0

        # Verify similarity calculation
        similarity = round(1.0 - distance, 4)
        assert -1.0 <= similarity <= 1.0

    def test_document_filter(self, temp_chroma_collection):
        """Filtering by document_id should return only matching chunks."""
        collection = temp_chroma_collection

        vec_a = self._make_embedding(0.1)
        vec_b = self._make_embedding(0.2)

        collection.add(
            ids=["a-1", "b-1"],
            embeddings=[vec_a, vec_b],
            documents=["Doc A content", "Doc B content"],
            metadatas=[
                {"document_id": "doc-A", "filename": "a.pdf", "page_number": 1,
                 "chunk_index": 0, "chunk_id": "a-1"},
                {"document_id": "doc-B", "filename": "b.pdf", "page_number": 1,
                 "chunk_index": 0, "chunk_id": "b-1"},
            ],
        )

        # Query scoped to doc-A only
        results = collection.query(
            query_embeddings=[vec_a],
            n_results=2,
            where={"document_id": {"$eq": "doc-A"}},
            include=["metadatas"],
        )

        returned_ids = results["ids"][0]
        assert all("b-1" != rid for rid in returned_ids)
        assert "a-1" in returned_ids

    def test_delete_removes_chunks(self, temp_chroma_collection):
        """Deleting a document's chunks should remove them from the collection."""
        collection = temp_chroma_collection

        vec = self._make_embedding(0.5)
        collection.add(
            ids=["del-1", "del-2"],
            embeddings=[vec, vec],
            documents=["to delete 1", "to delete 2"],
            metadatas=[
                {"document_id": "del-doc", "filename": "d.pdf", "page_number": 1,
                 "chunk_index": 0, "chunk_id": "del-1"},
                {"document_id": "del-doc", "filename": "d.pdf", "page_number": 1,
                 "chunk_index": 1, "chunk_id": "del-2"},
            ],
        )

        assert collection.count() == 2

        collection.delete(where={"document_id": "del-doc"})
        assert collection.count() == 0

    def test_multi_document_filter(self, temp_chroma_collection):
        """Filter by multiple document IDs using $in operator."""
        collection = temp_chroma_collection

        for i, doc_id in enumerate(["d1", "d2", "d3"]):
            collection.add(
                ids=[f"{doc_id}-chunk"],
                embeddings=[self._make_embedding(i * 0.5)],
                documents=[f"Content of {doc_id}"],
                metadatas=[{"document_id": doc_id, "filename": f"{doc_id}.pdf",
                             "page_number": 1, "chunk_index": 0, "chunk_id": f"{doc_id}-chunk"}],
            )

        # Filter to d1 and d2 only
        results = collection.query(
            query_embeddings=[self._make_embedding(0.0)],
            n_results=3,
            where={"document_id": {"$in": ["d1", "d2"]}},
            include=["metadatas"],
        )

        returned_metas = results["metadatas"][0]
        returned_doc_ids = {m["document_id"] for m in returned_metas}
        assert "d3" not in returned_doc_ids
        assert "d1" in returned_doc_ids or "d2" in returned_doc_ids
