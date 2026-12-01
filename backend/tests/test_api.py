"""
API-level integration tests using FastAPI TestClient.
LLM and embedding calls are mocked; ChromaDB is a real in-memory instance.
"""
from __future__ import annotations

import json
import pytest
from unittest.mock import MagicMock, patch


class TestHealthEndpoint:
    def test_health_returns_200(self, test_client):
        with patch("app.services.embedding_service.get_or_create_collection") as mock_col, \
             patch("app.services.embedding_service.load_metadata") as mock_meta:
            mock_collection = MagicMock()
            mock_collection.count.return_value = 42
            mock_col.return_value = mock_collection
            mock_meta.return_value = [{"document_id": "d1"}, {"document_id": "d2"}]

            resp = test_client.get("/api/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert "document_count" in data
            assert "total_chunk_count" in data
            assert isinstance(data["document_count"], int)
            assert isinstance(data["total_chunk_count"], int)


class TestDocumentUpload:
    def test_upload_valid_pdf(self, test_client, sample_pdf_bytes):
        with patch("app.routers.documents.process_pdf") as mock_process, \
             patch("app.routers.documents.ingest_chunks") as mock_ingest, \
             patch("app.routers.documents.add_metadata_record") as mock_meta:

            from app.services.pdf_service import TextChunk
            mock_process.return_value = (
                [TextChunk("c1", "d1", "test.pdf", 1, 0, "text")],
                2,
            )
            mock_ingest.return_value = 1
            mock_meta.return_value = None

            resp = test_client.post(
                "/api/documents/upload",
                files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
                data={"chunk_size": "1000", "chunk_overlap": "150"},
            )
            assert resp.status_code == 201
            data = resp.json()
            assert data["status"] == "success"
            assert "document_id" in data
            assert data["filename"] == "test.pdf"
            assert data["page_count"] == 2

    def test_upload_non_pdf_rejected(self, test_client):
        resp = test_client.post(
            "/api/documents/upload",
            files={"file": ("image.png", b"fake-png-data", "image/png")},
        )
        assert resp.status_code == 400
        assert "PDF" in resp.json()["detail"]

    def test_upload_empty_file_rejected(self, test_client):
        resp = test_client.post(
            "/api/documents/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert resp.status_code == 400

    def test_upload_invalid_chunk_overlap(self, test_client, sample_pdf_bytes):
        resp = test_client.post(
            "/api/documents/upload",
            files={"file": ("test.pdf", sample_pdf_bytes, "application/pdf")},
            data={"chunk_size": "500", "chunk_overlap": "500"},
        )
        assert resp.status_code == 400
        assert "chunk_overlap" in resp.json()["detail"]

    def test_upload_scanned_pdf_rejected(self, test_client, image_only_pdf_bytes):
        with patch("app.routers.documents.process_pdf") as mock_process:
            mock_process.side_effect = ValueError("No extractable text found")
            resp = test_client.post(
                "/api/documents/upload",
                files={"file": ("scanned.pdf", image_only_pdf_bytes, "application/pdf")},
            )
            assert resp.status_code == 400


class TestDocumentList:
    def test_list_documents_returns_array(self, test_client):
        with patch("app.routers.documents.load_metadata") as mock_meta:
            mock_meta.return_value = [
                {"document_id": "d1", "filename": "a.pdf", "page_count": 5,
                 "chunk_count": 20, "chunk_size": 1000, "chunk_overlap": 150,
                 "uploaded_at": "2026-01-01T00:00:00Z"}
            ]
            resp = test_client.get("/api/documents")
            assert resp.status_code == 200
            data = resp.json()
            assert isinstance(data, list)
            assert data[0]["document_id"] == "d1"


class TestDocumentDelete:
    def test_delete_existing_document(self, test_client):
        with patch("app.routers.documents.get_metadata_record") as mock_get, \
             patch("app.routers.documents.delete_document_chunks") as mock_del, \
             patch("app.routers.documents.remove_metadata_record") as mock_rem:

            mock_get.return_value = {"document_id": "d1", "filename": "a.pdf"}
            mock_del.return_value = 15
            mock_rem.return_value = True

            resp = test_client.delete("/api/documents/d1")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "deleted"
            assert data["chunks_removed"] == 15

    def test_delete_nonexistent_document_returns_404(self, test_client):
        with patch("app.routers.documents.get_metadata_record") as mock_get:
            mock_get.return_value = None
            resp = test_client.delete("/api/documents/nonexistent-id")
            assert resp.status_code == 404


class TestChatEndpoint:
    def _make_state(self):
        from app.schemas import EvaluationResult, SourceChunk
        return {
            "query": "What is RAG?",
            "top_k": 5,
            "document_ids": None,
            "route": "RETRIEVAL",
            "route_reason": "Document question",
            "retrieved_chunks": [
                SourceChunk(
                    chunk_id="c1", document_id="d1", filename="test.pdf",
                    page_number=1, text="RAG content", cosine_similarity=0.87,
                )
            ],
            "answer": "RAG stands for Retrieval Augmented Generation.",
            "evaluation": EvaluationResult(
                status="Grounded", score=4, reason="Supported.",
                supported_claims=["RAG"], unsupported_claims=[], citation_ids=["c1"],
            ),
            "tools_called": ["classify_query", "retrieve_documents", "answer_generation", "grounding_evaluation"],
            "latency": {"retrieval_ms": 100.0, "generation_ms": 800.0,
                        "evaluation_ms": 400.0, "total_ms": 1310.0},
            "error": None,
        }

    def test_chat_valid_request(self, test_client):
        with patch("app.routers.chat.run_agent") as mock_agent, \
             patch("app.routers.chat.load_metadata") as mock_meta:

            mock_meta.return_value = []
            mock_agent.return_value = self._make_state()

            resp = test_client.post(
                "/api/chat",
                json={"query": "What is RAG?"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "answer" in data
            assert "route" in data
            assert "latency" in data
            assert data["route"] == "RETRIEVAL"

    def test_chat_empty_query_rejected(self, test_client):
        resp = test_client.post("/api/chat", json={"query": ""})
        assert resp.status_code == 422

    def test_chat_query_too_long_rejected(self, test_client):
        resp = test_client.post("/api/chat", json={"query": "A" * 2001})
        assert resp.status_code == 422

    def test_chat_empty_document_ids_rejected(self, test_client):
        resp = test_client.post(
            "/api/chat",
            json={"query": "What is RAG?", "document_ids": []},
        )
        assert resp.status_code == 422

    def test_chat_top_k_out_of_range_rejected(self, test_client):
        resp = test_client.post(
            "/api/chat",
            json={"query": "What is RAG?", "top_k": 25},
        )
        assert resp.status_code == 422

    def test_chat_response_has_all_fields(self, test_client):
        with patch("app.routers.chat.run_agent") as mock_agent, \
             patch("app.routers.chat.load_metadata") as mock_meta:

            mock_meta.return_value = []
            mock_agent.return_value = self._make_state()

            resp = test_client.post("/api/chat", json={"query": "Test question"})
            data = resp.json()

            # Verify all required fields are present
            assert "answer" in data
            assert "route" in data
            assert "route_reason" in data
            assert "tools_called" in data
            assert "retrieved_sources" in data
            assert "latency" in data
            assert "retrieval_ms" in data["latency"]
            assert "generation_ms" in data["latency"]
            assert "evaluation_ms" in data["latency"]
            assert "total_ms" in data["latency"]
