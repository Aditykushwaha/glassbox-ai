"""
Tests for local intent fast-path, Gemini retry/fallback resilience,
chunk preservation on generation failure, structured chat errors, and health routes.
"""
from __future__ import annotations

import types
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.routers import chat as chat_router
from app.schemas import EvaluationResult, SourceChunk
from app.services import agent_graph, evaluator


class _Fake503Error(Exception):
    def __init__(self, message: str = "503 UNAVAILABLE. {'error': {'code': 503, 'status': 'UNAVAILABLE'}}"):
        super().__init__(message)
        self.code = 503


class _Fake404Error(Exception):
    def __init__(self, message: str = "404 NOT_FOUND. {'error': {'code': 404, 'status': 'NOT_FOUND'}}"):
        super().__init__(message)
        self.code = 404


class _Fake400Error(Exception):
    def __init__(self, message: str = "400 INVALID_ARGUMENT"):
        super().__init__(message)
        self.code = 400


class TestChatAndAgentResilience(unittest.TestCase):
    def setUp(self):
        self.sample_chunk = SourceChunk(
            chunk_id="chunk-1",
            document_id="doc1",
            filename="resume.pdf",
            page_number=1,
            cosine_similarity=0.89,
            text="Built GlassBox AI using FastAPI, LangGraph, Gemini, and ChromaDB.",
        )
        self.client = TestClient(app)

    def test_local_intent_greeting_skips_llm_classifier(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = types.SimpleNamespace(
            text="Hello! How can I help?"
        )

        with patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc1"}]):
            result = agent_graph.run_agent("hi")

        self.assertEqual(result["route"], "DIRECT")
        self.assertIn("Local intent detection", result["route_reason"])
        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    def test_local_intent_calculator_skips_llm_classifier(self):
        mock_client = MagicMock()
        with patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc1"}]):
            result = agent_graph.run_agent("2 + 2")

        self.assertEqual(result["route"], "CALCULATOR")
        self.assertEqual(mock_client.models.generate_content.call_count, 0)

    def test_local_intent_document_query_prefers_retrieval_when_docs_uploaded(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = types.SimpleNamespace(
            text="GlassBox AI is listed in your resume (Source: resume.pdf, Page 1)."
        )
        mock_retrieve = MagicMock(return_value=([self.sample_chunk], 15.2))
        mock_eval = MagicMock(return_value=(EvaluationResult(status="Grounded", score=5, reason="Supported."), 8.0))

        with patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc1"}]), \
             patch.object(agent_graph, "retrieve_chunks", mock_retrieve), \
             patch.object(agent_graph, "evaluate_grounding", mock_eval):
            result = agent_graph.run_agent("resume projects")

        self.assertEqual(result["route"], "RETRIEVAL")
        self.assertEqual(mock_retrieve.call_count, 1)
        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertEqual(len(result["retrieved_chunks"]), 1)

    def test_classifier_503_falls_back_to_retrieval_when_docs_uploaded(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _Fake503Error(),
            _Fake503Error(),
            types.SimpleNamespace(text="Grounded answer from document."),
        ]
        mock_retrieve = MagicMock(return_value=([self.sample_chunk], 11.0))
        mock_eval = MagicMock(return_value=(EvaluationResult(status="Grounded", score=5, reason="Supported."), 5.0))

        with patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc1"}]), \
             patch.object(agent_graph, "retrieve_chunks", mock_retrieve), \
             patch.object(agent_graph, "evaluate_grounding", mock_eval), \
             patch.object(agent_graph.time, "sleep") as mock_sleep:
            result = agent_graph.run_agent("explain Kirchhoff voltage law")

        self.assertEqual(result["route"], "RETRIEVAL")
        self.assertIn("GEMINI_UNAVAILABLE", result["route_reason"])
        self.assertNotIn("{'error'", result["route_reason"])
        self.assertEqual(mock_sleep.call_count, 1)
        delay = mock_sleep.call_args[0][0]
        self.assertGreaterEqual(delay, agent_graph.GEMINI_RETRY_BASE_DELAY_S)
        self.assertLessEqual(
            delay,
            agent_graph.GEMINI_RETRY_BASE_DELAY_S + agent_graph.GEMINI_RETRY_MAX_JITTER_S,
        )
        self.assertEqual(mock_retrieve.call_count, 1)

    def test_retry_at_most_once_on_503_and_zero_retries_on_400(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _Fake503Error(),
            _Fake503Error(),
            _Fake503Error(),
        ]

        with patch.object(agent_graph.time, "sleep") as mock_sleep:
            with self.assertRaises(_Fake503Error):
                agent_graph._generate_content_with_retry(
                    mock_client, model="gemini-3.5-flash-lite", contents="hello"
                )
        self.assertEqual(mock_client.models.generate_content.call_count, 2)
        self.assertEqual(mock_sleep.call_count, 1)

        mock_client.reset_mock()
        mock_client.models.generate_content.side_effect = _Fake400Error()
        with patch.object(agent_graph.time, "sleep") as mock_sleep:
            with self.assertRaises(_Fake400Error):
                agent_graph._generate_content_with_retry(
                    mock_client, model="gemini-3.5-flash-lite", contents="hello"
                )
        self.assertEqual(mock_client.models.generate_content.call_count, 1)
        self.assertEqual(mock_sleep.call_count, 0)

    def test_preserves_retrieved_chunks_and_skips_eval_on_answer_generation_503(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [_Fake503Error(), _Fake503Error()]
        mock_retrieve = MagicMock(return_value=([self.sample_chunk], 22.5))
        mock_eval = MagicMock()

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc1"}]), \
             patch.object(agent_graph, "retrieve_chunks", mock_retrieve), \
             patch.object(agent_graph, "evaluate_grounding", mock_eval), \
             patch.object(agent_graph.time, "sleep"):
            resp = self.client.post("/api/chat", json={"query": "resume projects"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["route"], "RETRIEVAL")
        self.assertEqual(len(body["retrieved_sources"]), 1)
        self.assertEqual(body["retrieved_sources"][0]["filename"], "resume.pdf")
        self.assertIsNone(body["evaluation"])
        self.assertNotIn("{'error'", body["answer"])
        self.assertIn("temporarily unavailable (503)", body["answer"])
        self.assertEqual(mock_retrieve.call_count, 1)
        self.assertEqual(mock_eval.call_count, 0)

    def test_direct_503_returns_structured_http_503_without_raw_gemini_json(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [_Fake503Error(), _Fake503Error()]

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[]), \
             patch.object(agent_graph.time, "sleep") as mock_sleep:
            resp = self.client.post("/api/chat", json={"query": "hi"})

        self.assertEqual(resp.status_code, 503)
        detail = resp.json()["detail"]
        self.assertEqual(detail["error_code"], "GEMINI_UNAVAILABLE")
        self.assertEqual(detail["route"], "DIRECT")
        self.assertTrue(detail["retryable"])
        self.assertNotIn("{'error'", detail["message"])
        self.assertEqual(mock_client.models.generate_content.call_count, 2)
        self.assertEqual(mock_sleep.call_count, 1)

    def test_uncaught_embedding_503_returns_structured_http_503(self):
        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(
                 chat_router,
                 "run_agent",
                 side_effect=RuntimeError("Embedding failed after 3 attempts: 503 UNAVAILABLE {'error': {}}"),
             ):
            resp = self.client.post("/api/chat", json={"query": "resume projects"})

        self.assertEqual(resp.status_code, 503)
        detail = resp.json()["detail"]
        self.assertEqual(detail["error_code"], "GEMINI_UNAVAILABLE")
        self.assertTrue(detail["retryable"])
        self.assertNotIn("{'error'", detail["message"])

    def test_retry_switches_to_fallback_model_on_503_and_404(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _Fake503Error(),
            types.SimpleNamespace(text="Recovered from fallback"),
        ]
        with patch.object(agent_graph.time, "sleep") as mock_sleep:
            resp = agent_graph._generate_content_with_retry(
                mock_client,
                model="gemini-3.5-flash-lite",
                fallback_model="gemini-3.5-flash",
                contents="hi",
            )
        self.assertEqual(resp.text, "Recovered from fallback")
        self.assertEqual(mock_sleep.call_count, 1)
        called_models = [c.kwargs["model"] for c in mock_client.models.generate_content.call_args_list]
        self.assertEqual(called_models, ["gemini-3.5-flash-lite", "gemini-3.5-flash"])

        mock_client.reset_mock()
        mock_client.models.generate_content.side_effect = [
            _Fake404Error(),
            types.SimpleNamespace(text="Recovered after 404"),
        ]
        with patch.object(agent_graph.time, "sleep") as mock_sleep:
            resp = agent_graph._generate_content_with_retry(
                mock_client,
                model="gemini-2.5-flash-lite",
                fallback_model="gemini-3.5-flash-lite",
                contents="hi",
            )
        self.assertEqual(resp.text, "Recovered after 404")
        self.assertEqual(mock_sleep.call_count, 0)
        called_models = [c.kwargs["model"] for c in mock_client.models.generate_content.call_args_list]
        self.assertEqual(called_models, ["gemini-2.5-flash-lite", "gemini-3.5-flash-lite"])

    def test_404_without_fallback_returns_structured_model_not_found(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = _Fake404Error()

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph.settings, "gemini_fallback_model", None), \
             patch.object(agent_graph, "load_metadata", return_value=[]):
            resp = self.client.post("/api/chat", json={"query": "hi"})

        self.assertEqual(resp.status_code, 502)
        detail = resp.json()["detail"]
        self.assertEqual(detail["error_code"], "GEMINI_MODEL_NOT_FOUND")
        self.assertFalse(detail["retryable"])
        self.assertIn("GEMINI_MODEL", detail["message"])
        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    def test_evaluator_switches_to_fallback_model_on_503(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _Fake503Error(),
            types.SimpleNamespace(
                text='{"status": "Grounded", "score": 5, "reason": "Supported.", "supported_claims": ["c1"], "unsupported_claims": [], "citation_ids": ["chunk-1"]}'
            ),
        ]
        with patch.object(evaluator.settings, "gemini_model", "gemini-3.5-flash-lite"), \
             patch.object(evaluator.settings, "gemini_fallback_model", "gemini-3.5-flash"), \
             patch.object(evaluator.genai, "Client", return_value=mock_client), \
             patch.object(evaluator.time, "sleep") as mock_sleep:
            res, _ = evaluator.evaluate_grounding("q", "a", [self.sample_chunk])

        self.assertEqual(res.status, "Grounded")
        self.assertEqual(res.score, 5)
        self.assertEqual(mock_sleep.call_count, 1)
        called_models = [c.kwargs["model"] for c in mock_client.models.generate_content.call_args_list]
        self.assertEqual(called_models, ["gemini-3.5-flash-lite", "gemini-3.5-flash"])

    def test_root_health_and_api_health_return_200(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 4

        with patch("app.services.embedding_service.get_or_create_collection", return_value=mock_collection), \
             patch("app.services.embedding_service.load_metadata", return_value=[]):
            r1 = self.client.get("/api/health")
            r2 = self.client.get("/health")

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r1.json()["status"], "ok")
        self.assertEqual(r2.json()["status"], "ok")
