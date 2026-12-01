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


class TestConversationMemoryAndRouting(unittest.TestCase):
    """Focused regression tests for session memory, routing, missing info, and inspector fields."""

    def setUp(self):
        self.client = TestClient(app)
        self.resume_chunk = SourceChunk(
            chunk_id="resume-c1",
            document_id="doc-resume",
            filename="resume.pdf",
            page_number=1,
            cosine_similarity=0.91,
            text=(
                "Projects: 1. GlassBox AI — Explainable RAG Copilot with FastAPI and LangGraph. "
                "2. FinTrack — Personal expense analyzer using Python and SQLite. "
                "Skills: Python, FastAPI, React, TypeScript, ChromaDB."
            ),
        )

    def test_conversation_memory_remembers_user_name(self):
        captured_prompts = []

        def fake_generate_content(**kwargs):
            prompt = kwargs["contents"]
            captured_prompts.append(prompt)
            if "Classify the user's current query" in prompt:
                return types.SimpleNamespace(
                    text='{"route": "DIRECT", "reason": "Personal conversational query."}'
                )
            if "User: My name is Adity." in prompt and "Current User Message\nUser: What is my name?" in prompt:
                return types.SimpleNamespace(text="Your name is Adity.")
            return types.SimpleNamespace(text="Nice to meet you, Adity!")

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = fake_generate_content

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc-resume"}]):
            resp1 = self.client.post("/api/chat", json={"query": "My name is Adity.", "history": []})
            self.assertEqual(resp1.status_code, 200)
            body1 = resp1.json()
            self.assertEqual(body1["route"], "DIRECT")
            self.assertEqual(body1["answer"], "Nice to meet you, Adity!")

            history = [
                {"role": "user", "content": "My name is Adity."},
                {"role": "assistant", "content": body1["answer"]},
            ]
            resp2 = self.client.post(
                "/api/chat",
                json={"query": "What is my name?", "history": history},
            )

        self.assertEqual(resp2.status_code, 200)
        body2 = resp2.json()
        self.assertEqual(body2["route"], "DIRECT")
        self.assertEqual(body2["routing_method"], "llm")
        self.assertEqual(body2["tools_called"], ["classify_query", "direct_response"])
        self.assertIn("Adity", body2["answer"])
        # Both classifier and direct prompts on turn 2 received the prior history
        self.assertIn("User: My name is Adity.", captured_prompts[2])
        self.assertIn("User: My name is Adity.", captured_prompts[3])

    def test_general_technical_question_uses_direct_even_with_uploaded_pdfs(self):
        general_questions = [
            "What is RAG?",
            "Explain LangGraph.",
            "What are embeddings?",
            "Why is Python used in AI?",
            "What skills are needed for an AI engineer?",
        ]
        for q in general_questions:
            self.assertIsNone(
                agent_graph._detect_local_intent(q, document_ids=None, has_uploaded_docs=True),
                msg=f"General query should not be forced into RETRIEVAL by local intent: {q}",
            )

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            types.SimpleNamespace(text='{"route": "DIRECT", "reason": "General AI concept question."}'),
            types.SimpleNamespace(text="RAG stands for Retrieval-Augmented Generation."),
        ]
        mock_retrieve = MagicMock()

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc-resume"}]), \
             patch.object(agent_graph, "retrieve_chunks", mock_retrieve):
            resp = self.client.post("/api/chat", json={"query": "What is RAG?"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["route"], "DIRECT")
        self.assertEqual(body["routing_method"], "llm")
        self.assertEqual(body["tools_called"], ["classify_query", "direct_response"])
        self.assertEqual(body["retrieved_sources"], [])
        self.assertIsNone(body["evaluation"])
        self.assertEqual(mock_retrieve.call_count, 0)
        classifier_prompt = mock_client.models.generate_content.call_args_list[0].kwargs["contents"]
        self.assertIn("MUST NOT by itself push general technical questions", classifier_prompt)

    def test_document_question_uses_retrieval(self):
        doc_queries = [
            "Summarize my uploaded resume.",
            "How many projects are mentioned in this PDF?",
            "Explain the second project in my document.",
            "What skills are mentioned in my resume?",
        ]
        for q in doc_queries:
            local = agent_graph._detect_local_intent(q, document_ids=None, has_uploaded_docs=True)
            self.assertIsNotNone(local, msg=f"Expected deterministic RETRIEVAL match for: {q}")
            self.assertEqual(local[0], "RETRIEVAL")

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = types.SimpleNamespace(
            text="Your resume lists Python, FastAPI, React, TypeScript, and ChromaDB (Source: resume.pdf, Page 1)."
        )
        mock_retrieve = MagicMock(return_value=([self.resume_chunk], 14.0))
        mock_eval = MagicMock(
            return_value=(
                EvaluationResult(
                    status="Grounded",
                    score=5,
                    reason="Skills match the retrieved resume excerpt.",
                    supported_claims=["Python, FastAPI, React, TypeScript, ChromaDB"],
                    unsupported_claims=[],
                    citation_ids=["resume-c1"],
                ),
                12.0,
            )
        )

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc-resume"}]), \
             patch.object(agent_graph, "retrieve_chunks", mock_retrieve), \
             patch.object(agent_graph, "evaluate_grounding", mock_eval):
            resp = self.client.post("/api/chat", json={"query": "What skills are mentioned in my resume?"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["route"], "RETRIEVAL")
        self.assertEqual(body["routing_method"], "deterministic")
        self.assertEqual(
            body["tools_called"],
            ["classify_query", "retrieve_documents", "answer_generation", "grounding_evaluation"],
        )
        self.assertEqual(len(body["retrieved_sources"]), 1)
        self.assertEqual(body["evaluation"]["status"], "Grounded")
        self.assertEqual(body["evaluation"]["score"], 5)

    def test_ats_score_without_job_description_asks_for_missing_information(self):
        expected_clarification = (
            "To evaluate your resume's ATS compatibility, please share the target job description "
            "or internship role. I can then compare your resume against the job requirements, "
            "relevant skills, experience and keywords."
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            types.SimpleNamespace(text=expected_clarification),
            types.SimpleNamespace(text='{"route": "DIRECT", "reason": "Asking what inputs are needed for ATS."}'),
            types.SimpleNamespace(
                text="To evaluate ATS compatibility, I need your resume and the target job description or internship role."
            ),
        ]
        mock_retrieve = MagicMock(return_value=([self.resume_chunk], 10.0))
        mock_eval = MagicMock(
            return_value=(
                EvaluationResult(
                    status="Grounded",
                    score=5,
                    reason="Correctly asked for missing job description without fabricating facts.",
                    supported_claims=[],
                    unsupported_claims=[],
                    citation_ids=[],
                ),
                9.0,
            )
        )

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc-resume"}]), \
             patch.object(agent_graph, "retrieve_chunks", mock_retrieve), \
             patch.object(agent_graph, "evaluate_grounding", mock_eval):
            resp1 = self.client.post("/api/chat", json={"query": "Tell me the ATS score of my resume."})
            self.assertEqual(resp1.status_code, 200)
            body1 = resp1.json()
            self.assertIn("target job description or internship role", body1["answer"])

            # Verify generation prompt explicitly prevents inventing a universal score
            gen_prompt = mock_client.models.generate_content.call_args_list[0].kwargs["contents"]
            self.assertIn("do NOT invent a universal ATS score", gen_prompt)
            self.assertIn("target job description or internship role", gen_prompt)

            # Follow-up meta-question should not be forced into RETRIEVAL or CALCULATOR
            followup = "What information do you need to calculate the ATS score?"
            self.assertIsNone(
                agent_graph._detect_local_intent(followup, document_ids=None, has_uploaded_docs=True)
            )
            resp2 = self.client.post(
                "/api/chat",
                json={
                    "query": followup,
                    "history": [
                        {"role": "user", "content": "Tell me the ATS score of my resume."},
                        {"role": "assistant", "content": body1["answer"]},
                    ],
                },
            )

        self.assertEqual(resp2.status_code, 200)
        body2 = resp2.json()
        self.assertEqual(body2["route"], "DIRECT")
        self.assertIn("job description", body2["answer"].lower())
        classify_prompt = mock_client.models.generate_content.call_args_list[1].kwargs["contents"]
        direct_prompt = mock_client.models.generate_content.call_args_list[2].kwargs["contents"]
        self.assertIn("Tell me the ATS score of my resume.", classify_prompt)
        self.assertIn("Tell me the ATS score of my resume.", direct_prompt)
        # Grounding evaluator prompt explicitly permits honest missing-input clarification
        eval_prompt = evaluator._build_evaluation_prompt(
            "Tell me the ATS score of my resume.", expected_clarification, [self.resume_chunk]
        )
        self.assertIn("target job description", eval_prompt)

    def test_followup_question_uses_previous_conversation_context(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            types.SimpleNamespace(text='{"route": "RETRIEVAL", "reason": "Follow-up to prior resume discussion."}'),
            types.SimpleNamespace(
                text="The second project is FinTrack, a personal expense analyzer built with Python and SQLite (Source: resume.pdf, Page 1)."
            ),
        ]
        mock_retrieve = MagicMock(return_value=([self.resume_chunk], 12.0))
        mock_eval = MagicMock(
            return_value=(
                EvaluationResult(
                    status="Grounded",
                    score=5,
                    reason="FinTrack details match retrieved resume excerpt.",
                    supported_claims=["FinTrack uses Python and SQLite"],
                    unsupported_claims=[],
                    citation_ids=["resume-c1"],
                ),
                11.0,
            )
        )

        history = [
            {"role": "user", "content": "What projects are mentioned in my resume?"},
            {
                "role": "assistant",
                "content": "1. GlassBox AI\n2. FinTrack (Source: resume.pdf, Page 1)",
            },
        ]

        with patch.object(chat_router.settings, "gemini_api_key", "test-api-key"), \
             patch.object(agent_graph, "_client", return_value=mock_client), \
             patch.object(agent_graph, "load_metadata", return_value=[{"document_id": "doc-resume"}]), \
             patch.object(agent_graph, "retrieve_chunks", mock_retrieve), \
             patch.object(agent_graph, "evaluate_grounding", mock_eval):
            resp = self.client.post(
                "/api/chat",
                json={"query": "Explain the second project", "history": history},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["route"], "RETRIEVAL")
        self.assertEqual(body["routing_method"], "llm")
        self.assertIn("FinTrack", body["answer"])
        self.assertEqual(len(body["retrieved_sources"]), 1)

        classify_prompt = mock_client.models.generate_content.call_args_list[0].kwargs["contents"]
        gen_prompt = mock_client.models.generate_content.call_args_list[1].kwargs["contents"]
        self.assertIn("What projects are mentioned in my resume?", classify_prompt)
        self.assertIn("2. FinTrack", gen_prompt)
        self.assertIn("Conversational Context Only — NOT Document Evidence", gen_prompt)

