"""Tests for LangGraph agent routing (mocked LLM calls)."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from app.services.agent_graph import (
    _route_selector,
    classify_query,
    calculator,
    direct_response,
)


class TestRoutingLogic:
    def test_route_selector_retrieval(self):
        state = {"route": "RETRIEVAL"}
        assert _route_selector(state) == "retrieve_documents"

    def test_route_selector_calculator(self):
        state = {"route": "CALCULATOR"}
        assert _route_selector(state) == "calculator"

    def test_route_selector_direct(self):
        state = {"route": "DIRECT"}
        assert _route_selector(state) == "direct_response"

    def test_route_selector_unknown_defaults_to_direct(self):
        state = {"route": "UNKNOWN_ROUTE"}
        assert _route_selector(state) == "direct_response"

    def test_route_selector_empty_defaults_to_direct(self):
        state = {"route": ""}
        assert _route_selector(state) == "direct_response"


class TestClassifyQueryNode:
    @patch("app.services.agent_graph.load_metadata", return_value=[])
    @patch("app.services.agent_graph._client")
    def test_routes_to_retrieval(self, mock_client_fn, _mock_meta):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = '{"route": "RETRIEVAL", "reason": "About document content"}'
        mock_client.models.generate_content.return_value = mock_response

        state = {"query": "What does the document say about neural networks?",
                 "top_k": 5, "document_ids": None, "route": "", "route_reason": "",
                 "retrieved_chunks": [], "answer": "", "evaluation": None,
                 "tools_called": [], "latency": {}, "error": None}

        result = classify_query(state)
        assert result["route"] == "RETRIEVAL"
        assert "classify_query" in result["tools_called"]

    @patch("app.services.agent_graph.load_metadata", return_value=[])
    @patch("app.services.agent_graph._client")
    def test_routes_to_calculator(self, mock_client_fn, _mock_meta):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = '{"route": "CALCULATOR", "reason": "Mathematical expression"}'
        mock_client.models.generate_content.return_value = mock_response

        state = {"query": "What is 2 + 2?", "top_k": 5, "document_ids": None,
                 "route": "", "route_reason": "", "retrieved_chunks": [], "answer": "",
                 "evaluation": None, "tools_called": [], "latency": {}, "error": None}

        result = classify_query(state)
        assert result["route"] == "CALCULATOR"

    @patch("app.services.agent_graph.load_metadata", return_value=[])
    @patch("app.services.agent_graph._client")
    def test_routes_to_direct(self, mock_client_fn, _mock_meta):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = '{"route": "DIRECT", "reason": "Conversational greeting"}'
        mock_client.models.generate_content.return_value = mock_response

        state = {"query": "Hello, how are you?", "top_k": 5, "document_ids": None,
                 "route": "", "route_reason": "", "retrieved_chunks": [], "answer": "",
                 "evaluation": None, "tools_called": [], "latency": {}, "error": None}

        result = classify_query(state)
        assert result["route"] == "DIRECT"

    @patch("app.services.agent_graph.load_metadata", return_value=[])
    @patch("app.services.agent_graph._client")
    def test_llm_failure_defaults_to_direct(self, mock_client_fn, _mock_meta):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("API error")

        state = {"query": "Any question", "top_k": 5, "document_ids": None,
                 "route": "", "route_reason": "", "retrieved_chunks": [], "answer": "",
                 "evaluation": None, "tools_called": [], "latency": {}, "error": None}

        result = classify_query(state)
        assert result["route"] == "DIRECT"

    @patch("app.services.agent_graph.load_metadata", return_value=[{"document_id": "doc1"}])
    @patch("app.services.agent_graph._client")
    def test_llm_failure_defaults_to_retrieval_when_docs_uploaded(self, mock_client_fn, _mock_meta):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("API error")

        state = {"query": "Any question", "top_k": 5, "document_ids": None,
                 "route": "", "route_reason": "", "retrieved_chunks": [], "answer": "",
                 "evaluation": None, "tools_called": [], "latency": {}, "error": None}

        result = classify_query(state)
        assert result["route"] == "RETRIEVAL"

    @patch("app.services.agent_graph.load_metadata", return_value=[])
    @patch("app.services.agent_graph._client")
    def test_invalid_route_in_response_defaults_to_direct(self, mock_client_fn, _mock_meta):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = '{"route": "HALUCINATED_ROUTE", "reason": "unknown"}'
        mock_client.models.generate_content.return_value = mock_response

        state = {"query": "Any question", "top_k": 5, "document_ids": None,
                 "route": "", "route_reason": "", "retrieved_chunks": [], "answer": "",
                 "evaluation": None, "tools_called": [], "latency": {}, "error": None}

        result = classify_query(state)
        assert result["route"] == "DIRECT"


class TestCalculatorNode:
    def _base_state(self, query: str) -> dict:
        return {"query": query, "top_k": 5, "document_ids": None,
                "route": "CALCULATOR", "route_reason": "",
                "retrieved_chunks": [], "answer": "", "evaluation": None,
                "tools_called": ["classify_query"], "latency": {}, "error": None}

    def test_basic_arithmetic(self):
        result = calculator(self._base_state("What is 2 + 2?"))
        assert "4" in result["answer"]
        assert "calculator" in result["tools_called"]

    def test_exponentiation_caret(self):
        result = calculator(self._base_state("Calculate 2^10"))
        assert "1024" in result["answer"]

    def test_failed_expression_gives_helpful_error(self):
        result = calculator(self._base_state("What is abc + xyz?"))
        assert result["answer"]  # Should have some answer (error message)
        assert "calculator" in result["tools_called"]

    def test_no_retrieved_chunks_returned(self):
        result = calculator(self._base_state("2 + 2"))
        assert result["retrieved_chunks"] == []

    def test_no_evaluation_returned(self):
        result = calculator(self._base_state("2 + 2"))
        assert result["evaluation"] is None


class TestDirectResponseNode:
    @patch("app.services.agent_graph._client")
    def test_generates_answer(self, mock_client_fn):
        mock_client = MagicMock()
        mock_client_fn.return_value = mock_client
        mock_response = MagicMock()
        mock_response.text = "I am GlassBox AI, an educational assistant."
        mock_client.models.generate_content.return_value = mock_response

        state = {"query": "What is your name?", "top_k": 5, "document_ids": None,
                 "route": "DIRECT", "route_reason": "",
                 "retrieved_chunks": [], "answer": "", "evaluation": None,
                 "tools_called": ["classify_query"], "latency": {}, "error": None}

        result = direct_response(state)
        assert "GlassBox" in result["answer"]
        assert "direct_response" in result["tools_called"]
        assert result["evaluation"] is None
