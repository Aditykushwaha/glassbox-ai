"""Tests for the LLM-as-Judge grounding evaluator."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from app.schemas import EvaluationResult, SourceChunk
from app.services.evaluator import (
    EVALUATION_UNAVAILABLE,
    _extract_json_from_text,
    _parse_evaluation,
    _status_from_score,
    evaluate_grounding,
)


# ─────────────────────────────────────────────────────────────────────────────
# Unit: status/score helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestStatusFromScore:
    def test_score_5_is_grounded(self):
        assert _status_from_score(5) == "Grounded"

    def test_score_4_is_grounded(self):
        assert _status_from_score(4) == "Grounded"

    def test_score_3_is_partially_grounded(self):
        assert _status_from_score(3) == "Partially Grounded"

    def test_score_2_is_partially_grounded(self):
        assert _status_from_score(2) == "Partially Grounded"

    def test_score_1_is_unsupported(self):
        assert _status_from_score(1) == "Unsupported"


# ─────────────────────────────────────────────────────────────────────────────
# Unit: JSON extraction
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractJsonFromText:
    def test_valid_json_direct(self):
        text = '{"status": "Grounded", "score": 5}'
        result = _extract_json_from_text(text)
        assert result == {"status": "Grounded", "score": 5}

    def test_json_in_markdown_block(self):
        text = '```json\n{"score": 3, "status": "Partially Grounded"}\n```'
        result = _extract_json_from_text(text)
        assert result["score"] == 3

    def test_json_embedded_in_text(self):
        text = 'Here is my evaluation: {"score": 2, "status": "Weakly Grounded"} End.'
        result = _extract_json_from_text(text)
        assert result["score"] == 2

    def test_invalid_json_returns_none(self):
        result = _extract_json_from_text("This is not JSON at all.")
        assert result is None


# ─────────────────────────────────────────────────────────────────────────────
# Unit: parse_evaluation
# ─────────────────────────────────────────────────────────────────────────────

class TestParseEvaluation:
    def _make_chunks(self, ids):
        return {cid for cid in ids}

    def test_grounded_result(self):
        raw = {
            "status": "Grounded",
            "score": 5,
            "reason": "All claims supported.",
            "supported_claims": ["Claim A"],
            "unsupported_claims": [],
            "citation_ids": ["chunk-1"],
        }
        result = _parse_evaluation(raw, {"chunk-1", "chunk-2"})
        assert result.status == "Grounded"
        assert result.score == 5
        assert "chunk-1" in result.citation_ids

    def test_score_is_clamped_to_1_5(self):
        raw = {"score": 10, "reason": "test", "status": "Grounded",
               "supported_claims": [], "unsupported_claims": [], "citation_ids": []}
        result = _parse_evaluation(raw, set())
        assert result.score == 5  # clamped from 10

    def test_invalid_citation_ids_filtered(self):
        raw = {
            "score": 4, "reason": "test", "status": "Grounded",
            "supported_claims": [], "unsupported_claims": [],
            "citation_ids": ["chunk-99", "chunk-1"],  # chunk-99 not in valid set
        }
        result = _parse_evaluation(raw, {"chunk-1"})
        assert "chunk-99" not in result.citation_ids
        assert "chunk-1" in result.citation_ids

    def test_status_derived_from_score_not_llm(self):
        """Status is computed from score, not trusted from LLM output."""
        raw = {
            "score": 1,
            "status": "Grounded",  # LLM incorrectly says Grounded
            "reason": "test", "supported_claims": [], "unsupported_claims": [], "citation_ids": [],
        }
        result = _parse_evaluation(raw, set())
        assert result.status == "Unsupported"  # score 1 → Unsupported


# ─────────────────────────────────────────────────────────────────────────────
# Unit: EVALUATION_UNAVAILABLE sentinel
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluationUnavailable:
    def test_score_is_none(self):
        """Evaluation Unavailable must have score=None (null in JSON), not 0."""
        assert EVALUATION_UNAVAILABLE.score is None

    def test_status_is_evaluation_unavailable(self):
        assert EVALUATION_UNAVAILABLE.status == "Evaluation Unavailable"


# ─────────────────────────────────────────────────────────────────────────────
# Integration: evaluate_grounding with mocked LLM
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_CHUNKS = [
    SourceChunk(
        chunk_id="doc1-p1-c0",
        document_id="doc1",
        filename="lecture.pdf",
        page_number=1,
        text="Retrieval Augmented Generation (RAG) combines neural retrieval with language models.",
        cosine_similarity=0.87,
    )
]

GROUNDED_RESPONSE = """{
  "status": "Grounded",
  "score": 5,
  "reason": "The answer accurately reflects the retrieved content.",
  "supported_claims": ["RAG combines retrieval with language models"],
  "unsupported_claims": [],
  "citation_ids": ["doc1-p1-c0"]
}"""

PARTIAL_RESPONSE = """{
  "status": "Partially Grounded",
  "score": 3,
  "reason": "Some claims lack evidence.",
  "supported_claims": ["RAG uses retrieval"],
  "unsupported_claims": ["RAG was invented in 2020"],
  "citation_ids": ["doc1-p1-c0"]
}"""

UNSUPPORTED_RESPONSE = """{
  "status": "Unsupported",
  "score": 1,
  "reason": "No claims are supported by the evidence.",
  "supported_claims": [],
  "unsupported_claims": ["All claims"],
  "citation_ids": []
}"""


def _mock_llm_response(text: str):
    mock_response = MagicMock()
    mock_response.text = text
    return mock_response


class TestEvaluateGrounding:
    @patch("app.services.evaluator.genai.Client")
    def test_grounded_case(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.models.generate_content.return_value = _mock_llm_response(GROUNDED_RESPONSE)

        result, elapsed = evaluate_grounding(
            question="What is RAG?",
            answer="RAG combines retrieval with language models.",
            chunks=SAMPLE_CHUNKS,
        )
        assert result.status == "Grounded"
        assert result.score == 5
        assert elapsed >= 0

    @patch("app.services.evaluator.genai.Client")
    def test_partially_grounded_case(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.models.generate_content.return_value = _mock_llm_response(PARTIAL_RESPONSE)

        result, _ = evaluate_grounding(
            question="What is RAG?",
            answer="RAG uses retrieval. RAG was invented in 2020.",
            chunks=SAMPLE_CHUNKS,
        )
        assert result.status == "Partially Grounded"
        assert result.score == 3

    @patch("app.services.evaluator.genai.Client")
    def test_unsupported_case(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.models.generate_content.return_value = _mock_llm_response(UNSUPPORTED_RESPONSE)

        result, _ = evaluate_grounding(
            question="What is RAG?",
            answer="RAG is unrelated to anything.",
            chunks=SAMPLE_CHUNKS,
        )
        assert result.status == "Unsupported"
        assert result.score == 1

    @patch("app.services.evaluator.genai.Client")
    def test_malformed_json_returns_unavailable(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.models.generate_content.return_value = _mock_llm_response(
            "I cannot evaluate this. The answer is correct."
        )

        result, _ = evaluate_grounding(
            question="What is RAG?",
            answer="Some answer.",
            chunks=SAMPLE_CHUNKS,
        )
        assert result.status == "Evaluation Unavailable"
        assert result.score is None  # Must be None, not 0

    @patch("app.services.evaluator.genai.Client")
    def test_api_failure_returns_unavailable(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.models.generate_content.side_effect = Exception("API rate limit exceeded")

        result, _ = evaluate_grounding(
            question="What is RAG?",
            answer="Some answer.",
            chunks=SAMPLE_CHUNKS,
        )
        assert result.status == "Evaluation Unavailable"
        assert result.score is None

    def test_no_chunks_returns_unsupported(self):
        """When no chunks are retrieved, evaluation should return Unsupported."""
        result, elapsed = evaluate_grounding(
            question="What is RAG?",
            answer="RAG is great.",
            chunks=[],
        )
        assert result.status == "Unsupported"
        assert result.score == 1
