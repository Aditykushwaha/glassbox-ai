"""
GlassBox AI — LLM-as-Judge Grounding Evaluator

Evaluates whether a generated answer is supported by the retrieved evidence.

Rubric (1–5):
  5 — Fully Grounded:    Every claim maps to retrieved evidence. Citations accurate.
  4 — Mostly Grounded:   Most claims supported. Minor gaps that don't change meaning.
  3 — Partially Grounded: Core claims supported, but some supplementary claims lack evidence.
  2 — Weakly Grounded:   Some claims supported, but major assertions exceed evidence.
  1 — Unsupported:       No meaningful claims supported by retrieved chunks.

Status mapping:
  score 4–5 → "Grounded"
  score 2–3 → "Partially Grounded"
  score 1   → "Unsupported"
  API/parse failure → "Evaluation Unavailable", score=null

Important:
  - The evaluator judges against TEXT CONTENT only, never cosine similarity scores.
  - High similarity does NOT imply factual correctness.
  - Citation IDs reference actual chunk IDs from the retrieved sources.
"""
from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import List, Optional

from google import genai
from google.genai import types

from app.config import settings
from app.schemas import EvaluationResult, SourceChunk

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation unavailable sentinel
# ─────────────────────────────────────────────────────────────────────────────

EVALUATION_UNAVAILABLE = EvaluationResult(
    status="Evaluation Unavailable",
    score=None,            # null in JSON — explicitly not 0
    reason="The automated evaluator could not assess this answer. "
           "This may be due to an API error, rate limit, or unexpected output format.",
    supported_claims=[],
    unsupported_claims=[],
    citation_ids=[],
)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation prompt
# ─────────────────────────────────────────────────────────────────────────────

def _build_evaluation_prompt(
    question: str,
    answer: str,
    chunks: List[SourceChunk],
) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[CHUNK {i+1}] ID={chunk.chunk_id} | File={chunk.filename} | Page={chunk.page_number}\n"
            f"{chunk.text}\n"
        )
    context = "\n".join(context_parts) if context_parts else "(No chunks retrieved)"

    return f"""You are an expert fact-checking evaluator. Your task is to assess whether a generated answer is factually supported by the retrieved document excerpts.

## Retrieved Evidence

{context}

## User Question
{question}

## Generated Answer
{answer}

## Evaluation Instructions

Identify every distinct factual claim in the Generated Answer.
For each claim, check if it is explicitly supported by the Retrieved Evidence above.

CRITICAL RULES:
1. Base your evaluation ONLY on the text content of the retrieved chunks above.
2. Do NOT use retrieval similarity scores as evidence of factual correctness.
3. Do NOT draw on general knowledge — only what is in the retrieved chunks counts.
4. If the answer accurately says "the document does not provide enough information" OR honestly asks the user for missing external information needed to complete the task (such as a target job description for an ATS score) without fabricating document facts, that is correct behaviour; do not penalise it unless it also makes unsupported factual claims about the document content.

## Scoring Rubric

Score 5 — Fully Grounded: Every factual claim is explicitly in the retrieved chunks. All citations would be accurate.
Score 4 — Mostly Grounded: Most claims are supported. Minor gaps that do not change overall meaning.
Score 3 — Partially Grounded: Core claims are supported, but some supplementary claims lack evidence in the chunks.
Score 2 — Weakly Grounded: Some claims are supported, but major assertions go beyond the retrieved evidence.
Score 1 — Unsupported: No meaningful claims are supported by the retrieved chunks.

## Required Output Format

Respond with a single valid JSON object and nothing else:

{{
  "status": "<Grounded|Partially Grounded|Unsupported>",
  "score": <integer 1-5>,
  "reason": "<One to three sentences explaining the score>",
  "supported_claims": ["<claim 1>", "<claim 2>"],
  "unsupported_claims": ["<claim 1>"],
  "citation_ids": ["<chunk_id_1>", "<chunk_id_2>"]
}}

Status must be:
- "Grounded" for scores 4–5
- "Partially Grounded" for scores 2–3
- "Unsupported" for score 1

citation_ids must only contain chunk IDs that appear in the [CHUNK] headers above.
"""


# ─────────────────────────────────────────────────────────────────────────────
# JSON extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_json_from_text(text: str) -> Optional[dict]:
    """Attempt to extract a JSON object from freeform text."""
    # Try direct parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try extracting a JSON block from markdown fences
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try extracting the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def _status_from_score(score: int) -> str:
    if score >= 4:
        return "Grounded"
    if score >= 2:
        return "Partially Grounded"
    return "Unsupported"


def _parse_evaluation(raw: dict, valid_chunk_ids: set) -> EvaluationResult:
    """Parse and validate a raw evaluation dict."""
    score = int(raw.get("score", 1))
    score = max(1, min(5, score))  # clamp to 1–5

    # Derive status from score (don't trust LLM's self-reported status)
    status = _status_from_score(score)

    # Filter citation_ids to only valid chunk IDs
    raw_citations = raw.get("citation_ids", []) or []
    citation_ids = [cid for cid in raw_citations if cid in valid_chunk_ids]

    return EvaluationResult(
        status=status,
        score=score,
        reason=str(raw.get("reason", "")),
        supported_claims=list(raw.get("supported_claims", []) or []),
        unsupported_claims=list(raw.get("unsupported_claims", []) or []),
        citation_ids=citation_ids,
    )


def _is_503_or_404(exc: Exception) -> tuple[bool, bool]:
    """Return (is_503, is_404) for a Gemini exception."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = str(exc).upper()
    is_503 = code == 503 or "503" in msg or "UNAVAILABLE" in msg
    is_404 = code == 404 or "404" in msg or "NOT_FOUND" in msg
    return is_503, is_404


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation function
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_grounding(
    question: str,
    answer: str,
    chunks: List[SourceChunk],
) -> tuple[EvaluationResult, float]:
    """
    Run LLM-as-Judge evaluation.

    Returns:
        (EvaluationResult, evaluation_ms)
        On any failure, returns (EVALUATION_UNAVAILABLE, elapsed_ms).
    """
    t0 = time.monotonic()

    if not chunks:
        # No chunks → answer cannot be grounded
        elapsed = round((time.monotonic() - t0) * 1000, 2)
        return EvaluationResult(
            status="Unsupported",
            score=1,
            reason="No document chunks were retrieved, so the answer cannot be grounded in evidence.",
            supported_claims=[],
            unsupported_claims=["All answer claims"],
            citation_ids=[],
        ), elapsed

    valid_chunk_ids = {c.chunk_id for c in chunks}
    prompt = _build_evaluation_prompt(question, answer, chunks)
    client = genai.Client(api_key=settings.gemini_api_key)
    primary_model = settings.gemini_model
    fallback_model = getattr(settings, "gemini_fallback_model", None)
    attempt2_model = primary_model

    # Attempt 1: structured output via response_schema
    try:
        response = client.models.generate_content(
            model=primary_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            ),
        )
        raw_text = response.text
        raw_dict = _extract_json_from_text(raw_text)

        if raw_dict:
            result = _parse_evaluation(raw_dict, valid_chunk_ids)
            elapsed = round((time.monotonic() - t0) * 1000, 2)
            logger.info(
                "Evaluation: status=%s, score=%s, elapsed=%.1fms",
                result.status, result.score, elapsed,
            )
            return result, elapsed

    except Exception as exc:
        logger.warning("Evaluation attempt 1 failed: %s", exc)
        is_503, is_404 = _is_503_or_404(exc)
        if (is_503 or is_404) and fallback_model and fallback_model != primary_model:
            attempt2_model = fallback_model
        if is_503:
            time.sleep(0.5 + random.uniform(0.0, 0.5))

    # Attempt 2: plain text generation with JSON extraction (uses fallback model on 503/404)
    try:
        response = client.models.generate_content(
            model=attempt2_model,
            contents=prompt,
        )
        raw_dict = _extract_json_from_text(response.text)
        if raw_dict:
            result = _parse_evaluation(raw_dict, valid_chunk_ids)
            elapsed = round((time.monotonic() - t0) * 1000, 2)
            logger.info(
                "Evaluation (fallback model=%s): status=%s, score=%s, elapsed=%.1fms",
                attempt2_model, result.status, result.score, elapsed,
            )
            return result, elapsed

    except Exception as exc:
        logger.warning("Evaluation attempt 2 failed: %s", exc)

    # Both attempts failed → Evaluation Unavailable
    elapsed = round((time.monotonic() - t0) * 1000, 2)
    logger.error("Evaluation failed — returning Evaluation Unavailable.")
    return EVALUATION_UNAVAILABLE, elapsed
