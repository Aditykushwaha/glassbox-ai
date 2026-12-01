"""
GlassBox AI — Chat Router
Handles the /api/chat endpoint that drives the LangGraph agent.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status

from app.config import settings
from app.schemas import (
    ChatRequest,
    ChatResponse,
    EvaluationResult,
    LatencyMetrics,
    SourceChunk,
)
from app.services.agent_graph import run_agent
from app.services.embedding_service import get_metadata_record, load_metadata

logger = logging.getLogger(__name__)
router = APIRouter()


_ERROR_STATUS_MAP: Dict[str, int] = {
    "GEMINI_UNAVAILABLE": status.HTTP_503_SERVICE_UNAVAILABLE,
    "GEMINI_RATE_LIMITED": status.HTTP_429_TOO_MANY_REQUESTS,
    "GEMINI_MODEL_NOT_FOUND": status.HTTP_502_BAD_GATEWAY,
    "GEMINI_GENERATION_ERROR": status.HTTP_502_BAD_GATEWAY,
}


def _build_error_detail(
    error_code: str,
    message: str,
    *,
    retryable: bool,
    route: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a structured JSON error payload (never exposes raw Gemini JSON)."""
    detail: Dict[str, Any] = {
        "error_code": error_code,
        "message": message,
        "retryable": retryable,
    }
    if route is not None:
        detail["route"] = route
    return detail


def _classify_pipeline_exception(exc: Exception) -> tuple[int, Dict[str, Any]]:
    """Map uncaught pipeline exceptions to clean HTTP status and structured detail."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg_upper = str(exc).upper()

    if code == 503 or "503" in msg_upper or "UNAVAILABLE" in msg_upper:
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            _build_error_detail(
                "GEMINI_UNAVAILABLE",
                "The Gemini service is temporarily unavailable (503). Please try again shortly.",
                retryable=True,
            ),
        )

    if code == 429 or "429" in msg_upper or "RESOURCE_EXHAUSTED" in msg_upper:
        return (
            status.HTTP_429_TOO_MANY_REQUESTS,
            _build_error_detail(
                "GEMINI_RATE_LIMITED",
                "The Gemini API rate limit was exceeded (429). Please wait a moment and try again.",
                retryable=True,
            ),
        )

    return (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        _build_error_detail(
            "AGENT_PIPELINE_ERROR",
            "An unexpected error occurred while processing your request.",
            retryable=False,
        ),
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Process a user query through the LangGraph agent pipeline.

    Returns the answer, routing metadata, retrieved sources,
    grounding evaluation, and actual latency measurements.
    """
    # Validate API key
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_build_error_detail(
                "GEMINI_API_KEY_MISSING",
                "GEMINI_API_KEY is not configured. Set it in backend/.env and restart the server.",
                retryable=False,
            ),
        )

    # Validate document_ids if provided
    if request.document_ids is not None:
        # document_ids_not_empty validator already ensures it's not an empty list
        # Now validate each ID actually exists
        all_metadata = load_metadata()
        all_ids = {r["document_id"] for r in all_metadata}
        invalid_ids = [did for did in request.document_ids if did not in all_ids]
        if invalid_ids:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document(s) not found: {invalid_ids}. Use GET /api/documents to list valid IDs.",
            )

    history_payload = [
        {"role": msg.role, "content": msg.content}
        for msg in request.history
    ]

    logger.info(
        "Chat request: query=%r, top_k=%d, doc_filter=%s, history_len=%d",
        request.query[:60], request.top_k, request.document_ids, len(history_payload),
    )

    # Run the full agent pipeline (single execution; never duplicates retrieval)
    try:
        result = run_agent(
            query=request.query,
            top_k=request.top_k,
            document_ids=request.document_ids,
            history=history_payload,
        )
    except Exception as exc:
        logger.error("Agent pipeline failed: %s", exc, exc_info=True)
        http_status, detail = _classify_pipeline_exception(exc)
        raise HTTPException(status_code=http_status, detail=detail)

    retrieved_sources = result.get("retrieved_chunks", [])
    error_code = result.get("error")

    # If generation failed and there are no retrieved chunks to preserve,
    # return a structured HTTP error instead of HTTP 200 with a raw error string.
    if error_code and not retrieved_sources:
        http_status = _ERROR_STATUS_MAP.get(
            error_code, status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(
            status_code=http_status,
            detail=_build_error_detail(
                error_code,
                result.get("answer", "Model generation failed."),
                retryable=error_code in {"GEMINI_UNAVAILABLE", "GEMINI_RATE_LIMITED"},
                route=result.get("route", "DIRECT"),
            ),
        )

    # Build response (preserves retrieved_sources even on answer_generation 503)
    latency_data = result.get("latency", {})
    latency = LatencyMetrics(
        retrieval_ms=latency_data.get("retrieval_ms", 0.0),
        generation_ms=latency_data.get("generation_ms", 0.0),
        evaluation_ms=latency_data.get("evaluation_ms", 0.0),
        total_ms=latency_data.get("total_ms", 0.0),
    )

    return ChatResponse(
        answer=result.get("answer", ""),
        route=result.get("route", "DIRECT"),
        route_reason=result.get("route_reason", ""),
        routing_method=result.get("routing_method"),
        tools_called=result.get("tools_called", []),
        retrieved_sources=retrieved_sources,
        evaluation=result.get("evaluation"),
        latency=latency,
    )
