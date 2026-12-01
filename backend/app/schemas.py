"""
GlassBox AI — Pydantic Schemas
All request and response models for the API layer.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    document_count: int
    total_chunk_count: int


# ─────────────────────────────────────────────────────────────────────────────
# Documents
# ─────────────────────────────────────────────────────────────────────────────

class DocumentRecord(BaseModel):
    """Persisted metadata for an uploaded document."""
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    uploaded_at: str  # ISO-8601 string


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    uploaded_at: str
    status: str = "success"


class DeleteResponse(BaseModel):
    status: str = "deleted"
    document_id: str
    chunks_removed: int


# ─────────────────────────────────────────────────────────────────────────────
# Chat request / response
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Restrict retrieval to these document IDs. null = all documents.",
    )

    @field_validator("document_ids")
    @classmethod
    def document_ids_not_empty(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v is not None and len(v) == 0:
            raise ValueError(
                "document_ids must be null (search all) or a non-empty list. "
                "An empty list is ambiguous — use null to search all documents."
            )
        return v


class SourceChunk(BaseModel):
    """A retrieved document chunk with provenance and similarity score."""
    chunk_id: str
    document_id: str
    filename: str
    page_number: int          # 1-based
    text: str
    cosine_similarity: float  # Computed as 1 - cosine_distance; range 0–1


class EvaluationResult(BaseModel):
    """LLM-as-Judge grounding evaluation output."""
    status: str              # Grounded | Partially Grounded | Unsupported | Evaluation Unavailable
    score: Optional[int]     # 1–5; null for Evaluation Unavailable
    reason: str
    supported_claims: List[str] = []
    unsupported_claims: List[str] = []
    citation_ids: List[str] = []  # chunk_ids from retrieved_sources


class LatencyMetrics(BaseModel):
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    evaluation_ms: float = 0.0
    total_ms: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    route: str                          # RETRIEVAL | CALCULATOR | DIRECT
    route_reason: str
    tools_called: List[str]
    retrieved_sources: List[SourceChunk] = []
    evaluation: Optional[EvaluationResult] = None
    latency: LatencyMetrics


# ─────────────────────────────────────────────────────────────────────────────
# Internal agent state (not exposed directly in API)
# ─────────────────────────────────────────────────────────────────────────────

class ChunkMetadata(BaseModel):
    """Metadata stored alongside each embedding in ChromaDB."""
    document_id: str
    filename: str
    page_number: int    # 1-based
    chunk_index: int
    chunk_id: str


# ─────────────────────────────────────────────────────────────────────────────
# Error response
# ─────────────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    detail: str
    error_type: Optional[str] = None
