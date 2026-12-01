"""
GlassBox AI — Pydantic Schemas
All request and response models for the API layer.
"""
from __future__ import annotations

from typing import List, Literal, Optional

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

class ChatMessage(BaseModel):
    """A single conversational turn passed as session context."""
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=20000)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Conversation message content cannot be blank.")
        return stripped


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Restrict retrieval to these document IDs. null = all documents.",
    )
    history: List[ChatMessage] = Field(
        default_factory=list,
        max_length=100,
        description="Recent conversation messages for session context.",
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
    routing_method: Optional[str] = None  # deterministic | llm | fallback
    tools_called: List[str]
    retrieved_sources: List[SourceChunk] = []
    evaluation: Optional[EvaluationResult] = None
    latency: LatencyMetrics
