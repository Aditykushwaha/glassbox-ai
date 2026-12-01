"""
GlassBox AI — Application Configuration
Loads settings from environment variables / .env file.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Gemini API ────────────────────────────────────────────────────────────
    gemini_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"
    # Optional fallback model used on the single automatic retry if the primary
    # model returns 503 UNAVAILABLE or 404 NOT_FOUND.
    gemini_fallback_model: Optional[str] = "gemini-3.5-flash"
    # Must be the SAME model for both document ingestion and query embedding.
    # Changing this after uploading documents will produce incompatible vectors.
    gemini_embedding_model: str = "gemini-embedding-001"

    # ── Upload limits ─────────────────────────────────────────────────────────
    max_upload_size_mb: int = 20

    # ── Chunking defaults ─────────────────────────────────────────────────────
    default_chunk_size: int = 1000
    default_chunk_overlap: int = 150

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_top_k: int = 5

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_persist_path: str = "./chroma_store"
    chroma_collection_name: str = "glassbox_documents"

    # ── Metadata persistence ──────────────────────────────────────────────────
    metadata_file: str = "./data/document_metadata.json"

    # ── CORS ──────────────────────────────────────────────────────────────────
    frontend_url: str = "http://localhost:5173"

    # ── Computed helpers ──────────────────────────────────────────────────────
    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def chroma_persist_dir(self) -> Path:
        path = Path(self.chroma_persist_path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def metadata_file_path(self) -> Path:
        path = Path(self.metadata_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


# Singleton instance loaded once at import time
settings = Settings()
