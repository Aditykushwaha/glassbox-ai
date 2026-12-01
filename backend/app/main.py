"""
GlassBox AI — FastAPI Application Entry Point
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import chat, documents
from app.services.embedding_service import get_or_create_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    logger.info("GlassBox AI starting up…")

    # Verify API key is present before accepting requests
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        logger.error(
            "GEMINI_API_KEY is not set. Set it in backend/.env before starting."
        )

    # Initialise ChromaDB collection (creates or reopens with cosine distance)
    try:
        collection = get_or_create_collection()
        logger.info(
            "ChromaDB ready — collection '%s' at %s",
            settings.chroma_collection_name,
            settings.chroma_persist_path,
        )
    except Exception as exc:
        logger.error("ChromaDB initialisation failed: %s", exc)

    yield

    logger.info("GlassBox AI shutting down.")


app = FastAPI(
    title="GlassBox AI",
    description="Explainable Agentic RAG Copilot — Backend API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow local frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(chat.router, prefix="/api", tags=["chat"])


@app.get("/api/health", tags=["health"])
async def health() -> dict:
    """Health check — returns server status and document/chunk counts."""
    from app.services.embedding_service import get_or_create_collection
    from app.services.embedding_service import load_metadata

    try:
        collection = get_or_create_collection()
        total_chunk_count = collection.count()
    except Exception:
        total_chunk_count = -1

    metadata = load_metadata()
    return {
        "status": "ok",
        "version": "1.0.0",
        "document_count": len(metadata),
        "total_chunk_count": total_chunk_count,
    }


@app.get("/health", tags=["health"])
async def root_health() -> dict:
    """Alias for /api/health to prevent 404s from root health probes."""
    return await health()
