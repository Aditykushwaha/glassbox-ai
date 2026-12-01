"""
GlassBox AI — Embedding Service
Generates Gemini embeddings and manages ChromaDB persistence.

Design decisions:
- We ALWAYS generate embeddings externally (via Gemini) and pass them to ChromaDB
  using add(embeddings=...) and query(query_embeddings=...).
- ChromaDB's built-in embedding functions are disabled (embedding_function=None).
- This guarantees that document and query embeddings use the SAME model.
- ChromaDB collection is configured with hnsw:space=cosine.
- Returned distances are converted: similarity = 1.0 - distance.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from chromadb import Collection
from google import genai

from app.config import settings
from app.services.pdf_service import TextChunk

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Gemini client (singleton)
# ─────────────────────────────────────────────────────────────────────────────

def _get_genai_client() -> genai.Client:
    """Return a configured Gemini client."""
    return genai.Client(api_key=settings.gemini_api_key)


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB collection (singleton pattern)
# ─────────────────────────────────────────────────────────────────────────────

_collection: Optional[Collection] = None


def get_or_create_collection() -> Collection:
    """Return (or create) the persistent ChromaDB collection with cosine distance."""
    global _collection
    if _collection is not None:
        return _collection

    client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))

    # embedding_function=None — we always provide embeddings manually
    _collection = client.get_or_create_collection(
        name=settings.chroma_collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )

    # Warn if collection was created with a different distance metric
    meta = _collection.metadata or {}
    if meta.get("hnsw:space") != "cosine":
        logger.warning(
            "ChromaDB collection '%s' has hnsw:space=%r (expected 'cosine'). "
            "Similarity scores may be incorrect. Delete chroma_store/ and restart.",
            settings.chroma_collection_name,
            meta.get("hnsw:space"),
        )

    return _collection


# ─────────────────────────────────────────────────────────────────────────────
# Embedding generation
# ─────────────────────────────────────────────────────────────────────────────

EMBED_BATCH_SIZE = 50  # Stay within API rate limits


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a list of text strings using the configured model.

    Batches requests to avoid rate-limit errors.
    Returns a list of float vectors in the same order as input texts.
    """
    client = _get_genai_client()
    all_embeddings: List[List[float]] = []

    for batch_start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[batch_start : batch_start + EMBED_BATCH_SIZE]
        retries = 3
        for attempt in range(retries):
            try:
                response = client.models.embed_content(
                    model=settings.gemini_embedding_model,
                    contents=batch,
                )
                batch_vectors = [list(e.values) for e in response.embeddings]
                all_embeddings.extend(batch_vectors)
                break
            except Exception as exc:
                if attempt < retries - 1:
                    wait = 2 ** attempt
                    logger.warning(
                        "Embedding attempt %d/%d failed: %s. Retrying in %ds…",
                        attempt + 1, retries, exc, wait,
                    )
                    time.sleep(wait)
                else:
                    raise RuntimeError(
                        f"Embedding failed after {retries} attempts: {exc}"
                    ) from exc

    return all_embeddings


def embed_query(query: str) -> List[float]:
    """Generate a single query embedding using the SAME model as document ingestion."""
    vectors = embed_texts([query])
    return vectors[0]


# ─────────────────────────────────────────────────────────────────────────────
# Document ingestion
# ─────────────────────────────────────────────────────────────────────────────

def ingest_chunks(chunks: List[TextChunk]) -> int:
    """
    Embed all chunks and upsert into ChromaDB.

    Returns the number of chunks successfully stored.
    """
    if not chunks:
        return 0

    collection = get_or_create_collection()
    texts = [c.text for c in chunks]

    logger.info("Embedding %d chunks…", len(chunks))
    vectors = embed_texts(texts)

    ids = [c.chunk_id for c in chunks]
    metadatas = [
        {
            "document_id": c.document_id,
            "filename": c.filename,
            "page_number": c.page_number,  # 1-based
            "chunk_index": c.chunk_index,
            "chunk_id": c.chunk_id,
        }
        for c in chunks
    ]

    # Upsert in batches to avoid memory issues with large PDFs
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            embeddings=vectors[i : i + batch_size],
            documents=texts[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    logger.info("Stored %d chunks in ChromaDB.", len(chunks))
    return len(chunks)


def delete_document_chunks(document_id: str) -> int:
    """Remove all chunks for a given document from ChromaDB."""
    collection = get_or_create_collection()

    # Count before deletion
    existing = collection.get(where={"document_id": document_id})
    count = len(existing["ids"])

    if count > 0:
        collection.delete(where={"document_id": document_id})
        logger.info("Deleted %d chunks for document '%s'.", count, document_id)

    return count


# ─────────────────────────────────────────────────────────────────────────────
# Document metadata persistence (survives restarts)
# ─────────────────────────────────────────────────────────────────────────────

_METADATA_LOCK = asyncio.Lock()


def load_metadata() -> List[Dict]:
    """Load persisted document records from JSON file."""
    path = settings.metadata_file_path
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        logger.warning("Could not read metadata file — returning empty list.")
        return []


def save_metadata(records: List[Dict]) -> None:
    """Atomically write document records to JSON file."""
    path = settings.metadata_file_path
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, default=str)
        tmp.replace(path)
    except OSError as exc:
        logger.error("Failed to save metadata: %s", exc)
        raise


def add_metadata_record(record: Dict) -> None:
    """Append a document record to persisted metadata."""
    records = load_metadata()
    # Remove any existing record with same document_id (re-upload case)
    records = [r for r in records if r.get("document_id") != record["document_id"]]
    records.append(record)
    save_metadata(records)


def remove_metadata_record(document_id: str) -> bool:
    """Remove a document record. Returns True if the record existed."""
    records = load_metadata()
    new_records = [r for r in records if r.get("document_id") != document_id]
    if len(new_records) == len(records):
        return False
    save_metadata(new_records)
    return True


def get_metadata_record(document_id: str) -> Optional[Dict]:
    """Return a single document record by ID, or None."""
    return next(
        (r for r in load_metadata() if r.get("document_id") == document_id),
        None,
    )
