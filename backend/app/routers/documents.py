"""
GlassBox AI — Documents Router
Handles PDF upload, document listing, and document deletion.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.config import settings
from app.schemas import DeleteResponse, DocumentRecord, UploadResponse
from app.services.embedding_service import (
    add_metadata_record,
    delete_document_chunks,
    get_metadata_record,
    ingest_chunks,
    load_metadata,
    remove_metadata_record,
)
from app.services.pdf_service import process_pdf

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(..., description="PDF file to upload"),
    chunk_size: int = Form(default=settings.default_chunk_size, ge=200, le=5000),
    chunk_overlap: int = Form(default=settings.default_chunk_overlap, ge=0),
) -> UploadResponse:
    """Upload and ingest a PDF document into the vector store."""

    # Validate API key availability
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured. Set it in backend/.env.",
        )

    # Validate chunk settings
    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail=f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size}).",
        )

    # Validate file type
    content_type = file.content_type or ""
    filename = file.filename or "unknown.pdf"
    if not (content_type == "application/pdf" or filename.lower().endswith(".pdf")):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{content_type}'. Only PDF files are accepted.",
        )

    # Read and validate file size
    pdf_bytes = await file.read()
    if len(pdf_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(pdf_bytes) > settings.max_upload_size_bytes:
        size_mb = len(pdf_bytes) / (1024 * 1024)
        raise HTTPException(
            status_code=400,
            detail=f"File size {size_mb:.1f} MB exceeds the {settings.max_upload_size_mb} MB limit.",
        )

    # Generate unique document ID
    document_id = str(uuid.uuid4())

    # Extract text and build chunks
    try:
        chunks, page_count = process_pdf(
            pdf_bytes=pdf_bytes,
            filename=filename,
            document_id=document_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("PDF processing error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process PDF: {exc}",
        )

    # Embed and store in ChromaDB
    try:
        chunk_count = ingest_chunks(chunks)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Embedding failed: {exc}",
        )
    except Exception as exc:
        logger.error("Ingestion error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Document ingestion failed: {exc}",
        )

    # Persist metadata
    uploaded_at = datetime.now(timezone.utc).isoformat()
    record = {
        "document_id": document_id,
        "filename": filename,
        "page_count": page_count,
        "chunk_count": chunk_count,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "uploaded_at": uploaded_at,
    }
    add_metadata_record(record)

    logger.info(
        "Document '%s' uploaded: %d pages, %d chunks (id=%s)",
        filename, page_count, chunk_count, document_id,
    )

    return UploadResponse(**record)


@router.get("", response_model=List[DocumentRecord])
async def list_documents() -> List[DocumentRecord]:
    """List all uploaded documents with their metadata."""
    records = load_metadata()
    return [DocumentRecord(**r) for r in records]


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str) -> DeleteResponse:
    """Delete a document and all its associated chunks from ChromaDB."""

    record = get_metadata_record(document_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found.",
        )

    # Remove chunks from ChromaDB
    chunks_removed = delete_document_chunks(document_id)

    # Remove from metadata file
    remove_metadata_record(document_id)

    logger.info(
        "Document '%s' deleted (%d chunks removed).",
        document_id, chunks_removed,
    )

    return DeleteResponse(
        status="deleted",
        document_id=document_id,
        chunks_removed=chunks_removed,
    )
