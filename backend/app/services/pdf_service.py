"""
GlassBox AI — PDF Service
Handles PDF text extraction, chunking with overlap, and metadata assembly.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """A single text chunk with full provenance metadata."""
    chunk_id: str          # Format: {document_id}-p{page}-c{chunk_index}
    document_id: str
    filename: str
    page_number: int       # 1-based
    chunk_index: int       # 0-based index within the full document
    text: str


def extract_text_by_page(pdf_bytes: bytes, filename: str) -> List[tuple[int, str]]:
    """
    Extract text from each page of a PDF.

    Returns a list of (page_number, text) tuples where page_number is 1-based.
    Raises ValueError for unreadable or image-only PDFs.
    """
    import pymupdf  # modern import name (was 'fitz' in older versions)

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Could not open PDF '{filename}': {exc}") from exc

    pages: List[tuple[int, str]] = []
    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text().strip()
        if text:
            pages.append((page_index + 1, text))  # 1-based page number

    doc.close()

    if not pages:
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            "This PDF may be scanned (image-only). "
            "Please use a text-based PDF or run OCR first."
        )

    return pages


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[str]:
    """
    Split text into overlapping chunks using a sliding window.

    Args:
        text: Full text to split.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Characters of overlap between consecutive chunks.
                       Must be strictly less than chunk_size.

    Returns:
        List of non-empty text chunks.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})."
        )

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start += chunk_size - chunk_overlap

    return chunks


def build_chunks(
    document_id: str,
    filename: str,
    pages: List[tuple[int, str]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[TextChunk]:
    """
    Convert page texts into indexed, identified TextChunk objects.

    Each chunk retains its source page number (1-based) and a unique chunk_id.
    """
    result: List[TextChunk] = []
    global_index = 0

    for page_number, page_text in pages:
        page_chunks = chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for chunk_text_content in page_chunks:
            chunk_id = f"{document_id}-p{page_number}-c{global_index}"
            result.append(
                TextChunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=page_number,
                    chunk_index=global_index,
                    text=chunk_text_content,
                )
            )
            global_index += 1

    return result


def process_pdf(
    pdf_bytes: bytes,
    filename: str,
    document_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> tuple[List[TextChunk], int]:
    """
    Full pipeline: extract → chunk → annotate.

    Returns:
        (chunks, page_count) where page_count is the number of pages
        from which text was successfully extracted.
    """
    logger.info("Processing PDF '%s' (doc_id=%s)", filename, document_id)
    pages = extract_text_by_page(pdf_bytes, filename)
    page_count = len(pages)

    # Warn about pages with no text (scanned pages in otherwise readable PDF)
    all_pages = set(range(1, page_count + 2))

    chunks = build_chunks(
        document_id=document_id,
        filename=filename,
        pages=pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    logger.info(
        "PDF '%s': %d pages, %d chunks (size=%d, overlap=%d)",
        filename, page_count, len(chunks), chunk_size, chunk_overlap,
    )
    return chunks, page_count
