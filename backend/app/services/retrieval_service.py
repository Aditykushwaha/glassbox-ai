"""
GlassBox AI — Retrieval Service
Performs similarity search against ChromaDB using externally generated query embeddings.

Cosine distance → similarity conversion:
  ChromaDB hnsw:space=cosine returns DISTANCE values in [0, 2].
  similarity = 1.0 - distance   →  range [−1, 1], practically [0, 1].
  We display this as "Cosine Similarity" — NEVER raw distance.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

from app.config import settings
from app.schemas import SourceChunk
from app.services.embedding_service import embed_query, get_or_create_collection

logger = logging.getLogger(__name__)


def retrieve_chunks(
    query: str,
    top_k: int = 5,
    document_ids: Optional[List[str]] = None,
) -> tuple[List[SourceChunk], float]:
    """
    Embed the query and retrieve the top-k most similar chunks from ChromaDB.

    Args:
        query:        User question text.
        top_k:        Maximum number of chunks to retrieve.
        document_ids: If provided, restrict search to these document IDs.
                      If None, search across all stored documents.

    Returns:
        (chunks, retrieval_ms) — list of SourceChunk objects with cosine_similarity,
        and the wall-clock time taken for the full retrieval operation.
    """
    t0 = time.monotonic()

    collection = get_or_create_collection()
    total_in_collection = collection.count()

    if total_in_collection == 0:
        logger.info("ChromaDB collection is empty — no documents uploaded yet.")
        retrieval_ms = (time.monotonic() - t0) * 1000
        return [], retrieval_ms

    # Build ChromaDB where-filter for document scoping
    where_filter: Optional[Dict] = None
    if document_ids:
        if len(document_ids) == 1:
            where_filter = {"document_id": {"$eq": document_ids[0]}}
        else:
            where_filter = {"document_id": {"$in": document_ids}}

    # Generate query embedding using the SAME model as document ingestion
    logger.debug("Embedding query for retrieval…")
    query_vector = embed_query(query)

    # Clamp top_k to available chunks (avoids ChromaDB errors)
    actual_top_k = min(top_k, total_in_collection)

    query_kwargs: Dict = {
        "query_embeddings": [query_vector],  # Must be list-of-lists
        "n_results": actual_top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    logger.debug("Querying ChromaDB (top_k=%d, filter=%s)…", actual_top_k, where_filter)
    results = collection.query(**query_kwargs)

    chunks: List[SourceChunk] = []
    if results and results.get("ids") and results["ids"][0]:
        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            # Convert cosine distance → cosine similarity
            cosine_similarity = round(1.0 - float(dist), 4)

            chunks.append(
                SourceChunk(
                    chunk_id=chunk_id,
                    document_id=meta.get("document_id", ""),
                    filename=meta.get("filename", ""),
                    page_number=int(meta.get("page_number", 1)),  # 1-based
                    text=doc_text,
                    cosine_similarity=cosine_similarity,
                )
            )

    retrieval_ms = round((time.monotonic() - t0) * 1000, 2)
    logger.info(
        "Retrieved %d chunks in %.1fms (query=%r, filter=%s)",
        len(chunks), retrieval_ms, query[:60], where_filter,
    )
    return chunks, retrieval_ms
