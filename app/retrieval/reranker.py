"""
Cross-encoder reranker using sentence-transformers.

Re-scores candidate chunks against the original query to improve
retrieval precision beyond what vector similarity alone provides.
"""

import logging
from typing import Optional

from sentence_transformers import CrossEncoder

from app.utils.config import settings

logger = logging.getLogger(__name__)

# Lazy singleton — loaded on first call to get_reranker()
_reranker: Optional[CrossEncoder] = None


def get_reranker() -> CrossEncoder:
    """Return the shared CrossEncoder instance, loading it on first use."""
    global _reranker
    if _reranker is None:
        logger.info("Loading reranker model: %s", settings.RERANKER_MODEL)
        _reranker = CrossEncoder(settings.RERANKER_MODEL)
        logger.info("Reranker model loaded successfully.")
    return _reranker


def rerank(
    query: str,
    chunks: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Re-score *chunks* against *query* and return the top-k by relevance.

    The cross-encoder evaluates each (query, chunk.content) pair jointly,
    producing a more accurate relevance score than embedding distance.
    Each returned chunk dict has its ``score`` field updated to the
    cross-encoder score.

    Args:
        query: The user's search query.
        chunks: Candidate chunk dicts from the initial vector search.
        top_k: Maximum number of results to return after reranking.

    Returns:
        Re-sorted list of chunk dicts (highest relevance first), trimmed
        to *top_k* entries.
    """
    if not chunks:
        return []

    reranker = get_reranker()

    # Build (query, passage) pairs for the cross-encoder
    pairs: list[list[str]] = [
        [query, chunk.get("content", "")] for chunk in chunks
    ]

    scores: list[float] = reranker.predict(pairs).tolist()

    # Attach the new score to each chunk
    for chunk, score in zip(chunks, scores):
        chunk["score"] = float(score)

    # Sort descending by cross-encoder score and trim
    ranked = sorted(chunks, key=lambda c: c["score"], reverse=True)
    return ranked[:top_k]
