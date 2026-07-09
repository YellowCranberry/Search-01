"""
Retrieval pipeline orchestrator.

Combines embedding generation, vector search, and optional reranking
into a single entry-point used by API routes.  This module is
completely independent of the LLM layer.
"""

import logging
from typing import Any

from app.embeddings import embedder
from app.retrieval import reranker as reranker_module
from app.vectorstore import weaviate_store

logger = logging.getLogger(__name__)


def retrieve(
    query: str,
    top_k: int = 5,
    rerank: bool = False,
) -> list[dict[str, Any]]:
    """Run the full retrieval pipeline for a user query.

    Steps:
        1. Embed the query with the BGE query prefix.
        2. Search Weaviate for the nearest chunks.  When reranking is
           enabled we fetch ``top_k * 2`` candidates so the reranker
           has a wider pool to choose from.
        3. (Optional) Rerank the candidates with the cross-encoder and
           trim back to *top_k*.

    Args:
        query: The user's natural-language question.
        top_k: Number of final results to return.
        rerank: Whether to apply cross-encoder reranking.

    Returns:
        A list of chunk dicts ordered by relevance (best first).
    """
    logger.info(
        "Retrieving top-%d chunks for query (rerank=%s): %.80s…",
        top_k,
        rerank,
        query,
    )

    # 1. Generate query embedding
    query_embedding: list[float] = embedder.embed_query(query)

    # 2. Vector search — over-fetch when reranking for better recall
    fetch_k = top_k * 2 if rerank else top_k
    results: list[dict[str, Any]] = weaviate_store.search(
        query_embedding=query_embedding,
        top_k=fetch_k,
    )
    logger.info("Vector search returned %d candidates.", len(results))

    # 3. Optional reranking
    if rerank and results:
        results = reranker_module.rerank(
            query=query,
            chunks=results,
            top_k=top_k,
        )
        logger.info("Reranked down to %d results.", len(results))

    return results
