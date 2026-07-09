"""Query API route.

Provides a single endpoint that retrieves relevant chunks from the vector
store, optionally re-ranks them, and optionally generates an LLM answer.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from app.models.requests import ChunkResponse, QueryRequest, QueryResponse
from app.retrieval import retriever
from app.llm import generator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="", tags=["Query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the knowledge base",
)
async def query_endpoint(request: QueryRequest) -> QueryResponse:
    """Search the knowledge base and optionally generate an AI answer.

    The pipeline:
    1. Embed the query and retrieve the top-*k* most relevant chunks.
    2. Optionally re-rank the results for improved relevance.
    3. Optionally pass the retrieved context to an LLM to synthesise a
       natural-language answer.
    """
    # -- Retrieval ---------------------------------------------------------
    try:
        chunks_data: list[dict] = retriever.retrieve(
            request.query,
            request.top_k,
            request.rerank,
        )
    except Exception as exc:
        logger.exception("Retrieval failed for query: %s", request.query)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval failed: {exc}",
        ) from exc

    # -- Build response objects --------------------------------------------
    chunk_responses: list[ChunkResponse] = [
        ChunkResponse(
            chunk_id=c.get("chunk_id", ""),
            title=c.get("title", ""),
            url=c.get("url", ""),
            heading=c.get("heading", ""),
            chunk_index=c.get("chunk_index", 0),
            content=c.get("content", ""),
            score=c.get("score"),
        )
        for c in chunks_data
    ]

    # Deduplicate source URLs while preserving order
    seen: set[str] = set()
    sources: list[str] = []
    for chunk in chunk_responses:
        if chunk.url and chunk.url not in seen:
            seen.add(chunk.url)
            sources.append(chunk.url)

    # -- Optional answer generation ----------------------------------------
    answer: str | None = None
    if request.generate_answer and chunks_data:
        try:
            answer = await generator.generate_answer(request.query, chunks_data)
        except Exception as exc:
            logger.exception("Answer generation failed for query: %s", request.query)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Answer generation failed: {exc}",
            ) from exc

    return QueryResponse(
        answer=answer,
        chunks=chunk_responses,
        sources=sources,
    )
