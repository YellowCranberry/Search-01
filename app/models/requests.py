"""API request and response models for the Knowledge API.

All models are plain Pydantic schemas with no business logic — they exist
solely to validate and document the shape of data flowing through the API.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class WebsiteIngestRequest(BaseModel):
    """Request body for crawling and ingesting a website."""

    url: str = Field(..., description="The starting URL to crawl.")
    max_pages: int = Field(default=1, ge=1, description="Maximum number of pages to crawl from the site.")


class DocumentIngestRequest(BaseModel):
    """Request body for directly ingesting a document (no crawling)."""

    title: str = Field(..., description="Human-readable title for the document.")
    url: str = Field(..., description="Canonical source URL.")
    content: str = Field(..., min_length=1, description="Full text content to ingest.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Optional key-value metadata.")


class QueryRequest(BaseModel):
    """Request body for querying the knowledge base."""

    query: str = Field(..., min_length=1, description="Natural-language search query.")
    top_k: int = Field(default=5, ge=1, le=100, description="Number of top chunks to retrieve.")
    rerank: bool = Field(default=False, description="Whether to rerank results with a cross-encoder.")
    generate_answer: bool = Field(default=False, description="Whether to generate an LLM answer from retrieved chunks.")


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class ChunkResponse(BaseModel):
    """A single retrieved chunk returned to the client."""

    chunk_id: str
    title: str
    url: str
    heading: str
    chunk_index: int
    content: str
    score: float | None = None


class QueryResponse(BaseModel):
    """Full response for a knowledge-base query."""

    answer: str | None = Field(default=None, description="LLM-generated answer (present when generate_answer=True).")
    chunks: list[ChunkResponse] = Field(default_factory=list, description="Retrieved (and optionally reranked) chunks.")
    sources: list[str] = Field(default_factory=list, description="Unique source URLs referenced by the returned chunks.")


class IngestResponse(BaseModel):
    """Response after successfully ingesting a document."""

    document_id: str
    title: str
    chunks_created: int
    message: str


class DocumentSummary(BaseModel):
    """Lightweight summary of a stored document (used in listing endpoints)."""

    document_id: str
    title: str
    url: str
    chunk_count: int
