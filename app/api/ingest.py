"""Ingestion API routes.

Provides endpoints for ingesting content from websites, raw documents, and
Markdown file uploads. Each endpoint normalises its input into a `Document`,
then delegates to a shared pipeline that chunks, embeds, and stores the data.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, UploadFile, File, status

from app.chunking.chunker import chunk_document
from app.embeddings.embedder import embed_texts
from app.ingestion.document import ingest_document
from app.ingestion.markdown import ingest_markdown
from app.ingestion.website import ingest_website
from app.models.requests import (
    DocumentIngestRequest,
    IngestResponse,
    WebsiteIngestRequest,
)
from app.vectorstore.weaviate_store import store_chunks

if TYPE_CHECKING:
    from app.models.document import Document

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


# ---------------------------------------------------------------------------
# Shared pipeline helper
# ---------------------------------------------------------------------------

def _process_document(document: Document) -> int:
    """Run the chunk → embed → store pipeline for a single document.

    Args:
        document: A fully-constructed ``Document`` instance.

    Returns:
        The number of chunks that were created and stored.
    """
    chunks = chunk_document(document)
    if not chunks:
        return 0

    embeddings = embed_texts([c.content for c in chunks])
    store_chunks(chunks, embeddings)
    return len(chunks)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/website",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a website",
)
async def ingest_website_endpoint(request: WebsiteIngestRequest) -> IngestResponse:
    """Crawl a website and ingest its pages into the knowledge base.

    The crawler visits up to ``max_pages`` pages starting from the given URL.
    Each page is chunked, embedded, and stored in the vector store.
    """
    try:
        documents = await ingest_website(request.url, request.max_pages)
    except Exception as exc:
        logger.exception("Website ingestion failed for URL %s", request.url)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to crawl website: {exc}",
        ) from exc

    if not documents:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No documents could be extracted from the provided URL.",
        )

    total_chunks = 0
    try:
        for doc in documents:
            total_chunks += _process_document(doc)
    except Exception as exc:
        logger.exception("Processing pipeline failed for URL %s", request.url)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process ingested documents: {exc}",
        ) from exc

    first = documents[0]
    return IngestResponse(
        document_id=first.id,
        title=first.title,
        chunks_created=total_chunks,
        message=f"Successfully ingested {len(documents)} page(s) with {total_chunks} chunk(s).",
    )


@router.post(
    "/document",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a raw document",
)
async def ingest_document_endpoint(request: DocumentIngestRequest) -> IngestResponse:
    """Ingest a single document provided as structured text.

    Useful for programmatic ingestion where the caller already has the
    document content available (e.g. from a CMS or an external pipeline).
    """
    try:
        document = ingest_document(
            request.title,
            request.url,
            request.content,
            request.metadata,
        )
        total_chunks = _process_document(document)
    except Exception as exc:
        logger.exception("Document ingestion failed for '%s'", request.title)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest document: {exc}",
        ) from exc

    return IngestResponse(
        document_id=document.id,
        title=document.title,
        chunks_created=total_chunks,
        message=f"Successfully ingested document with {total_chunks} chunk(s).",
    )


@router.post(
    "/markdown",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a Markdown file",
)
async def ingest_markdown_endpoint(
    file: UploadFile = File(..., description="A Markdown (.md) file to ingest"),
) -> IngestResponse:
    """Upload and ingest a Markdown file into the knowledge base.

    The file is parsed, chunked by heading structure, embedded, and stored
    for later retrieval.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename.",
        )

    try:
        raw_bytes = await file.read()
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File could not be decoded as UTF-8. Please upload a valid text file.",
        ) from exc

    try:
        document = ingest_markdown(file.filename, text)
        total_chunks = _process_document(document)
    except Exception as exc:
        logger.exception("Markdown ingestion failed for '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest markdown file: {exc}",
        ) from exc

    return IngestResponse(
        document_id=document.id,
        title=document.title,
        chunks_created=total_chunks,
        message=f"Successfully ingested markdown file with {total_chunks} chunk(s).",
    )
