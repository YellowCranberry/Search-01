"""Documents API routes.

Provides endpoints for listing all ingested documents and deleting a
specific document (along with its chunks) from the vector store.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from app.models.requests import DocumentSummary
from app.vectorstore import weaviate_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get(
    "",
    response_model=list[DocumentSummary],
    summary="List all documents",
)
async def list_documents() -> list[DocumentSummary]:
    """Return a summary of every document currently stored in the knowledge base.

    Each summary includes the document ID, title, source URL, and the
    number of chunks that belong to it.
    """
    try:
        raw_documents: list[dict] = weaviate_store.get_all_documents()
    except Exception as exc:
        logger.exception("Failed to retrieve document listing")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list documents: {exc}",
        ) from exc

    return [
        DocumentSummary(
            document_id=doc.get("document_id", ""),
            title=doc.get("title", ""),
            url=doc.get("url", ""),
            chunk_count=doc.get("chunk_count", 0),
        )
        for doc in raw_documents
    ]


@router.delete(
    "/{document_id}",
    summary="Delete a document",
)
async def delete_document(document_id: str) -> dict:
    """Delete a document and all of its chunks from the knowledge base.

    Returns the number of chunks that were removed. Raises a 404 if no
    chunks were found for the given document ID.
    """
    try:
        chunks_deleted: int = weaviate_store.delete_document(document_id)
    except Exception as exc:
        logger.exception("Failed to delete document %s", document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete document: {exc}",
        ) from exc

    if chunks_deleted == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No document found with ID '{document_id}'.",
        )

    return {
        "message": f"Document '{document_id}' deleted successfully.",
        "chunks_deleted": chunks_deleted,
    }
