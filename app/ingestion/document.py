"""Direct document ingestion.

The simplest ingestion path — accepts pre-extracted text content and wraps it
in a validated Document model with a generated UUID.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from app.models.document import Document


def ingest_document(
    title: str,
    url: str,
    content: str,
    metadata: dict[str, Any] | None = None,
) -> Document:
    """Create a Document from caller-supplied fields.

    Parameters
    ----------
    title:
        Human-readable document title.
    url:
        Canonical URL (or URI) for the source material.
    content:
        Full-text content of the document.  Must not be empty.
    metadata:
        Optional extra key-value pairs to attach to the document.

    Returns
    -------
    Document
        A new Document instance with a generated UUID.

    Raises
    ------
    HTTPException (400)
        If *content* is empty or whitespace-only.
    """
    if not content or not content.strip():
        raise HTTPException(
            status_code=400,
            detail="Document content must not be empty.",
        )

    return Document(
        title=title,
        url=url,
        content=content,
        metadata=metadata or {},
    )
