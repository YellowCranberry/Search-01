"""Pydantic model representing a full ingested document before chunking."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field


def _generate_uuid() -> str:
    """Generate a random UUID v4 string."""
    return str(uuid.uuid4())


class Document(BaseModel):
    """A complete document fetched from a URL or submitted directly.

    The `id` field is auto-generated when not explicitly provided,
    ensuring every document has a unique identifier upon creation.
    """

    id: str = Field(default_factory=_generate_uuid, description="Unique document identifier (UUID v4).")
    title: str = Field(..., description="Human-readable document title.")
    url: str = Field(..., description="Source URL the document was fetched from.")
    content: str = Field(..., description="Full text content of the document.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary key-value metadata.")
