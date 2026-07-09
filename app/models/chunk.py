"""Pydantic model representing a single chunk of a larger document."""

from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field


def _generate_chunk_uuid() -> str:
    """Generate a random UUID v4 string for a chunk."""
    return str(uuid.uuid4())


class Chunk(BaseModel):
    """A text chunk produced by splitting a Document.

    Each chunk retains a back-reference to its parent document via
    `document_id` and records its position within the document via
    `chunk_index`.
    """

    chunk_id: str = Field(default_factory=_generate_chunk_uuid, description="Unique chunk identifier (UUID v4).")
    document_id: str = Field(..., description="ID of the parent Document this chunk belongs to.")
    title: str = Field(..., description="Title inherited from the parent document.")
    url: str = Field(..., description="Source URL inherited from the parent document.")
    heading: str = Field(default="", description="Section heading this chunk falls under.")
    chunk_index: int = Field(..., description="Zero-based position of this chunk within the document.")
    content: str = Field(..., description="The actual text content of the chunk.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary key-value metadata.")
