"""Markdown file ingestion.

Accepts raw markdown content (typically from an uploaded file) and wraps it in
a Document model, extracting the title from the first ``# Heading`` line.
"""

from __future__ import annotations

import re

from app.models.document import Document

# Matches the first ATX-style H1 heading: ``# Some Title``
_H1_PATTERN = re.compile(r"^#\s+(.+)", re.MULTILINE)


def _extract_title(content: str, fallback: str) -> str:
    """Return the text of the first ``# Heading`` or *fallback*."""
    match = _H1_PATTERN.search(content)
    if match:
        return match.group(1).strip()
    return fallback


def _clean_filename(filename: str) -> str:
    """Strip extension and replace separators for a readable fallback title."""
    name = filename.rsplit(".", 1)[0] if "." in filename else filename
    return name.replace("-", " ").replace("_", " ").title()


def ingest_markdown(filename: str, content: str) -> Document:
    """Create a Document from an uploaded markdown file.

    Parameters
    ----------
    filename:
        Original filename (e.g. ``"api-reference.md"``).
    content:
        Raw markdown text read from the file.

    Returns
    -------
    Document
        A new Document with extracted or filename-derived title and a
        ``file://`` pseudo-URL.
    """
    title = _extract_title(content, fallback=_clean_filename(filename))

    return Document(
        title=title,
        url=f"file://{filename}",
        content=content,
        metadata={
            "source": "markdown_upload",
            "original_filename": filename,
        },
    )
