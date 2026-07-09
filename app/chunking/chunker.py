"""Semantic chunking for Documents.

Splits a Document's markdown content into overlapping, heading-aware Chunks
that are sized for embedding models.  The strategy is:

1. Split by markdown headings into sections.
2. Split oversized sections by paragraphs (double-newlines).
3. Split oversized paragraphs by sentence boundaries.
4. Merge adjacent tiny chunks when they fit within CHUNK_SIZE.
5. Apply token overlap between consecutive chunks.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

from app.models.chunk import Chunk
from app.models.document import Document
from app.utils.config import settings

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------

# Matches ATX-style headings (``# …``, ``## …``, etc.) at the start of a line
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)", re.MULTILINE)

# Sentence boundary: period / question mark / exclamation followed by
# whitespace or end-of-string.  Handles common abbreviations poorly on
# purpose — this is a *chunking* heuristic, not an NLP sentence segmenter.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------


def _token_count(text: str) -> int:
    """Estimate token count via whitespace splitting."""
    return len(text.split())


# ---------------------------------------------------------------------------
# Splitting helpers
# ---------------------------------------------------------------------------


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split *text* into ``(heading, body)`` tuples at markdown headings.

    The first tuple may have an empty heading if content precedes the first
    heading.  Heading text includes the ``#`` prefix for context.
    """
    sections: list[tuple[str, str]] = []
    matches = list(_HEADING_RE.finditer(text))

    if not matches:
        # No headings at all — treat entire text as one section
        return [("", text.strip())]

    # Content before the first heading
    pre = text[: matches[0].start()].strip()
    if pre:
        sections.append(("", pre))

    for i, m in enumerate(matches):
        heading = m.group(0).strip()  # e.g. "## Usage"
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        sections.append((heading, body))

    return sections


def _split_by_paragraphs(text: str) -> list[str]:
    """Split on double-newlines into non-empty paragraphs."""
    parts = re.split(r"\n{2,}", text)
    return [p.strip() for p in parts if p.strip()]


def _split_by_sentences(text: str) -> list[str]:
    """Split on sentence boundaries, keeping each sentence intact."""
    sentences = _SENTENCE_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


# ---------------------------------------------------------------------------
# Recursive splitting to respect CHUNK_SIZE
# ---------------------------------------------------------------------------


def _recursive_split(text: str, max_tokens: int) -> list[str]:
    """Break *text* into pieces that each fit within *max_tokens*.

    Strategy: paragraphs first, then sentences, then hard word-boundary split.
    """
    if _token_count(text) <= max_tokens:
        return [text]

    # Try paragraphs
    paragraphs = _split_by_paragraphs(text)
    if len(paragraphs) > 1:
        result: list[str] = []
        for para in paragraphs:
            result.extend(_recursive_split(para, max_tokens))
        return result

    # Try sentences
    sentences = _split_by_sentences(text)
    if len(sentences) > 1:
        result = []
        for sent in sentences:
            result.extend(_recursive_split(sent, max_tokens))
        return result

    # Last resort: hard split on word boundaries
    words = text.split()
    pieces: list[str] = []
    for i in range(0, len(words), max_tokens):
        pieces.append(" ".join(words[i : i + max_tokens]))
    return pieces


# ---------------------------------------------------------------------------
# Merging small adjacent chunks
# ---------------------------------------------------------------------------


def _merge_small_chunks(pieces: list[str], max_tokens: int) -> list[str]:
    """Merge consecutive small pieces when the combined size ≤ *max_tokens*."""
    if not pieces:
        return pieces

    merged: list[str] = [pieces[0]]
    for piece in pieces[1:]:
        combined = merged[-1] + "\n\n" + piece
        if _token_count(combined) <= max_tokens:
            merged[-1] = combined
        else:
            merged.append(piece)

    return merged


# ---------------------------------------------------------------------------
# Overlap application
# ---------------------------------------------------------------------------


def _apply_overlap(chunks: list[str], overlap_tokens: int) -> list[str]:
    """Prepend the last *overlap_tokens* words of chunk *i-1* to chunk *i*.

    The first chunk is never modified.
    """
    if overlap_tokens <= 0 or len(chunks) <= 1:
        return chunks

    result: list[str] = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_words = chunks[i - 1].split()
        overlap_segment = " ".join(prev_words[-overlap_tokens:])
        result.append(overlap_segment + "\n\n" + chunks[i])

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_document(document: Document) -> list[Chunk]:
    """Split *document* into heading-aware, overlapping Chunks.

    Parameters
    ----------
    document:
        The source Document whose ``content`` will be chunked.

    Returns
    -------
    list[Chunk]
        Ordered list of Chunks, each independently understandable.
    """
    max_tokens: int = settings.CHUNK_SIZE
    overlap_tokens: int = settings.CHUNK_OVERLAP

    sections = _split_by_headings(document.content)

    # Build flat list of (heading, text_piece) tuples
    raw_pieces: list[tuple[str, str]] = []
    for heading, body in sections:
        if not body:
            continue
        sub_pieces = _recursive_split(body, max_tokens)
        for sp in sub_pieces:
            raw_pieces.append((heading, sp))

    # Merge adjacent small chunks that share the same heading
    grouped: list[tuple[str, list[str]]] = []
    for heading, text in raw_pieces:
        if grouped and grouped[-1][0] == heading:
            grouped[-1][1].append(text)
        else:
            grouped.append((heading, [text]))

    merged_pieces: list[tuple[str, str]] = []
    for heading, texts in grouped:
        merged = _merge_small_chunks(texts, max_tokens)
        for m in merged:
            merged_pieces.append((heading, m))

    # Separate headings and texts for overlap application
    headings = [h for h, _ in merged_pieces]
    texts = [t for _, t in merged_pieces]

    texts = _apply_overlap(texts, overlap_tokens)

    # Build Chunk objects
    chunks: list[Chunk] = []
    for idx, (heading, text) in enumerate(zip(headings, texts)):
        display_heading = heading or document.title

        chunk_metadata: dict[str, Any] = {
            **document.metadata,
            "chunk_index": idx,
            "heading": display_heading,
        }

        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                document_id=document.id,
                title=document.title,
                url=document.url,
                heading=display_heading,
                chunk_index=idx,
                content=text,
                metadata=chunk_metadata,
            )
        )

    return chunks
