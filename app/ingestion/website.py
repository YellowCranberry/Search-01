"""Website ingestion via Crawl4AI.

Crawls a URL (and optionally its internal links) to produce Document objects
containing cleaned markdown content ready for chunking.
"""

from __future__ import annotations

import logging
from urllib.parse import urljoin, urlparse

from crawl4ai import AsyncWebCrawler
from fastapi import HTTPException

from app.models.document import Document

logger = logging.getLogger(__name__)


def _title_from_url(url: str) -> str:
    """Derive a human-readable title from a URL when metadata is missing."""
    path = urlparse(url).path.strip("/")
    if path:
        # Use the last path segment, replacing hyphens/underscores with spaces
        return path.split("/")[-1].replace("-", " ").replace("_", " ").title()
    return urlparse(url).netloc


def _extract_internal_links(base_url: str, links: dict) -> list[str]:
    """Pull internal (same-domain) links from Crawl4AI's link dict.

    Crawl4AI returns ``result.links`` as a dict with keys like
    ``"internal"`` and ``"external"``, each mapping to a list of
    link-info dicts that contain an ``"href"`` key.
    """
    base_domain = urlparse(base_url).netloc
    internal: list[str] = []

    raw_internal = links.get("internal", [])
    for entry in raw_internal:
        href = entry.get("href", "") if isinstance(entry, dict) else str(entry)
        if not href:
            continue
        # Resolve relative URLs against the base
        absolute = urljoin(base_url, href)
        if urlparse(absolute).netloc == base_domain:
            internal.append(absolute)

    return list(dict.fromkeys(internal))  # dedupe while preserving order


async def ingest_website(url: str, max_pages: int = 1) -> list[Document]:
    """Crawl *url* and return up to *max_pages* Documents.

    Parameters
    ----------
    url:
        The starting URL to crawl.
    max_pages:
        Maximum number of pages to ingest.  ``1`` means only the seed URL.

    Returns
    -------
    list[Document]
        One Document per successfully crawled page.

    Raises
    ------
    HTTPException
        On fatal crawl failures (e.g. the seed URL is unreachable).
    """
    documents: list[Document] = []
    visited: set[str] = set()
    queue: list[str] = [url]

    try:
        async with AsyncWebCrawler() as crawler:
            while queue and len(documents) < max_pages:
                current_url = queue.pop(0)

                if current_url in visited:
                    continue
                visited.add(current_url)

                try:
                    result = await crawler.arun(url=current_url)
                except Exception as exc:
                    logger.warning("Failed to crawl %s: %s", current_url, exc)
                    continue

                if not result.success:
                    logger.warning("Crawl unsuccessful for %s", current_url)
                    continue

                markdown_content = result.markdown or ""
                if not markdown_content.strip():
                    logger.info("No content extracted from %s — skipping", current_url)
                    continue

                # Extract title: prefer metadata, fall back to URL-derived title
                title = (
                    (result.metadata or {}).get("title")
                    if result.metadata
                    else None
                ) or _title_from_url(current_url)

                documents.append(
                    Document(
                        title=title,
                        url=current_url,
                        content=markdown_content,
                        metadata={"source": "website"},
                    )
                )

                # Queue internal links for multi-page crawls
                if max_pages > 1 and result.links:
                    for link in _extract_internal_links(current_url, result.links):
                        if link not in visited:
                            queue.append(link)

    except Exception as exc:
        logger.error("Website ingestion failed for %s: %s", url, exc)
        raise HTTPException(
            status_code=502,
            detail=f"Failed to crawl website: {exc}",
        ) from exc

    if not documents:
        logger.warning("No documents produced from %s", url)

    return documents
