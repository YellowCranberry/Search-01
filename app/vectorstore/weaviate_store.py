"""
Weaviate Cloud vector-store client (weaviate-client v4).

Manages the connection lifecycle, collection schema, batch ingestion,
vector search, and document-level CRUD operations.
"""

import logging
from collections import defaultdict
from typing import Any, Optional

import weaviate
from weaviate.auth import Auth
from weaviate.classes import config as wvc
from weaviate.classes import query as wvq
from weaviate.classes.data import DataObject

from app.models.chunk import Chunk
from app.utils.config import settings

logger = logging.getLogger(__name__)

# Lazy singleton — initialised by connect()
_client: Optional[weaviate.WeaviateClient] = None


# ---------------------------------------------------------------------------
# Connection lifecycle
# ---------------------------------------------------------------------------

async def connect() -> None:
    """Connect to Weaviate Cloud and ensure the target collection exists.

    This is async-declared so it can be called from FastAPI lifespan hooks,
    but the underlying weaviate-client v4 operations are synchronous.
    """
    global _client

    logger.info("Connecting to Weaviate Cloud at %s …", settings.WEAVIATE_URL)
    _client = weaviate.connect_to_weaviate_cloud(
        cluster_url=settings.WEAVIATE_URL,
        auth_credentials=Auth.api_key(settings.WEAVIATE_API_KEY),
    )
    logger.info("Weaviate connection established.")

    _ensure_collection()


def close() -> None:
    """Gracefully close the Weaviate client connection."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
        logger.info("Weaviate connection closed.")


def get_client() -> weaviate.WeaviateClient:
    """Return the active client instance (useful for health-check endpoints)."""
    if _client is None:
        raise RuntimeError(
            "Weaviate client is not initialised. Call connect() first."
        )
    return _client


# ---------------------------------------------------------------------------
# Collection schema
# ---------------------------------------------------------------------------

def _ensure_collection() -> None:
    """Create the collection if it doesn't already exist.

    The collection uses a *named vector* called ``content_vector`` with
    vectoriser set to ``none`` because we supply our own embeddings.
    """
    assert _client is not None

    collection_name: str = settings.WEAVIATE_COLLECTION

    if _client.collections.exists(collection_name):
        logger.info("Collection '%s' already exists — skipping creation.", collection_name)
        return

    logger.info("Creating collection '%s' …", collection_name)
    _client.collections.create(
        name=collection_name,
        properties=[
            wvc.Property(name="chunk_id", data_type=wvc.DataType.TEXT),
            wvc.Property(name="document_id", data_type=wvc.DataType.TEXT),
            wvc.Property(name="title", data_type=wvc.DataType.TEXT),
            wvc.Property(name="url", data_type=wvc.DataType.TEXT),
            wvc.Property(name="heading", data_type=wvc.DataType.TEXT),
            wvc.Property(name="chunk_index", data_type=wvc.DataType.INT),
            wvc.Property(name="content", data_type=wvc.DataType.TEXT),
        ],
        vectorizer_config=[
            wvc.Configure.NamedVectors.none(name="content_vector"),
        ],
    )
    logger.info("Collection '%s' created.", collection_name)


# ---------------------------------------------------------------------------
# Data ingestion
# ---------------------------------------------------------------------------

def _collection() -> Any:
    """Shortcut to get the target collection handle."""
    assert _client is not None
    return _client.collections.get(settings.WEAVIATE_COLLECTION)


def store_chunks(
    chunks: list[Chunk],
    embeddings: list[list[float]],
) -> None:
    """Batch-insert chunks with their pre-computed vectors.

    Each ``DataObject`` carries the chunk properties and its named
    vector (``content_vector``).
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings."
        )

    collection = _collection()

    data_objects = [
        DataObject(
            properties={
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "title": chunk.title,
                "url": chunk.url,
                "heading": chunk.heading,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
            },
            vector={"content_vector": embedding},
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    result = collection.data.insert_many(data_objects)

    if result.has_errors:
        for err in result.errors.values():
            logger.error("Weaviate insert error: %s", err.message)
        raise RuntimeError("Some chunks failed to insert — see logs.")

    logger.info("Inserted %d chunks into Weaviate.", len(chunks))


# ---------------------------------------------------------------------------
# Vector search
# ---------------------------------------------------------------------------

def search(
    query_embedding: list[float],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Perform a near-vector search and return ranked chunk dicts.

    Each returned dict contains the stored chunk properties plus a
    ``score`` key (1 − distance, so higher is better).
    """
    collection = _collection()

    response = collection.query.near_vector(
        near_vector=query_embedding,
        target_vector="content_vector",
        limit=top_k,
        return_metadata=wvq.MetadataQuery(distance=True),
    )

    results: list[dict[str, Any]] = []
    for obj in response.objects:
        props = obj.properties
        # Weaviate distance is cosine distance; convert to a similarity score
        distance = obj.metadata.distance if obj.metadata.distance is not None else 0.0
        score = 1.0 - distance
        results.append({
            "chunk_id": props.get("chunk_id", ""),
            "document_id": props.get("document_id", ""),
            "title": props.get("title", ""),
            "url": props.get("url", ""),
            "heading": props.get("heading", ""),
            "chunk_index": props.get("chunk_index", 0),
            "content": props.get("content", ""),
            "score": score,
        })

    return results


# ---------------------------------------------------------------------------
# Document-level queries
# ---------------------------------------------------------------------------

def get_all_documents() -> list[dict[str, Any]]:
    """Aggregate all stored chunks by ``document_id``.

    Returns a list of unique documents with their chunk counts:
    ``[{document_id, title, url, chunk_count}, …]``
    """
    collection = _collection()

    # Iterate over every object in the collection
    doc_map: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"document_id": "", "title": "", "url": "", "chunk_count": 0}
    )

    for obj in collection.iterator():
        props = obj.properties
        doc_id = props.get("document_id", "")
        if doc_id not in doc_map:
            doc_map[doc_id] = {
                "document_id": doc_id,
                "title": props.get("title", ""),
                "url": props.get("url", ""),
                "chunk_count": 0,
            }
        doc_map[doc_id]["chunk_count"] += 1

    return list(doc_map.values())


def delete_document(document_id: str) -> int:
    """Delete all chunks belonging to a document and return the count.

    Uses a Weaviate filter on the ``document_id`` property.
    """
    collection = _collection()

    # Count matching chunks before deletion so we can report back
    count_response = collection.query.fetch_objects(
        filters=wvq.Filter.by_property("document_id").equal(document_id),
        limit=10_000,
    )
    deleted_count = len(count_response.objects)

    if deleted_count == 0:
        logger.warning("No chunks found for document_id='%s'.", document_id)
        return 0

    collection.data.delete_many(
        where=wvq.Filter.by_property("document_id").equal(document_id),
    )

    logger.info(
        "Deleted %d chunks for document_id='%s'.", deleted_count, document_id
    )
    return deleted_count
