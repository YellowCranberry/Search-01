"""
Embedding generation using sentence-transformers.

Provides lazy-loaded singleton access to the embedding model and
convenience functions for batch and single-query encoding.
"""

import logging
from typing import Optional

from sentence_transformers import SentenceTransformer

from app.utils.config import settings

logger = logging.getLogger(__name__)

# Lazy singleton — loaded on first call to get_model()
_model: Optional[SentenceTransformer] = None

# BGE query instruction improves retrieval accuracy by signalling
# that the text is a search query rather than a passage.
_BGE_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


def get_model() -> SentenceTransformer:
    """Return the shared SentenceTransformer instance, loading it on first use."""
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", settings.EMBEDDING_MODEL)
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully.")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts (documents / chunks).

    Returns L2-normalised embeddings so cosine similarity reduces to
    a simple dot product.
    """
    if not texts:
        return []

    model = get_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    # numpy ndarray → list[list[float]] for JSON serialisation
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Embed a single search query with the BGE query prefix.

    The prefix tells the model that this text represents a search
    intent, which improves retrieval relevance for asymmetric tasks.
    """
    model = get_model()
    prefixed = f"{_BGE_QUERY_PREFIX}{query}"
    embedding = model.encode([prefixed], normalize_embeddings=True)
    return embedding[0].tolist()
