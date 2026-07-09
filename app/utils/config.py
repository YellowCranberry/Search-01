"""Centralized application configuration loaded from environment variables.

Uses Pydantic BaseSettings to validate and type-cast all config values.
A module-level singleton `settings` is exported for convenient import
throughout the codebase:

    from app.utils.config import settings
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings sourced from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # silently ignore env vars not defined here
    )

    # --- Weaviate Cloud ---
    WEAVIATE_URL: str = "https://your-cluster.weaviate.network"
    WEAVIATE_API_KEY: str = "your-weaviate-api-key"
    WEAVIATE_COLLECTION: str = "KnowledgeChunks"

    # --- Embeddings ---
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

    # --- Reranker ---
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"

    # --- Ollama ---
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3"

    # --- Chunking ---
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 75


# Module-level singleton — instantiated once on first import.
settings = Settings()
