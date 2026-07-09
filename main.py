"""Knowledge API — FastAPI application entry point.

Run with:
    uvicorn main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
import logging

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Load .env before any application module reads settings
load_dotenv()

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: startup / shutdown hooks
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Connect to Weaviate on startup and disconnect on shutdown.

    If the vector store is not yet configured (e.g. missing credentials),
    the application will still start — a warning is logged instead of
    crashing, so that non-vector-store endpoints remain usable during
    development.
    """
    # --- Startup ---
    try:
        from app.vectorstore.weaviate_store import connect  # noqa: WPS433
        await connect()
        logger.info("Weaviate connection established.")
    except Exception as exc:
        logger.warning("Weaviate unavailable at startup — some features will be disabled: %s", exc)

    yield  # Application runs here

    # --- Shutdown ---
    try:
        from app.vectorstore.weaviate_store import close  # noqa: WPS433
        close()
        logger.info("Weaviate connection closed.")
    except Exception as exc:
        logger.warning("Error closing Weaviate connection: %s", exc)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Knowledge API",
    description=(
        "A RAG-powered knowledge base API. Ingest documents and websites, "
        "chunk and embed them, then query with optional reranking and "
        "LLM-generated answers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins during development — restrict in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

from app.api.ingest import router as ingest_router  # noqa: E402
from app.api.query import router as query_router  # noqa: E402
from app.api.documents import router as documents_router  # noqa: E402

app.include_router(ingest_router)
app.include_router(query_router)
app.include_router(documents_router)


# ---------------------------------------------------------------------------
# Root health-check endpoint
# ---------------------------------------------------------------------------

@app.get("/", tags=["health"])
async def root() -> dict[str, str]:
    """Minimal health-check that confirms the API is running."""
    return {"message": "Knowledge API", "docs": "/docs"}
