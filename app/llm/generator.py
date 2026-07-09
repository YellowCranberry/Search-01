"""
Ollama LLM integration for answer generation.

Sends a retrieval-augmented prompt to a locally-running Ollama
instance and returns the generated answer.
"""

import logging
from typing import Any

import httpx

from app.utils.config import settings

logger = logging.getLogger(__name__)

# Timeout for the Ollama generate call — LLM inference can be slow,
# especially on CPU or for long contexts.
_OLLAMA_TIMEOUT = 60.0

_PROMPT_TEMPLATE = """\
You are a helpful assistant. Answer the question based on the provided context.
If the context doesn't contain enough information, say so.

Context:
---
{context}
---

Question: {query}

Answer:"""


def _build_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks into a single context string.

    Each chunk is preceded by its source URL and heading so the LLM
    can attribute its answer.
    """
    sections: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("url", "unknown source")
        heading = chunk.get("heading", "")
        content = chunk.get("content", "")

        header = f"[{i}] Source: {source}"
        if heading:
            header += f" | {heading}"
        sections.append(f"{header}\n{content}")

    return "\n\n".join(sections)


async def generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
) -> str:
    """Generate an LLM answer grounded in the retrieved *chunks*.

    Constructs a retrieval-augmented prompt and sends it to the Ollama
    HTTP API.  Returns the generated text or a user-friendly error
    message if Ollama is unavailable.

    Args:
        query: The user's natural-language question.
        chunks: Chunk dicts returned by the retrieval pipeline.

    Returns:
        The generated answer string.

    Raises:
        No exceptions are raised — errors are caught and returned as
        descriptive strings so callers can forward them to the user.
    """
    context = _build_context(chunks)
    prompt = _PROMPT_TEMPLATE.format(context=context, query=query)

    url = f"{settings.OLLAMA_URL}/api/generate"
    payload = {
        "model": settings.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    logger.info(
        "Sending generate request to Ollama (%s, model=%s).",
        url,
        settings.OLLAMA_MODEL,
    )

    try:
        async with httpx.AsyncClient(timeout=_OLLAMA_TIMEOUT) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()

        data: dict[str, Any] = response.json()
        answer: str = data.get("response", "").strip()

        if not answer:
            logger.warning("Ollama returned an empty response.")
            return "The model returned an empty response. Please try again."

        logger.info("Ollama response received (%d chars).", len(answer))
        return answer

    except httpx.ConnectError:
        logger.error("Cannot connect to Ollama at %s.", settings.OLLAMA_URL)
        return (
            "Could not connect to the Ollama server. "
            "Please ensure Ollama is running and accessible."
        )
    except httpx.TimeoutException:
        logger.error("Ollama request timed out after %.0fs.", _OLLAMA_TIMEOUT)
        return (
            "The request to the language model timed out. "
            "Try a shorter query or check server load."
        )
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        body = exc.response.text[:500]
        logger.error("Ollama HTTP %d: %s", status, body)

        if status == 404:
            return (
                f"Model '{settings.OLLAMA_MODEL}' not found on the Ollama server. "
                f"Run `ollama pull {settings.OLLAMA_MODEL}` to download it."
            )
        return f"Ollama returned an error (HTTP {status}). Check the server logs."

    except Exception:
        logger.exception("Unexpected error during Ollama generate call.")
        return "An unexpected error occurred while generating the answer."
