"""
app/services/embedding_service.py
───────────────────────────────────
Generate text embeddings using Google's text-embedding-004 model.

We call the REST API directly (not via the SDK's embed_content method)
because the SDK routes embedContent to v1beta, but text-embedding-004
only exists on the v1 endpoint. httpx gives us full control.

REST endpoint:
  POST https://generativelanguage.googleapis.com/v1/models/text-embedding-004:embedContent
"""

import logging

import httpx
from tenacity import retry, wait_exponential, stop_after_attempt

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:embedContent?key={api_key}"
)


@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(5))
def _call_embed_api(text: str) -> list[float]:
    """
    Call the Gemini v1 embedContent REST endpoint directly.

    Args:
        text: The text to embed.

    Returns:
        List of float values (768 dimensions for text-embedding-004).

    Raises:
        httpx.HTTPStatusError: On non-2xx response.
        ValueError: If the response shape is unexpected.
    """
    url = _EMBED_URL.format(
        model=settings.gemini_embedding_model,
        api_key=settings.gemini_api_key,
    )
    payload = {
        "model": f"models/{settings.gemini_embedding_model}",
        "content": {
            "parts": [{"text": text}]
        },
        "outputDimensionality": settings.gemini_embedding_dimensions,
    }

    with httpx.Client(timeout=30.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()

    data = response.json()

    # Response shape: {"embedding": {"values": [...]}}
    try:
        return data["embedding"]["values"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unexpected embedding response: {data}") from exc


async def embed_text(text: str) -> list[float]:
    """
    Embed a single text string using text-embedding-004.

    Args:
        text: The text to embed.

    Returns:
        List of float values (768 dimensions).
    """
    return _call_embed_api(text)


async def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Embed a batch of texts sequentially.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors in the same order as input.
    """
    embeddings: list[list[float]] = []

    for i, text in enumerate(texts):
        try:
            embeddings.append(_call_embed_api(text))
        except Exception as exc:
            logger.error("Embedding failed for chunk %d: %s", i, exc)
            raise

    logger.info("Embedded %d chunks via text-embedding-004 (REST v1)", len(embeddings))
    return embeddings

