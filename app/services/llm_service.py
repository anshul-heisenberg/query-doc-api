"""
app/services/llm_service.py
────────────────────────────
Grounded answer generation using Gemini 2.5 Flash-Lite.

Rules:
  - Only use provided context chunks — never general model knowledge.
  - Return "Not found in this document." when evidence is absent.
  - Always include source chunk references in the response.
"""

import logging
import uuid
from dataclasses import dataclass

from google import genai
from tenacity import retry, wait_exponential, stop_after_attempt

from app.core.config import get_settings
from app.models.db import DocumentChunk

logger = logging.getLogger(__name__)
settings = get_settings()

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


@dataclass
class AnswerResult:
    answer: str
    found_in_document: bool
    cited_chunk_ids: list[uuid.UUID]


_NOT_FOUND_SIGNAL = "NOT_FOUND_IN_DOCUMENT"

_SYSTEM_PROMPT = """You are a precise document Q&A assistant.
You have been given excerpts from a specific document.
Your job is to answer the user's question ONLY using the provided document excerpts.

Rules you must follow:
1. Use ONLY the provided context — never use your general knowledge.
2. If the answer is NOT found in the context, respond with exactly: NOT_FOUND_IN_DOCUMENT
3. Be concise and factual.
4. When possible, quote or closely paraphrase the relevant source text.
5. Do not speculate or infer beyond what the document explicitly states.
"""


def _build_prompt(question: str, chunks: list[DocumentChunk]) -> str:
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        page_info = f" (page {chunk.page_number})" if chunk.page_number else ""
        context_parts.append(f"[Excerpt {i}{page_info}]\n{chunk.chunk_text}")

    context_str = "\n\n---\n\n".join(context_parts)

    return (
        f"Document excerpts:\n\n{context_str}\n\n"
        f"---\n\n"
        f"Question: {question}\n\n"
        f"Answer (use ONLY the document excerpts above):"
    )


@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(5))
async def generate_answer(
    question: str,
    chunks: list[DocumentChunk],
) -> AnswerResult:
    """
    Generate a grounded answer from retrieved document chunks.

    Args:
        question: The user's natural-language question.
        chunks:   Retrieved DocumentChunk objects (ordered by relevance).

    Returns:
        AnswerResult with answer text, found flag, and cited chunk IDs.
    """
    if not chunks:
        return AnswerResult(
            answer="Not found in this document.",
            found_in_document=False,
            cited_chunk_ids=[],
        )

    client = _get_client()
    prompt = _build_prompt(question, chunks)

    try:
        response = client.models.generate_content(
            model=settings.gemini_chat_model,
            contents=prompt,
            config={
                "system_instruction": _SYSTEM_PROMPT,
                "temperature": 0.1,  # Low temperature for factual, grounded answers
                "max_output_tokens": 1024,
            },
        )
        answer_text = (response.text or "").strip()
    except Exception as exc:
        logger.error("LLM answer generation failed: %s", exc)
        raise

    # Check if the model signalled "not found"
    found = _NOT_FOUND_SIGNAL not in answer_text
    if not found:
        answer_text = "Not found in this document."

    logger.info(
        "Answer generated — found=%s, length=%d chars",
        found, len(answer_text)
    )

    return AnswerResult(
        answer=answer_text,
        found_in_document=found,
        cited_chunk_ids=[chunk.id for chunk in chunks] if found else [],
    )

from typing import AsyncGenerator

async def generate_answer_stream(
    question: str,
    chunks: list[DocumentChunk],
) -> AsyncGenerator[str, None]:
    """
    Stream a grounded answer from retrieved document chunks.
    Yields chunks of text.
    """
    if not chunks:
        yield "Not found in this document."
        return

    client = _get_client()
    prompt = _build_prompt(question, chunks)

    try:
        response_stream = await client.aio.models.generate_content_stream(
            model=settings.gemini_chat_model,
            contents=prompt,
            config={
                "system_instruction": _SYSTEM_PROMPT,
                "temperature": 0.1,
                "max_output_tokens": 1024,
            },
        )
        
        buffer = ""
        is_buffering = True
        
        async for chunk in response_stream:
            text = chunk.text or ""
            if not text:
                continue
                
            if is_buffering:
                buffer += text
                if len(buffer) >= len(_NOT_FOUND_SIGNAL):
                    is_buffering = False
                    if _NOT_FOUND_SIGNAL in buffer:
                        yield "Not found in this document."
                        return
                    else:
                        yield buffer
                elif _NOT_FOUND_SIGNAL.startswith(buffer):
                    # Keep buffering
                    continue
                else:
                    # Buffer diverged from the signal, yield it
                    is_buffering = False
                    yield buffer
            else:
                yield text
                
        # If we finished stream while buffering
        if is_buffering and buffer:
            if _NOT_FOUND_SIGNAL in buffer:
                yield "Not found in this document."
            else:
                yield buffer

    except Exception as exc:
        logger.error("LLM streaming failed: %s", exc)
        yield "An error occurred while generating the answer."


@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(5))
async def generate_summary(text: str) -> str | None:
    """
    Generate a short document summary using Gemini.
    Used after successful indexing.

    Args:
        text: Full or truncated extracted text.

    Returns:
        A concise 3-5 sentence summary string.
    """
    client = _get_client()

    # Use first 4000 chars to avoid token limits on large docs
    snippet = text[:4000]

    try:
        response = client.models.generate_content(
            model=settings.gemini_chat_model,
            contents=(
                f"Summarize the following document in 3-5 concise sentences. "
                f"Focus on key facts, dates, names, and main subject matter.\n\n"
                f"Document:\n{snippet}"
            ),
            config={"temperature": 0.3, "max_output_tokens": 300},
        )
        return (response.text or "Summary unavailable.").strip()
    except Exception as exc:
        logger.warning("Summary generation failed: %s", exc)
        return "Summary unavailable."
