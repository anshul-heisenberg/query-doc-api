"""
app/services/chunking_service.py
──────────────────────────────────
Split extracted document text into overlapping chunks for vector indexing.

Strategy:
  - Split on double newlines (paragraph boundaries) first.
  - If a paragraph exceeds chunk_size, split at sentence or word boundaries.
  - Maintain overlap between consecutive chunks for context continuity.
"""

import re
import logging
from dataclasses import dataclass

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class TextChunk:
    chunk_index: int
    chunk_text: str
    page_number: int | None = None  # approximate, best-effort


def _split_long_paragraph(text: str, chunk_size: int) -> list[str]:
    """Split a long paragraph at sentence or word boundaries."""
    # Try sentence boundaries first
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = (current + " " + sentence).strip() if current else sentence
        else:
            if current:
                chunks.append(current)
            # Handle sentence longer than chunk_size itself
            if len(sentence) > chunk_size:
                for i in range(0, len(sentence), chunk_size):
                    chunks.append(sentence[i : i + chunk_size])
            else:
                current = sentence

    if current:
        chunks.append(current)

    return chunks


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[TextChunk]:
    """
    Split *text* into overlapping chunks.

    Args:
        text:          Full extracted text.
        chunk_size:    Max characters per chunk (default from settings).
        chunk_overlap: Overlap characters between consecutive chunks (default from settings).

    Returns:
        List of TextChunk objects with sequential chunk_index values.
    """
    cs = chunk_size or settings.chunk_size
    co = chunk_overlap or settings.chunk_overlap

    if not text.strip():
        return []

    # 1. Split into paragraphs
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]

    # 2. Flatten paragraphs into sub-chunks of at most `cs` chars
    raw_pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= cs:
            raw_pieces.append(para)
        else:
            raw_pieces.extend(_split_long_paragraph(para, cs))

    # 3. Merge pieces with overlap
    chunks: list[TextChunk] = []
    buffer = ""
    idx = 0

    for piece in raw_pieces:
        if len(buffer) + len(piece) + 2 <= cs:
            buffer = (buffer + "\n\n" + piece).strip() if buffer else piece
        else:
            if buffer:
                chunks.append(TextChunk(chunk_index=idx, chunk_text=buffer))
                idx += 1
                # Carry overlap into next chunk
                buffer = buffer[-co:].strip() + "\n\n" + piece
                buffer = buffer.strip()
            else:
                chunks.append(TextChunk(chunk_index=idx, chunk_text=piece))
                idx += 1
                buffer = piece[-co:].strip()

    if buffer.strip():
        chunks.append(TextChunk(chunk_index=idx, chunk_text=buffer.strip()))

    logger.info("Chunked text → %d chunks (chunk_size=%d, overlap=%d)", len(chunks), cs, co)
    return chunks
