"""
app/services/ocr_service.py
────────────────────────────
OCR via Gemini Vision — ZERO system binary dependencies.
No tesseract. No pytesseract. No apt-get install.

Works identically on:
  • Local macOS / Windows dev machine
  • Render.com (managed platform)
  • Any Docker container using python:3.12-slim

How it works:
  1. Receive raw bytes of an image (PNG/JPG) or a scanned PDF page.
  2. Send directly to Gemini as inline_data.
  3. Prompt Gemini to extract all visible text preserving layout.
  4. Return the extracted text string.
"""

import base64
import logging
from pathlib import Path

from google import genai
from google.genai import types
from tenacity import retry, wait_exponential, stop_after_attempt

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Gemini client (singleton — reused across requests) ────────────────────────
_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


# ── OCR prompt ────────────────────────────────────────────────────────────────

_OCR_PROMPT = (
    "Extract all text from this document image exactly as it appears. "
    "Preserve paragraph structure and line breaks. "
    "Do not add commentary, summaries, or explanations — only the raw extracted text. "
    "If the image contains tables, represent them as plain text rows separated by newlines."
)


# ── Public API ────────────────────────────────────────────────────────────────

@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(5))
async def ocr_image_bytes(
    image_bytes: bytes,
    mime_type: str = "image/png",
) -> str:
    """
    Run OCR on raw image bytes using Gemini Vision.

    Args:
        image_bytes: Raw bytes of the image (PNG, JPEG, etc.)
        mime_type:   MIME type string, e.g. "image/png" or "image/jpeg"

    Returns:
        Extracted text string (may be empty string if no text found).
    """
    client = _get_client()

    try:
        response = client.models.generate_content(
            model=settings.gemini_chat_model,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                _OCR_PROMPT,
            ],
        )
        text = response.text or ""
        logger.info("OCR complete via Gemini Vision — %d chars extracted", len(text))
        return text.strip()

    except Exception as exc:
        logger.error("Gemini Vision OCR failed: %s", exc)
        raise


@retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(5))
async def ocr_pdf_file(file_path: str | Path, mime_type: str = "application/pdf") -> str:
    """
    Extract text from a scanned/image-based PDF using Gemini Vision File API.

    Gemini can natively process PDFs (up to 1,000 pages / 50 MB inline, or 2GB via File API).
    This is used when pypdf returns empty text (i.e. the PDF is scanned).

    Args:
        file_path: Path to the PDF file.
        mime_type: MIME type string.

    Returns:
        Extracted text string.
    """
    client = _get_client()
    uploaded_file = None

    try:
        uploaded_file = client.files.upload(
            file=str(file_path),
            config={"mime_type": mime_type}
        )
        logger.info("Uploaded PDF to Gemini File API as %s", uploaded_file.name)

        import asyncio
        while "PROCESSING" in str(uploaded_file.state):
            logger.info("Waiting for Gemini to process file %s...", uploaded_file.name)
            await asyncio.sleep(2)
            uploaded_file = client.files.get(name=uploaded_file.name)
        
        if "FAILED" in str(uploaded_file.state):
            raise ValueError(f"Gemini failed to process the uploaded file: {uploaded_file.name}")

        response = client.models.generate_content(
            model=settings.gemini_chat_model,
            contents=[
                uploaded_file,
                _OCR_PROMPT,
            ],
        )
        text = response.text or ""
        logger.info("PDF OCR complete via Gemini Vision — %d chars extracted", len(text))
        return text.strip()

    except Exception as exc:
        logger.error("Gemini Vision PDF OCR failed: %s", exc)
        raise
    finally:
        if uploaded_file:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception as e:
                logger.warning("Failed to delete %s from Gemini File API: %s", uploaded_file.name, e)
