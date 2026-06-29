"""
app/services/extraction_service.py
────────────────────────────────────
Document text extraction pipeline — all pure Python, zero system binaries.

Strategy per file type:
  PDF  → try pypdf (embedded text first)
           → if text is sparse/empty, fall back to Gemini Vision OCR
  Image → Gemini Vision OCR directly
  DOCX  → python-docx paragraph extraction
"""

import logging
from pathlib import Path

import aiofiles
from pypdf import PdfReader
from docx import Document as DocxDocument

from app.services.ocr_service import ocr_image_bytes, ocr_pdf_file

logger = logging.getLogger(__name__)

# Threshold: if pypdf returns fewer chars per page, treat as scanned
_CHARS_PER_PAGE_THRESHOLD = 50


async def _read_file(path: Path) -> bytes:
    async with aiofiles.open(path, "rb") as f:
        return await f.read()


# ── PDF extraction ────────────────────────────────────────────────────────────

async def extract_pdf(file_path: Path) -> tuple[str, int]:
    """
    Extract text from a PDF file.

    Returns:
        (full_text, page_count)
    """
    # Try native text extraction first (fast, no API cost)
    try:
        reader = PdfReader(file_path)
        page_count = len(reader.pages)
        pages_text: list[str] = []

        for page in reader.pages:
            t = page.extract_text() or ""
            pages_text.append(t)

        full_text = "\n\n".join(pages_text)
        avg_chars = len(full_text) / max(page_count, 1)

        if avg_chars >= _CHARS_PER_PAGE_THRESHOLD:
            logger.info(
                "PDF text extracted via pypdf — %d pages, %d chars",
                page_count, len(full_text)
            )
            return full_text, page_count

        # Text-sparse PDF → treat as scanned → use Gemini Vision OCR
        logger.info(
            "PDF appears scanned (%.1f chars/page) — falling back to Gemini Vision OCR",
            avg_chars
        )

    except Exception as exc:
        logger.warning("pypdf failed (%s), falling back to Gemini Vision OCR", exc)
        page_count = 1

    # Gemini Vision OCR for scanned PDFs via File API
    text = await ocr_pdf_file(file_path)
    return text, page_count


# ── Image extraction ──────────────────────────────────────────────────────────

async def extract_image(file_path: Path, mime_type: str) -> tuple[str, int]:
    """
    Extract text from an image file (PNG / JPG / JPEG) via Gemini Vision OCR.

    Returns:
        (extracted_text, page_count=1)
    """
    raw = await _read_file(file_path)
    text = await ocr_image_bytes(raw, mime_type=mime_type)
    return text, 1


# ── DOCX extraction ───────────────────────────────────────────────────────────

async def extract_docx(file_path: Path) -> tuple[str, int]:
    """
    Extract text from a DOCX file using python-docx.

    Returns:
        (full_text, paragraph_count_as_proxy_for_pages)
    """
    doc = DocxDocument(str(file_path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

    # Also extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                paragraphs.append(row_text)

    full_text = "\n\n".join(paragraphs)
    # DOCX doesn't have page count natively; use paragraph count / 30 as proxy
    approx_pages = max(1, len(paragraphs) // 30)

    logger.info("DOCX extracted — %d paragraphs, ~%d pages", len(paragraphs), approx_pages)
    return full_text, approx_pages


# ── Router ────────────────────────────────────────────────────────────────────

async def extract_text(file_path: Path, mime_type: str) -> tuple[str, int]:
    """
    Route extraction to the correct engine based on MIME type.

    Args:
        file_path:  Absolute path to the stored file.
        mime_type:  Server-validated MIME type string.

    Returns:
        (extracted_text, page_count)
    """
    if mime_type == "application/pdf":
        return await extract_pdf(file_path)

    if mime_type in ("image/png", "image/jpeg"):
        return await extract_image(file_path, mime_type)

    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return await extract_docx(file_path)

    raise ValueError(f"Unsupported MIME type for extraction: {mime_type}")

async def extract_text_stream(file_path: Path, mime_type: str):
    """
    Yields (text_chunk: str, total_pages: int) iteratively.
    For standard files, yields the whole text once.
    For scanned PDFs, splits the PDF into chunks to avoid Gemini API limits and yields text chunks.
    """
    if mime_type == "application/pdf":
        try:
            reader = PdfReader(file_path)
            page_count = len(reader.pages)
            
            # Sample only the first few pages to check if it's scanned
            sample_pages = min(page_count, 5)
            sample_text = ""
            for i in range(sample_pages):
                sample_text += reader.pages[i].extract_text() or ""

            avg_chars = len(sample_text) / max(sample_pages, 1)

            if avg_chars >= _CHARS_PER_PAGE_THRESHOLD:
                logger.info("PDF text extracted natively — %d pages", page_count)
                pages_text: list[str] = []
                for page in reader.pages:
                    pages_text.append(page.extract_text() or "")
                full_text = "\n\n".join(pages_text)
                yield full_text, page_count
                return
            
            logger.info("PDF appears scanned (%.1f chars/page on sample) — falling back to chunked Gemini Vision OCR", avg_chars)
        except Exception as exc:
            logger.warning("pypdf failed (%s), falling back to chunked Gemini Vision OCR", exc)
            reader = None
            page_count = 1

        # Fallback: Scanned PDF -> chunked Gemini
        if reader is None:
            try:
                reader = PdfReader(file_path)
                page_count = len(reader.pages)
            except:
                page_count = 1
        
        CHUNK_SIZE = 20
        # If it's 1 page or failed to read pages, just yield one chunk
        if page_count == 1:
            text = await ocr_pdf_file(file_path)
            yield text, 1
            return
            
        import tempfile
        import os
        from pypdf import PdfWriter

        # Iterate chunks
        for i in range(0, page_count, CHUNK_SIZE):
            writer = PdfWriter()
            end = min(i + CHUNK_SIZE, page_count)
            for j in range(i, end):
                writer.add_page(reader.pages[j])
            
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                writer.write(tmp)
                tmp_path = tmp.name
            
            logger.info("Processing PDF chunk pages %d to %d (out of %d)...", i+1, end, page_count)
            try:
                text = await ocr_pdf_file(Path(tmp_path))
                yield text, page_count
            finally:
                os.remove(tmp_path)
        
        return

    # Image and DOCX: Just yield once
    if mime_type in ("image/png", "image/jpeg"):
        text, p = await extract_image(file_path, mime_type)
        yield text, p
        return

    if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        text, p = await extract_docx(file_path)
        yield text, p
        return

    raise ValueError(f"Unsupported MIME type for extraction: {mime_type}")
