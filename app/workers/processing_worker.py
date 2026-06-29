"""
app/workers/processing_worker.py
──────────────────────────────────
Async background worker that runs the full document processing pipeline:

  1. Update job/document status to "processing"
  2. Extract text (pypdf / Gemini Vision OCR / python-docx)
  3. Chunk the extracted text
  4. Embed each chunk via text-embedding-004
  5. Persist chunks + embeddings to Postgres (pgvector)
  6. Generate document summary via Gemini
  7. Update document status to "indexed"

This runs as a FastAPI BackgroundTask — no separate worker process needed for MVP.
"""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.db import Document, DocumentChunk, ProcessingJob
from app.services.chunking_service import chunk_text
from app.services.embedding_service import embed_batch
from app.services.extraction_service import extract_text_stream
from app.services.llm_service import generate_summary

logger = logging.getLogger(__name__)


async def run_processing_pipeline(
    document_id: uuid.UUID,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """
    Full document processing pipeline.
    Creates its own DB session (runs outside the request session).

    Args:
        document_id:     UUID of the document to process.
        session_factory: SQLAlchemy async session factory.
    """
    async with session_factory() as db:
        try:
            await _process(document_id, db)
        except Exception as exc:
            logger.error("Processing pipeline failed for document %s: %s", document_id, exc)
            await _mark_failed(document_id, str(exc), db)


async def _process(document_id: uuid.UUID, db: AsyncSession) -> None:
    """Inner pipeline — raises on any error so the outer handler can catch it."""
    now = datetime.now(timezone.utc)

    # ── 1. Fetch document & job ───────────────────────────────────────────────
    doc_result = await db.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one()

    job_result = await db.execute(
        select(ProcessingJob)
        .where(ProcessingJob.document_id == document_id)
        .order_by(ProcessingJob.created_at.desc())
        .limit(1)
    )
    job = job_result.scalar_one_or_none()

    # ── 2. Mark as processing ─────────────────────────────────────────────────
    document.status = "processing"
    if job:
        job.status = "running"
        job.started_at = now
    await db.commit()

    logger.info("Processing started for document %s (%s)", document_id, document.original_name)

    # ── 3. Extract text (streaming) ────────────────────────────────────────────
    file_path = Path(document.file_path)
    
    # Pre-clean DB before stream
    old_chunks = await db.execute(
        select(DocumentChunk).where(DocumentChunk.document_id == document_id)
    )
    for old in old_chunks.scalars():
        await db.delete(old)
        
    document.total_chunks = None
    document.processed_chunks = 0
    await db.commit()

    full_extracted_text = ""
    total_db_chunks = 0
    BATCH_SIZE = 10

    # Stream text from document chunk by chunk
    async for text_chunk, page_count in extract_text_stream(file_path, document.mime_type):
        if not text_chunk.strip():
            continue
            
        full_extracted_text += text_chunk + "\n\n"
        
        # We only know page count here, but we can't perfectly know total DB chunks until all text is extracted.
        # But for UI progress, we just track how many DB chunks are processed. We'll update the document's total_chunks iteratively if possible, or just leave it null until the end.
        document.page_count = page_count
        
        # ── 4. Chunk ──────────────────────────────────────────────────────────────
        chunks = chunk_text(text_chunk)
        if not chunks:
            continue

        # ── 5. Embed and Persist incrementally ────────────────────────────────────
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            chunk_texts = [c.chunk_text for c in batch]
            embeddings = await embed_batch(chunk_texts)

            db_chunks = [
                DocumentChunk(
                    document_id=document_id,
                    # We need a globally incrementing chunk index
                    chunk_index=total_db_chunks + j,
                    chunk_text=batch[j].chunk_text,
                    page_number=batch[j].page_number,
                    embedding=embeddings[j],
                    metadata_json={"char_count": len(batch[j].chunk_text)},
                )
                for j in range(len(batch))
            ]
            db.add_all(db_chunks)
            total_db_chunks += len(batch)
            document.processed_chunks = total_db_chunks
            
            # Estimate total chunks based on processed_chunks / pages_processed if needed, but for now we just show processed chunks without a percentage, or update total_chunks to be at least processed_chunks + 10.
            # We'll just leave total_chunks as None until the very end, and frontend will just show "Processing (X chunks)" without %.
            await db.commit()
            logger.info("Persisted %d chunks so far for document %s", document.processed_chunks, document_id)

    if not full_extracted_text.strip():
        raise ValueError("Text extraction returned empty content — cannot index.")

    document.total_chunks = document.processed_chunks
    document.extracted_text_preview = full_extracted_text[:500]
    await db.commit()

    # ── 7. Generate summary ───────────────────────────────────────────────────
    summary = await generate_summary(full_extracted_text)
    document.summary = summary

    # ── 8. Mark as indexed ───────────────────────────────────────────────────
    document.status = "indexed"
    if job:
        job.status = "done"
        job.completed_at = datetime.now(timezone.utc)

    await db.commit()
    logger.info("Document %s fully indexed ✓ (%d total chunks)", document_id, document.total_chunks)


async def _mark_failed(document_id: uuid.UUID, error: str, db: AsyncSession) -> None:
    """Update document and job status to failed."""
    doc_result = await db.execute(select(Document).where(Document.id == document_id))
    document = doc_result.scalar_one_or_none()
    if document:
        document.status = "failed"

    job_result = await db.execute(
        select(ProcessingJob)
        .where(ProcessingJob.document_id == document_id)
        .order_by(ProcessingJob.created_at.desc())
        .limit(1)
    )
    job = job_result.scalar_one_or_none()
    if job:
        job.status = "failed"
        job.error_message = error[:1000]  # truncate
        job.completed_at = datetime.now(timezone.utc)

    try:
        await db.commit()
    except Exception as e:
        logger.error("Failed to persist error state: %s", e)
