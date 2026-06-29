"""
app/routes/processing.py
─────────────────────────
Processing management endpoints: retry a failed document.
"""

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import AsyncSessionLocal, get_db
from app.models.db import Document, ProcessingJob, User
from app.models.schemas import ProcessingJobResponse
from app.routes.deps import get_current_user
from app.workers.processing_worker import run_processing_pipeline

router = APIRouter(prefix="/processing", tags=["processing"])


@router.post("/{document_id}/retry", response_model=ProcessingJobResponse)
async def retry_processing(
    document_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Retry document processing for a document in 'failed' or 'uploaded' status.
    Creates a new ProcessingJob and re-runs the full pipeline.
    """
    # Verify ownership
    doc_result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    document = doc_result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    if document.status == "processing":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is currently being processed. Please wait.",
        )

    if document.status == "indexed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is already indexed. No retry needed.",
        )

    # Create a new job record
    job = ProcessingJob(
        document_id=document_id,
        job_type="full_pipeline",
        status="pending",
    )
    db.add(job)
    document.status = "uploaded"
    await db.commit()
    await db.refresh(job)

    background_tasks.add_task(
        run_processing_pipeline,
        document_id=document_id,
        session_factory=AsyncSessionLocal,
    )

    return job
