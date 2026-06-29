"""
app/routes/documents.py
────────────────────────
Document vault endpoints: upload, list, detail, download, delete, status.

Security properties enforced here:
  - Auth required on all endpoints
  - File validated server-side (MIME, size, extension)
  - Files stored in private storage with UUID names
  - Downloads served through auth-gated endpoint with safe headers
  - All actions create audit log entries
"""

import uuid
from typing import Optional
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import AsyncSessionLocal, get_db
from app.models.db import Document, DocumentAuditLog, ProcessingJob, User
from app.models.schemas import (
    DocumentDetailResponse,
    DocumentResponse,
    DocumentStatusResponse,
    MessageResponse,
    DocumentShareResponse,
    PublicDocumentResponse,
)
from app.routes.deps import get_current_user
from app.services.storage_service import FileValidationError, delete_file, save_file, validate_upload
from app.workers.processing_worker import run_processing_pipeline

router = APIRouter(prefix="/documents", tags=["documents"])


async def _audit(
    db: AsyncSession,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    action: str,
    request: Request,
) -> None:
    """Insert an audit log entry."""
    log = DocumentAuditLog(
        document_id=document_id,
        user_id=user_id,
        action=action,
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )
    db.add(log)


# ── Upload ─────────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Upload a document securely.

    Steps:
      1. Read file bytes
      2. Validate size, extension, MIME (magic bytes)
      3. Save to private storage with UUID filename
      4. Create Document + ProcessingJob DB records
      5. Trigger async processing pipeline
    """
    raw_bytes = await file.read()

    # Server-side validation — never trust client-supplied Content-Type
    try:
        detected_mime = validate_upload(
            raw_bytes=raw_bytes,
            original_filename=file.filename or "unknown",
            claimed_mime=file.content_type,
        )
    except FileValidationError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

    # Save to private storage
    stored_name, file_path, file_hash = await save_file(raw_bytes, detected_mime)

    # Create DB records
    document = Document(
        user_id=current_user.id,
        original_name=file.filename or "unknown",
        stored_name=stored_name,
        mime_type=detected_mime,
        file_size=len(raw_bytes),
        file_hash=file_hash,
        file_path=file_path,
        status="uploaded",
    )
    db.add(document)
    await db.flush()

    job = ProcessingJob(document_id=document.id, job_type="full_pipeline", status="pending")
    db.add(job)

    await _audit(db, document.id, current_user.id, "upload", request)
    await db.commit()
    await db.refresh(document)

    # Kick off background processing (extract → chunk → embed → index)
    background_tasks.add_task(
        run_processing_pipeline,
        document_id=document.id,
        session_factory=AsyncSessionLocal,
    )

    return document


# ── List ───────────────────────────────────────────────────────────────────────

@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    q: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List all documents owned by the authenticated user."""
    stmt = select(Document).where(Document.user_id == current_user.id)
    if q:
        stmt = stmt.where(Document.original_name.ilike(f"%{q}%"))
    stmt = stmt.order_by(Document.created_at.desc())
    
    result = await db.execute(stmt)
    return result.scalars().all()


# ── Public ─────────────────────────────────────────────────────────────────────

@router.get("/public/{share_token}", response_model=PublicDocumentResponse)
async def get_public_document(
    share_token: str,
    db: AsyncSession = Depends(get_db),
):
    """Get basic public details of a shared document."""
    result = await db.execute(
        select(Document).where(Document.share_token == share_token, Document.is_shared == True)
    )
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found or not shared.")
    
    return document

@router.get("/public/{share_token}/download")
async def download_public_document(
    share_token: str,
    db: AsyncSession = Depends(get_db),
):
    """Serve the shared document for unauthenticated download."""
    result = await db.execute(
        select(Document).where(Document.share_token == share_token, Document.is_shared == True)
    )
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found or not shared.")

    file_path = Path(document.file_path)
    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found on storage.")

    return FileResponse(
        path=str(file_path),
        filename=document.original_name,
        media_type=document.mime_type,
        headers={
            "Content-Disposition": f'attachment; filename="{document.original_name}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


# ── Detail ─────────────────────────────────────────────────────────────────────

@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: uuid.UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get full document metadata. Enforces user ownership."""
    document = await _get_owned_doc(document_id, current_user.id, db)
    await _audit(db, document.id, current_user.id, "access", request)
    return document


# ── Share ──────────────────────────────────────────────────────────────────────

@router.post("/{document_id}/share", response_model=DocumentShareResponse)
async def share_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Enable public sharing and return the share token."""
    document = await _get_owned_doc(document_id, current_user.id, db)
    if not document.is_shared:
        document.is_shared = True
        if not document.share_token:
            document.share_token = str(uuid.uuid4())
        await db.commit()
        await db.refresh(document)
    
    return DocumentShareResponse(is_shared=document.is_shared, share_token=document.share_token)


# ── Status ─────────────────────────────────────────────────────────────────────

@router.get("/{document_id}/status", response_model=DocumentStatusResponse)
async def get_document_status(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Poll document processing status (uploaded → processing → indexed / failed)."""
    document = await _get_owned_doc(document_id, current_user.id, db)

    # Get most recent job error if failed
    job_result = await db.execute(
        select(ProcessingJob)
        .where(ProcessingJob.document_id == document_id)
        .order_by(ProcessingJob.created_at.desc())
        .limit(1)
    )
    job = job_result.scalar_one_or_none()

    return DocumentStatusResponse(
        document_id=document.id,
        status=document.status,
        error_message=job.error_message if job and document.status == "failed" else None,
    )


# ── Download ───────────────────────────────────────────────────────────────────

@router.get("/{document_id}/download")
async def download_document(
    document_id: uuid.UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Serve the document as an authenticated download.

    Security headers:
      - Content-Disposition: attachment (forces download, blocks inline execution)
      - X-Content-Type-Options: nosniff (prevent MIME sniffing)
    """
    document = await _get_owned_doc(document_id, current_user.id, db)
    file_path = Path(document.file_path)

    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found on storage.")

    await _audit(db, document.id, current_user.id, "download", request)

    return FileResponse(
        path=str(file_path),
        filename=document.original_name,
        media_type=document.mime_type,
        headers={
            "Content-Disposition": f'attachment; filename="{document.original_name}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


# ── Delete ─────────────────────────────────────────────────────────────────────

@router.delete("/{document_id}", response_model=MessageResponse)
async def delete_document(
    document_id: uuid.UUID,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete a document, its chunks, sessions, and the stored file."""
    document = await _get_owned_doc(document_id, current_user.id, db)

    await _audit(db, document.id, current_user.id, "delete", request)

    file_path = document.file_path
    await db.delete(document)
    await db.commit()

    # Delete physical file after DB commit
    await delete_file(file_path)

    return MessageResponse(message="Document deleted successfully.")


# ── Helpers ────────────────────────────────────────────────────────────────────

async def _get_owned_doc(
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    db: AsyncSession,
) -> Document:
    """Fetch a document and verify ownership. Raises 404 if not found/not owned."""
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
    )
    document = result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return document
