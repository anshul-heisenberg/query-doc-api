"""
app/models/schemas.py
──────────────────────
Pydantic v2 request/response schemas for all API routes.
"""

import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


# ── Auth ──────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserResponse(BaseModel):
    id: uuid.UUID
    name: str
    email: str
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Documents ─────────────────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    id: uuid.UUID
    original_name: str
    mime_type: str
    file_size: int
    status: str
    summary: str | None = None
    page_count: int | None = None
    total_chunks: int | None = None
    processed_chunks: int = 0
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentDetailResponse(DocumentResponse):
    extracted_text_preview: str | None = None
    file_hash: str
    is_shared: bool
    share_token: str | None


class DocumentShareResponse(BaseModel):
    is_shared: bool
    share_token: str | None


class PublicDocumentResponse(BaseModel):
    id: uuid.UUID
    original_name: str
    summary: str | None
    page_count: int | None

    model_config = {"from_attributes": True}


class DocumentStatusResponse(BaseModel):
    document_id: uuid.UUID
    status: str
    error_message: str | None = None

    model_config = {"from_attributes": True}


# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatQueryRequest(BaseModel):
    document_id: uuid.UUID
    question: str = Field(min_length=1, max_length=2000)
    session_id: uuid.UUID | None = None  # if None, a new session is created


class PublicChatQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: uuid.UUID | None = None


class SourceChunk(BaseModel):
    chunk_id: uuid.UUID
    page_number: int | None
    snippet: str
    chunk_index: int


class ChatQueryResponse(BaseModel):
    session_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    sources: list[SourceChunk]
    found_in_document: bool


class ChatSessionResponse(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    title: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ChatMessageResponse(BaseModel):
    id: uuid.UUID
    role: str
    message_text: str
    created_at: datetime

    model_config = {"from_attributes": True}


# ── Processing ────────────────────────────────────────────────────────────────

class ProcessingJobResponse(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    status: str
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


# ── Generic ───────────────────────────────────────────────────────────────────

class MessageResponse(BaseModel):
    message: str


class ErrorResponse(BaseModel):
    detail: str
