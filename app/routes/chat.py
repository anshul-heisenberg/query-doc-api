"""
app/routes/chat.py
───────────────────
Chat Q&A endpoints: query a document, list sessions, get messages.
"""

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from fastapi.responses import StreamingResponse
from fastapi.encoders import jsonable_encoder
import json

from app.core.database import get_db
from app.models.db import ChatMessage, ChatSession, Document, DocumentChunk, User
from app.models.schemas import (
    ChatMessageResponse,
    ChatQueryRequest,
    ChatQueryResponse,
    ChatSessionResponse,
    PublicChatQueryRequest,
    SourceChunk,
    MessageResponse,
)
from app.routes.deps import get_current_user
from app.services.llm_service import generate_answer, generate_answer_stream
from app.services.retrieval_service import retrieve_relevant_chunks
from app.core.config import get_settings

router = APIRouter(prefix="/chat", tags=["chat"])
settings = get_settings()


@router.post("/query", response_model=ChatQueryResponse)
async def query_document(
    body: ChatQueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Ask a question about a specific document.

    Flow:
      1. Verify document is owned & indexed.
      2. Get or create a chat session.
      3. Embed the question + retrieve top-k relevant chunks.
      4. Send chunks to Gemini for grounded answer.
      5. Persist user message + assistant answer.
      6. Return answer with source citations.
    """
    # Verify document is ready
    doc_result = await db.execute(
        select(Document).where(
            Document.id == body.document_id,
            Document.user_id == current_user.id,
        )
    )
    document = doc_result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if document.status != "indexed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document is not ready for Q&A (status: {document.status}).",
        )

    # Get or create session
    session = await _get_or_create_session(body, current_user, db)

    # Retrieve relevant chunks (includes ownership check)
    chunks = await retrieve_relevant_chunks(
        db=db,
        document_id=body.document_id,
        user_id=current_user.id,
        question=body.question,
        top_k=settings.max_retrieval_chunks,
    )

    # Generate grounded answer
    answer_result = await generate_answer(question=body.question, chunks=chunks)

    # Persist user question
    user_msg = ChatMessage(
        session_id=session.id,
        role="user",
        message_text=body.question,
    )
    db.add(user_msg)

    # Persist assistant answer
    assistant_msg = ChatMessage(
        session_id=session.id,
        role="assistant",
        message_text=answer_result.answer,
        source_chunk_ids=[str(cid) for cid in answer_result.cited_chunk_ids],
    )
    db.add(assistant_msg)
    await db.flush()

    # Build source snippets for response
    sources = await _build_sources(answer_result.cited_chunk_ids, db)

    return ChatQueryResponse(
        session_id=session.id,
        message_id=assistant_msg.id,
        answer=answer_result.answer,
        sources=sources,
        found_in_document=answer_result.found_in_document,
    )


@router.post("/query/stream")
async def query_document_stream(
    body: ChatQueryRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Stream a grounded answer using Server-Sent Events (SSE).
    """
    doc_result = await db.execute(
        select(Document).where(
            Document.id == body.document_id,
            Document.user_id == current_user.id,
        )
    )
    document = doc_result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    if document.status != "indexed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Document is not ready for Q&A (status: {document.status}).",
        )

    session = await _get_or_create_session(body, current_user, db)

    chunks = await retrieve_relevant_chunks(
        db=db,
        document_id=body.document_id,
        user_id=current_user.id,
        question=body.question,
        top_k=settings.max_retrieval_chunks,
    )

    user_msg = ChatMessage(
        session_id=session.id,
        role="user",
        message_text=body.question,
    )
    db.add(user_msg)
    await db.commit()

    async def event_generator():
        full_answer = ""
        found = True
        
        try:
            stream = generate_answer_stream(body.question, chunks)
            async for chunk_text in stream:
                full_answer += chunk_text
                yield f"data: {json.dumps({'type': 'chunk', 'text': chunk_text})}\n\n"
            
            if full_answer == "Not found in this document.":
                found = False

            assistant_msg = ChatMessage(
                session_id=session.id,
                role="assistant",
                message_text=full_answer,
                source_chunk_ids=[str(cid.id) for cid in chunks] if found else [],
            )
            db.add(assistant_msg)
            await db.commit()

            sources = await _build_sources([c.id for c in chunks] if found else [], db)
            sources_dicts = jsonable_encoder(sources)
            
            yield f"data: {json.dumps({'type': 'done', 'message_id': str(assistant_msg.id), 'sources': sources_dicts, 'session_id': str(session.id)})}\n\n"
        
        except Exception as e:
            import logging
            logging.getLogger(__name__).error("Error in streaming: %s", e)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/public/{share_token}/stream")
async def query_public_document_stream(
    share_token: str,
    body: PublicChatQueryRequest,
    db: AsyncSession = Depends(get_db),
):
    """Query a shared document and stream the response via SSE."""
    # Find shared document
    doc_result = await db.execute(
        select(Document).where(Document.share_token == share_token, Document.is_shared == True)
    )
    document = doc_result.scalar_one_or_none()
    if not document:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found or not shared.")

    # We will attribute the chat session to the document owner
    owner_result = await db.execute(select(User).where(User.id == document.user_id))
    owner = owner_result.scalar_one()

    # Reuse the same request object for inner methods
    inner_body = ChatQueryRequest(document_id=document.id, question=body.question, session_id=body.session_id)
    session = await _get_or_create_session(inner_body, owner, db)

    async def event_generator():
        try:
            chunks, found = await _get_context_and_check(inner_body, db)
            
            # Save user message
            user_msg = ChatMessage(
                session_id=session.id,
                role="user",
                message_text=inner_body.question,
                source_chunk_ids=None,
            )
            db.add(user_msg)
            await db.commit()

            assistant_msg = ChatMessage(
                session_id=session.id,
                role="assistant",
                message_text="",
                source_chunk_ids=[str(c.id) for c in chunks] if found else [],
            )
            db.add(assistant_msg)
            await db.commit()

            async for chunk_text in generate_answer_stream(inner_body.question, chunks, found):
                assistant_msg.message_text += chunk_text
                yield f"data: {json.dumps({'type': 'chunk', 'text': chunk_text})}\n\n"

            await db.commit()
            sources = await _build_sources([c.id for c in chunks] if found else [], db)
            sources_dicts = jsonable_encoder(sources)
            yield f"data: {json.dumps({'type': 'done', 'message_id': str(assistant_msg.id), 'sources': sources_dicts, 'session_id': str(session.id)})}\n\n"
        
        except Exception as e:
            import logging
            logging.getLogger(__name__).error("Error in streaming: %s", e)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/sessions/{document_id}", response_model=list[ChatSessionResponse])
async def list_sessions(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List all chat sessions for a specific document."""
    # Verify ownership
    doc_result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    if not doc_result.scalar_one_or_none():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    result = await db.execute(
        select(ChatSession)
        .where(
            ChatSession.document_id == document_id,
            ChatSession.user_id == current_user.id,
        )
        .order_by(ChatSession.created_at.desc())
    )
    return result.scalars().all()


@router.get("/messages/{session_id}", response_model=list[ChatMessageResponse])
async def get_messages(
    session_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Get all messages in a chat session. Enforces user ownership of the session."""
    session_result = await db.execute(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
    )
    session = session_result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
    )
    return result.scalars().all()


@router.delete("/sessions/{session_id}", response_model=MessageResponse)
async def delete_session(
    session_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Delete a chat session."""
    session_result = await db.execute(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
    )
    session = session_result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    await db.delete(session)
    await db.commit()
    return MessageResponse(message="Session deleted successfully.")


# ── Helpers ────────────────────────────────────────────────────────────────────

async def _get_or_create_session(
    body: ChatQueryRequest,
    user: User,
    db: AsyncSession,
) -> ChatSession:
    """Return existing session or create a new one."""
    if body.session_id:
        result = await db.execute(
            select(ChatSession).where(
                ChatSession.id == body.session_id,
                ChatSession.user_id == user.id,
                ChatSession.document_id == body.document_id,
            )
        )
        session = result.scalar_one_or_none()
        if session:
            return session

    # Create a new session with a title derived from the first question
    title = body.question[:80] + ("..." if len(body.question) > 80 else "")
    session = ChatSession(
        user_id=user.id,
        document_id=body.document_id,
        title=title,
    )
    db.add(session)
    await db.flush()
    return session


async def _build_sources(
    chunk_ids: list[uuid.UUID],
    db: AsyncSession,
) -> list[SourceChunk]:
    """Fetch chunk details and build SourceChunk objects for the response."""
    if not chunk_ids:
        return []

    result = await db.execute(
        select(DocumentChunk).where(DocumentChunk.id.in_(chunk_ids))
    )
    chunks = result.scalars().all()

    return [
        SourceChunk(
            chunk_id=chunk.id,
            page_number=chunk.page_number,
            snippet=chunk.chunk_text[:300] + ("..." if len(chunk.chunk_text) > 300 else ""),
            chunk_index=chunk.chunk_index,
        )
        for chunk in chunks
    ]
