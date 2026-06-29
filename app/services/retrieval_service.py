"""
app/services/retrieval_service.py
───────────────────────────────────
pgvector similarity search — retrieve the top-k most relevant chunks
for a given query embedding, scoped to a specific document.

Document-level scoping ensures no cross-document data leaks.
"""

import logging
import uuid

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db import DocumentChunk
from app.services.embedding_service import embed_text

logger = logging.getLogger(__name__)


async def retrieve_relevant_chunks(
    db: AsyncSession,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    question: str,
    top_k: int = 6,
) -> list[DocumentChunk]:
    """
    Embed the question and retrieve the top-k most similar chunks
    from the specified document, enforcing user-level ownership check.

    Args:
        db:          Async DB session.
        document_id: The document to search within.
        user_id:     The requesting user — used to verify ownership.
        question:    The user's natural-language question.
        top_k:       Number of chunks to return.

    Returns:
        List of DocumentChunk ORM objects, ordered by similarity (closest first).
    """
    # Verify document belongs to this user (ownership check before any retrieval)
    from app.models.db import Document
    doc_check = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
    )
    document = doc_check.scalar_one_or_none()
    if document is None:
        raise PermissionError(f"Document {document_id} not accessible by user {user_id}")

    if document.status != "indexed":
        raise ValueError(f"Document {document_id} is not yet indexed (status: {document.status})")

    # Embed the question
    query_embedding = await embed_text(question)

    # pgvector cosine similarity search scoped to this document
    # <=> is cosine distance; lower = more similar
    result = await db.execute(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .where(DocumentChunk.embedding.isnot(None))
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(top_k)
    )
    chunks = result.scalars().all()

    logger.info(
        "Retrieved %d chunks for document %s (question len=%d)",
        len(chunks), document_id, len(question)
    )
    return list(chunks)
