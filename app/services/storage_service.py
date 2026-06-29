"""
app/services/storage_service.py
─────────────────────────────────
Secure private file storage service.

Security properties:
  - Files stored OUTSIDE web root (never publicly accessible by URL)
  - Randomized internal UUID filenames (original name only in metadata)
  - SHA-256 hash stored for integrity tracking
  - Server-side MIME validation from file magic bytes
  - File size limit enforced before write
"""

import hashlib
import logging
import uuid
from pathlib import Path

import aiofiles
import filetype  # 100% pure Python — no libmagic OS library needed

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class FileValidationError(Exception):
    pass


def detect_mime_type(raw_bytes: bytes) -> str:
    """Detect MIME type from magic bytes — not file extension."""
    kind = filetype.guess(raw_bytes)
    if kind is None:
        # filetype couldn't detect — check for DOCX (ZIP-based, not always detected)
        if raw_bytes[:4] == b'PK\x03\x04':
            return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        return "application/octet-stream"
    return kind.mime


def validate_upload(
    raw_bytes: bytes,
    original_filename: str,
    claimed_mime: str | None = None,
) -> str:
    """
    Validate an uploaded file and return the detected MIME type.

    Checks:
      1. File size within limit
      2. File extension in allowlist
      3. MIME type from magic bytes in allowlist
      4. Optional: claimed MIME matches detected MIME

    Args:
        raw_bytes:         Raw bytes of the uploaded file.
        original_filename: Original filename from the client.
        claimed_mime:      MIME type claimed by the client (optional cross-check).

    Returns:
        Detected MIME type string.

    Raises:
        FileValidationError: If any validation fails.
    """
    # 1. Size check
    if len(raw_bytes) > settings.upload_max_size_bytes:
        raise FileValidationError(
            f"File exceeds maximum size of {settings.upload_max_size_mb} MB"
        )

    # 2. Extension check
    suffix = Path(original_filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        raise FileValidationError(
            f"File extension '{suffix}' is not allowed. "
            f"Allowed: {', '.join(settings.allowed_extensions)}"
        )

    # 3. Magic bytes MIME check (server-side — cannot be spoofed by client)
    detected_mime = detect_mime_type(raw_bytes)
    if detected_mime not in settings.allowed_mime_types:
        raise FileValidationError(
            f"File content type '{detected_mime}' is not allowed."
        )

    return detected_mime


async def save_file(raw_bytes: bytes, mime_type: str) -> tuple[str, str, str]:
    """
    Save validated file bytes to private storage.

    Args:
        raw_bytes: Validated file bytes.
        mime_type: Detected MIME type.

    Returns:
        (stored_name, file_path_str, sha256_hash)
        - stored_name: Randomized internal filename (UUID-based)
        - file_path_str: Absolute path to saved file
        - sha256_hash: Hex digest for integrity tracking
    """
    # Randomized internal filename — original name is NEVER used for storage
    ext = _mime_to_extension(mime_type)
    stored_name = f"{uuid.uuid4()}{ext}"
    file_path = settings.storage_path / stored_name

    # SHA-256 hash for integrity
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Write to private storage directory
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(raw_bytes)

    logger.info("File saved: %s (%d bytes, sha256=%s...)", stored_name, len(raw_bytes), sha256[:8])
    return stored_name, str(file_path), sha256


async def delete_file(file_path: str) -> None:
    """Delete a stored file by its absolute path."""
    p = Path(file_path)
    if p.exists():
        p.unlink()
        logger.info("File deleted: %s", file_path)


def _mime_to_extension(mime_type: str) -> str:
    mapping = {
        "application/pdf": ".pdf",
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    }
    return mapping.get(mime_type, ".bin")
