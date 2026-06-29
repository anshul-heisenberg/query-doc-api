"""
app/core/config.py
──────────────────
Centralised settings loaded from environment variables / .env file.
Powered by pydantic-settings — no os.environ spaghetti.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_env: str = "development"
    app_secret_key: str = "change-me"
    app_allowed_origins: str = "*"

    # ── Database ─────────────────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://querydoc:querydoc@localhost:5432/querydoc"

    # ── Google Gemini ─────────────────────────────────────────────────────────
    # One key powers: Vision OCR, text-embedding-004, and chat completion.
    # No Tesseract. No other external APIs. Zero system binary dependencies.
    gemini_api_key: str
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-2"
    gemini_embedding_dimensions: int = 768  # text-embedding-004 output size

    # ── File Upload ───────────────────────────────────────────────────────────
    upload_max_size_mb: int = 100
    storage_base_path: str = "./storage/uploads-private"

    # Allowed MIME types — validated server-side from file magic bytes
    allowed_mime_types: list[str] = [
        "application/pdf",
        "image/png",
        "image/jpeg",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ]
    allowed_extensions: list[str] = [".pdf", ".png", ".jpg", ".jpeg", ".docx"]

    # ── JWT ───────────────────────────────────────────────────────────────────
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 1440  # 24 h

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = 800          # characters per chunk
    chunk_overlap: int = 150       # overlap between consecutive chunks
    max_retrieval_chunks: int = 6  # top-k chunks sent to Gemini for answer

    @property
    def upload_max_size_bytes(self) -> int:
        return self.upload_max_size_mb * 1024 * 1024

    @property
    def storage_path(self) -> Path:
        p = Path(self.storage_base_path)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def allowed_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.app_allowed_origins.split(",") if o.strip()]
        # If deploying to Render, the host property might just be the domain
        # Ensure origins have a scheme for CORS to work
        processed_origins = []
        for o in origins:
            if o == "*":
                processed_origins.append("*")
            elif not o.startswith("http"):
                processed_origins.append(f"https://{o}")
                processed_origins.append(f"http://{o}") # Fallback for local
            else:
                processed_origins.append(o)
        return processed_origins


@lru_cache
def get_settings() -> Settings:
    return Settings()
