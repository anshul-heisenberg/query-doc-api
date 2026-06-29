"""
app/main.py
────────────
FastAPI application entry point.

- Registers all routers under /api
- Sets up CORS
- Creates DB tables on startup
- Adds security response headers middleware
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.database import create_tables
from app.routes import auth, chat, documents, processing

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: ensure pgvector is enabled and tables exist."""
    logger.info("QueryDoc API starting up...")
    await create_tables()
    logger.info("Database tables verified ✓")
    yield
    logger.info("QueryDoc API shutting down.")


app = FastAPI(
    title="QueryDoc API",
    description=(
        "AI-powered secure document vault — upload, store, and chat with your documents. "
        "OCR powered by Gemini Vision (no Tesseract, no system binaries required)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ── CORS ──────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Security headers middleware ────────────────────────────────────────────────

@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# ── Global error handler ──────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(auth.router, prefix="/api")
app.include_router(documents.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(processing.router, prefix="/api")


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["health"])
async def health():
    """Render/Railway health check endpoint."""
    return {"status": "ok", "service": "QueryDoc API"}


@app.get("/", tags=["root"])
async def root():
    return {
        "service": "QueryDoc API",
        "version": "1.0.0",
        "docs": "/docs",
        "ocr_engine": "Gemini Vision (no system binaries)",
    }
