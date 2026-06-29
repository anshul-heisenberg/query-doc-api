# ─────────────────────────────────────────────────────────────────────────────
# QueryDoc API — Lean Dockerfile
# Base: python:3.12-slim  (~120 MB)
# System deps: NONE  (no tesseract, no libmagic OS package)
# All OCR via Gemini Vision API — zero binary footprint.
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.12-slim AS base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application code ─────────────────────────────────────────────────────
COPY . .

# ── Create storage directories ────────────────────────────────────────────────
RUN mkdir -p ./storage/uploads-private ./storage/processed-private

# ── Expose port ───────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Run with gunicorn ─────────────────────────────────────────────────────────
CMD ["gunicorn", "app.main:app", "--workers", "4", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000"]
