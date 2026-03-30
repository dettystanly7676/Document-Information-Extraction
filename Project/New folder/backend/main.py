# backend/main.py
# ─────────────────────────────────────────────
# FastAPI application factory.
# Starts the database, loads the extraction model,
# and registers all API routes.
# ─────────────────────────────────────────────

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from backend.config import MODEL_PATH, BASE_DIR
from backend.database import create_tables
from backend.routers import extract as extract_router
from backend.routers import query  as query_router
from services.extractor import ReceiptExtractor

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── DB tables ─────────────────────────────────────────────────────────────────
create_tables()

# ── Load extractor ────────────────────────────────────────────────────────────
extractor = ReceiptExtractor(model_path=MODEL_PATH)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Receipt Extractor API",
    description=(
        "Extract structured information from receipt images "
        "and answer natural-language questions about them. "
        "OCR powered by PaddleOCR."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(extract_router.router, tags=["Extraction"])
app.include_router(query_router.router,   tags=["Question Answering"])

# ── Frontend ──────────────────────────────────────────────────────────────────
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOADS_DIR  = BASE_DIR / "uploads"

app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["System"])
def health():
    """Returns server status and which extraction mode is active."""
    return {
        "status":          "ok",
        "ocr_engine":      "paddleocr",
        "model_loaded":    extractor.model_loaded,
        "extraction_mode": "layoutlm+paddleocr" if extractor.model_loaded else "paddleocr+regex",
    }
