# backend/config.py
# ─────────────────────────────────────────────
# Central configuration for the entire app.
# Change MODEL_PATH once you have a fine-tuned model.
# ─────────────────────────────────────────────

import os
from pathlib import Path

# Project root (one level above backend/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Where uploaded receipt images are stored
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Path to the fine-tuned LayoutLM model folder.
# Set this AFTER you have run training/finetune.py
MODEL_PATH = str(BASE_DIR / "models" / "layoutlm-finetuned")

# SQLite database file
DATABASE_URL = f"sqlite:///{BASE_DIR / 'data' / 'receipts.db'}"

# Maximum image upload size (5 MB)
MAX_UPLOAD_SIZE_MB = 5

# Allowed image extensions
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
