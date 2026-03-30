# backend/routers/extract.py
# ─────────────────────────────────────────────
# REST endpoint: POST /extract
#
# Accepts a receipt image, runs extraction,
# saves the result to SQLite, and returns JSON.
# ─────────────────────────────────────────────

import uuid
import shutil
import logging
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from backend.config import UPLOAD_DIR, ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_MB
from backend.database import get_db, ReceiptRecord

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/extract")
async def extract_receipt(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Upload a receipt image → extract structured information → return JSON.

    Request:  multipart/form-data  field name = "file"
    Response: JSON with fields: id, filename, extracted_data
    """
    # ── 1. Validate file extension ─────────────────────────────────────────
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            ),
        )

    # ── 2. Validate file size ──────────────────────────────────────────────
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB.",
        )

    # ── 3. Save image to disk ──────────────────────────────────────────────
    # Use a UUID to prevent filename collisions
    unique_name = f"{uuid.uuid4().hex}{suffix}"
    save_path   = UPLOAD_DIR / unique_name

    with open(save_path, "wb") as f:
        f.write(contents)

    logger.info("Saved uploaded file to %s", save_path)

    # ── 4. Run extraction ──────────────────────────────────────────────────
    # Import here to avoid circular imports; extractor is initialised in main.py
    from backend.main import extractor

    try:
        extracted = extractor.extract(str(save_path))
    except Exception as exc:
        # Clean up the saved file if extraction fails
        save_path.unlink(missing_ok=True)
        logger.exception("Extraction failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Extraction failed: {str(exc)}",
        )

    # ── 5. Save to database ────────────────────────────────────────────────
    record = ReceiptRecord(
        filename   = file.filename,
        image_path = str(save_path),
    )
    record.set_extracted_data(extracted)
    record.raw_ocr_text      = extracted.get("raw_text", "")
    record.extraction_method = extracted.get("extraction_method", "unknown")

    db.add(record)
    db.commit()
    db.refresh(record)

    logger.info("Saved receipt record id=%d", record.id)

    # ── 6. Return response ─────────────────────────────────────────────────
    return JSONResponse({
        "success":        True,
        "receipt_id":     record.id,
        "filename":       record.filename,
        "extracted_data": extracted,
        "created_at":     record.created_at.isoformat(),
    })


@router.get("/receipts")
def list_receipts(db: Session = Depends(get_db)):
    """
    Return all previously extracted receipts (newest first).
    Used by the UI to show history.
    """
    records = (
        db.query(ReceiptRecord)
          .order_by(ReceiptRecord.created_at.desc())
          .limit(50)
          .all()
    )

    return [
        {
            "id":               r.id,
            "filename":         r.filename,
            "extracted_data":   r.get_extracted_data(),
            "extraction_method": r.extraction_method,
            "created_at":       r.created_at.isoformat(),
        }
        for r in records
    ]


@router.get("/receipts/{receipt_id}")
def get_receipt(receipt_id: int, db: Session = Depends(get_db)):
    """Return a single receipt by database ID."""
    record = db.query(ReceiptRecord).filter(ReceiptRecord.id == receipt_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Receipt not found.")

    return {
        "id":               record.id,
        "filename":         record.filename,
        "extracted_data":   record.get_extracted_data(),
        "extraction_method": record.extraction_method,
        "created_at":       record.created_at.isoformat(),
    }
