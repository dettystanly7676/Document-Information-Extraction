# backend/routers/query.py
# ─────────────────────────────────────────────
# REST endpoint: POST /query
#
# Accepts a natural-language question + a receipt_id,
# and returns a grounded answer from the extracted data.
# ─────────────────────────────────────────────

import logging
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.database import get_db, ReceiptRecord
from services.qa_service import answer_question

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Request schema ─────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Body of a POST /query request.
    receipt_id: the database ID of the receipt to query.
                If None, the most recent receipt is used.
    question:   the natural-language question.
    """
    receipt_id: int | None = None
    question:   str


# ── Endpoint ───────────────────────────────────────────────────────────────────

@router.post("/query")
def query_receipt(body: QueryRequest, db: Session = Depends(get_db)):
    """
    Answer a natural-language question about a specific receipt.

    Request body (JSON):
        { "receipt_id": 1, "question": "What is the total amount?" }

    Response:
        { "answer": "The total amount is ..." }
    """
    # ── Find the receipt ───────────────────────────────────────────────────
    if body.receipt_id is not None:
        record = db.query(ReceiptRecord).filter(
            ReceiptRecord.id == body.receipt_id
        ).first()
        if not record:
            raise HTTPException(
                status_code=404,
                detail=f"Receipt with id={body.receipt_id} not found.",
            )
    else:
        # Fall back to the most recent receipt
        record = (
            db.query(ReceiptRecord)
              .order_by(ReceiptRecord.created_at.desc())
              .first()
        )
        if not record:
            raise HTTPException(
                status_code=404,
                detail="No receipts found. Please upload a receipt first.",
            )

    # ── Get extracted data ─────────────────────────────────────────────────
    extracted_data = record.get_extracted_data()

    # ── Generate answer ────────────────────────────────────────────────────
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = answer_question(question, extracted_data)

    logger.info(
        "Answered question '%s' for receipt id=%d: %s",
        question, record.id, answer[:80]
    )

    return JSONResponse({
        "success":    True,
        "receipt_id": record.id,
        "question":   question,
        "answer":     answer,
    })
