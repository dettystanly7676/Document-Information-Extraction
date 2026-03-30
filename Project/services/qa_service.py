# services/qa_service.py
# ─────────────────────────────────────────────
# Question Answering service.
#
# Approach: "Grounded retrieval" — answers are always based on the
# structured data we extracted from the receipt, never hallucinated.
#
# How it works:
#   1. Parse the user's question to identify the intent
#      (total? date? vendor? receipt id? menu items? summary?)
#   2. Look up the relevant field from the extracted receipt data.
#   3. Return a natural-language answer.
#
# This approach is reliable, fast, works offline, and guarantees
# answers are grounded in the actual receipt data.
# ─────────────────────────────────────────────

import re
import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ── Intent keywords ────────────────────────────────────────────────────────────
# These lists map natural-language question patterns to receipt fields.
TOTAL_KEYWORDS    = ["total", "amount", "price", "cost", "pay", "charge", "bill", "due", "much"]
DATE_KEYWORDS     = ["date", "when", "day", "time", "purchased", "bought"]
VENDOR_KEYWORDS   = ["vendor", "store", "shop", "merchant", "restaurant", "from", "where", "who", "seller", "company", "name"]
RECEIPT_KEYWORDS  = ["receipt", "id", "number", "reference", "order", "invoice", "no", "#"]
MENU_KEYWORDS     = ["item", "product", "order", "menu", "bought", "purchase", "list", "what did", "include"]
SUMMARY_KEYWORDS  = ["summary", "tell me", "show me", "about", "detail", "information", "all", "overview"]


def _detect_intent(question: str) -> str:
    """
    Classify the question into one of: total, date, vendor,
    receipt_id, menu_items, summary, unknown.
    """
    q = question.lower()

    # Score each intent by counting matching keywords
    scores = {
        "total":      sum(kw in q for kw in TOTAL_KEYWORDS),
        "date":       sum(kw in q for kw in DATE_KEYWORDS),
        "vendor":     sum(kw in q for kw in VENDOR_KEYWORDS),
        "receipt_id": sum(kw in q for kw in RECEIPT_KEYWORDS),
        "menu_items": sum(kw in q for kw in MENU_KEYWORDS),
        "summary":    sum(kw in q for kw in SUMMARY_KEYWORDS),
    }

    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "unknown"


def answer_question(question: str, extracted_data: dict) -> str:
    """
    Generate a grounded natural-language answer from the extracted receipt data.

    Args:
        question      : The user's question string.
        extracted_data: Dict of fields extracted from the receipt.

    Returns:
        A plain-English answer string.
    """
    if not extracted_data:
        return (
            "I don't have any receipt data to answer from. "
            "Please upload and extract a receipt first."
        )

    intent = _detect_intent(question)
    logger.info("Detected intent: %s for question: %s", intent, question)

    # ── Total amount ──────────────────────────────────────────────────────────
    if intent == "total":
        val = extracted_data.get("total_amount")
        if val:
            return f"The total amount on this receipt is **{val}**."
        return "I couldn't find a total amount on this receipt."

    # ── Date ──────────────────────────────────────────────────────────────────
    if intent == "date":
        val = extracted_data.get("date")
        if val:
            return f"The date on this receipt is **{val}**."
        return "I couldn't find a date on this receipt."

    # ── Vendor / Store ────────────────────────────────────────────────────────
    if intent == "vendor":
        val = extracted_data.get("vendor_name")
        if val:
            return f"This receipt is from **{val}**."
        return "I couldn't identify the vendor/store name on this receipt."

    # ── Receipt ID ────────────────────────────────────────────────────────────
    if intent == "receipt_id":
        val = extracted_data.get("receipt_id")
        if val:
            return f"The receipt ID / reference number is **{val}**."
        return "I couldn't find a receipt ID or order number on this receipt."

    # ── Menu items ────────────────────────────────────────────────────────────
    if intent == "menu_items":
        items = extracted_data.get("menu_items", [])
        if items:
            item_list = "\n".join(f"• {item}" for item in items[:20])
            return f"Items found on this receipt:\n{item_list}"
        return "I couldn't identify individual items on this receipt."

    # ── Summary ───────────────────────────────────────────────────────────────
    if intent == "summary":
        parts = []
        if extracted_data.get("vendor_name"):
            parts.append(f"**Vendor:** {extracted_data['vendor_name']}")
        if extracted_data.get("date"):
            parts.append(f"**Date:** {extracted_data['date']}")
        if extracted_data.get("total_amount"):
            parts.append(f"**Total:** {extracted_data['total_amount']}")
        if extracted_data.get("receipt_id"):
            parts.append(f"**Receipt ID:** {extracted_data['receipt_id']}")
        items = extracted_data.get("menu_items", [])
        if items:
            parts.append(f"**Items found:** {len(items)}")

        if parts:
            return "Here's a summary of this receipt:\n\n" + "\n".join(parts)
        return "I have very limited information from this receipt."

    # ── Unknown / general ─────────────────────────────────────────────────────
    # Try to give a helpful answer anyway based on all available data
    lines = []
    if extracted_data.get("vendor_name"):
        lines.append(f"Vendor: {extracted_data['vendor_name']}")
    if extracted_data.get("date"):
        lines.append(f"Date: {extracted_data['date']}")
    if extracted_data.get("total_amount"):
        lines.append(f"Total: {extracted_data['total_amount']}")
    if extracted_data.get("receipt_id"):
        lines.append(f"Receipt ID: {extracted_data['receipt_id']}")

    if lines:
        return (
            "I'm not sure exactly what you're asking, but here's what I know "
            "about this receipt:\n\n" + "\n".join(lines)
        )

    return (
        "I couldn't understand that question. Try asking about: "
        "total amount, date, vendor name, receipt ID, or items."
    )
