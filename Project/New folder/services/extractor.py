# services/extractor.py
# ─────────────────────────────────────────────
# Receipt information extraction service.
#
# Pipeline:
#   1. Open the receipt image.
#   2. Run EasyOCR to get every word + its bounding box.
#      (EasyOCR replaces PaddleOCR — it is pure-pip, works on Windows
#       without any C++ oneDNN / PIR executor issues.)
#   3. If a fine-tuned LayoutLM model exists → classify tokens.
#   4. Always run regex post-processing to fill missing fields.
#   5. Return a clean JSON dict.
# ─────────────────────────────────────────────

import re
import os
import logging
from pathlib import Path
from typing import Optional, Tuple, List

import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ── EasyOCR singleton ─────────────────────────────────────────────────────────
# EasyOCR is loaded once and reused across all requests.
# It is a pure-Python/PyTorch library — no PaddlePaddle, no oneDNN,
# no C++ runtime surprises on Windows.

_easy_ocr = None

def _get_easy_ocr():
    """
    Return a singleton easyocr.Reader instance (English).
    Downloads model weights on first run (~100 MB, cached afterwards).
    """
    global _easy_ocr
    if _easy_ocr is not None:
        return _easy_ocr

    try:
        import easyocr
    except ImportError:
        raise RuntimeError(
            "EasyOCR is not installed.\n"
            "Run:  pip install easyocr"
        )

    logger.info("Initialising EasyOCR (gpu=%s) ...", torch.cuda.is_available())
    _easy_ocr = easyocr.Reader(
        ["en"],
        gpu=torch.cuda.is_available(),
        verbose=False,
    )
    logger.info("EasyOCR initialised OK.")
    return _easy_ocr


# ── Label scheme ──────────────────────────────────────────────────────────────
LABEL_NAMES = [
    "O",
    "B-TOTAL", "I-TOTAL",
    "B-DATE",  "I-DATE",
    "B-VENDOR","I-VENDOR",
    "B-MENU",  "I-MENU",
]
ID2LABEL   = {i: label for i, label in enumerate(LABEL_NAMES)}
LABEL2ID   = {label: i for i, label in enumerate(LABEL_NAMES)}
NUM_LABELS = len(LABEL_NAMES)


# ── Extractor ─────────────────────────────────────────────────────────────────

class ReceiptExtractor:
    """
    Extracts key fields from receipt images.
    Pipeline: EasyOCR -> LayoutLM (if trained) -> regex fallback -> merge
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model        = None
        self.tokenizer    = None
        self.model_loaded = False

        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
        else:
            logger.info(
                "No fine-tuned model at '%s'. Using regex fallback. "
                "Run training/finetune.py to train a model.",
                model_path,
            )

    # ── Model loading ──────────────────────────────────────────────────────────

    def _load_model(self, model_path: str):
        try:
            from transformers import LayoutLMTokenizerFast, LayoutLMForTokenClassification
            logger.info("Loading LayoutLM model from %s ...", model_path)
            self.tokenizer = LayoutLMTokenizerFast.from_pretrained(model_path)
            self.model = LayoutLMForTokenClassification.from_pretrained(
                model_path,
                num_labels=NUM_LABELS,
                id2label=ID2LABEL,
                label2id=LABEL2ID,
            )
            self.model.eval()
            self.model_loaded = True
            logger.info("LayoutLM model loaded successfully.")
        except Exception as exc:
            logger.warning("Could not load model: %s -- falling back to regex.", exc)

    # ── EasyOCR ───────────────────────────────────────────────────────────────

    def _run_ocr(self, image_path: str) -> Tuple[List[str], List[List[int]], str]:
        """
        Run EasyOCR on a receipt image.

        EasyOCR returns a list of:
            (bbox, text, confidence)
        where bbox is [[x1,y1],[x2,y1],[x2,y2],[x1,y2]] (4 corner points).

        Returns:
            words    - list of word strings
            boxes    - list of [x1, y1, x2, y2] normalised to 0-1000
            raw_text - full OCR text as a newline-joined string
        """
        image  = Image.open(image_path).convert("RGB")
        width, height = image.size

        reader = _get_easy_ocr()

        raw_result = reader.readtext(str(image_path), detail=1, paragraph=False)

        words:     List[str]       = []
        boxes:     List[List[int]] = []
        raw_lines: List[str]       = []

        if not raw_result:
            logger.warning("EasyOCR returned empty result for %s", image_path)
            return words, boxes, ""

        for (bbox, text, confidence) in raw_result:
            text = text.strip()
            if not text or confidence < 0.25:
                continue

            raw_lines.append(text)

            try:
                xs = [float(pt[0]) for pt in bbox]
                ys = [float(pt[1]) for pt in bbox]
            except (TypeError, IndexError):
                continue

            x1 = max(0, min(1000, int(1000 * min(xs) / width)))
            y1 = max(0, min(1000, int(1000 * min(ys) / height)))
            x2 = max(0, min(1000, int(1000 * max(xs) / width)))
            y2 = max(0, min(1000, int(1000 * max(ys) / height)))

            if x2 <= x1: x2 = x1 + 1
            if y2 <= y1: y2 = y1 + 1

            line_words = text.split()
            if not line_words:
                continue

            line_width = max(1, x2 - x1)
            word_width = line_width // len(line_words)

            for w_idx, word in enumerate(line_words):
                wx1 = min(999, x1 + w_idx * word_width)
                wx2 = min(1000, wx1 + word_width)
                if wx2 <= wx1:
                    wx2 = wx1 + 1
                words.append(word)
                boxes.append([wx1, y1, wx2, y2])

        raw_text = "\n".join(raw_lines)
        logger.info(
            "EasyOCR: %d words across %d lines from '%s'",
            len(words), len(raw_lines), Path(image_path).name,
        )
        return words, boxes, raw_text

    # ── LayoutLM inference ────────────────────────────────────────────────────

    def _extract_with_model(self, words: list, boxes: list) -> dict:
        encoding = self.tokenizer(
            words,
            boxes=boxes,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
            is_split_into_words=True,
        )

        with torch.no_grad():
            outputs = self.model(**encoding)

        predictions = torch.argmax(outputs.logits, dim=2)[0].tolist()
        word_ids    = encoding.word_ids(batch_index=0)

        word_preds: dict = {}
        for token_idx, word_id in enumerate(word_ids):
            if word_id is None or word_id in word_preds:
                continue
            word_preds[word_id] = ID2LABEL[predictions[token_idx]]

        total_tokens, date_tokens, vendor_tokens, menu_tokens = [], [], [], []
        for word_idx, label in word_preds.items():
            if word_idx >= len(words):
                continue
            word = words[word_idx]
            if   "TOTAL"  in label: total_tokens.append(word)
            elif "DATE"   in label: date_tokens.append(word)
            elif "VENDOR" in label: vendor_tokens.append(word)
            elif "MENU"   in label: menu_tokens.append(word)

        return {
            "total_amount": " ".join(total_tokens) or None,
            "date":         " ".join(date_tokens)  or None,
            "vendor_name":  " ".join(vendor_tokens) or None,
            "menu_items":   menu_tokens,
        }

    # ── Regex fallback ────────────────────────────────────────────────────────

    def _extract_with_regex(self, text: str) -> dict:
        result = {
            "total_amount": None,
            "date":         None,
            "vendor_name":  None,
            "receipt_id":   None,
            "menu_items":   [],
        }

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        # Total amount
        for pat in [
            r"(?:grand\s*total|total\s*amount|amount\s*due|net\s*total|total)"
            r"[\s:]*[\$\u20b9\u20ac\xa3\xa5]?\s*([\d,]+\.?\d*)",
            r"[\$\u20b9\u20ac\xa3\xa5]\s*([\d,]+\.\d{2})\b",
            r"\bTOTAL[\s:]+([\d,]+\.?\d*)",
        ]:
            m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
            if m:
                result["total_amount"] = m.group(1).replace(",", "").strip()
                break

        # Date
        for pat in [
            r"\b(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\b",
            r"\b(\d{4}[/\-\.]\d{2}[/\-\.]\d{2})\b",
            r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
            r"[a-z]*\.?\s+\d{2,4})\b",
            r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
            r"\s+\d{1,2},?\s+\d{4})\b",
        ]:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                result["date"] = m.group(1).strip()
                break

        # Receipt ID
        m = re.search(
            r"(?:receipt|order|invoice|bill|ref|no\.?|#)[\s:#]+([A-Z0-9\-]{4,20})\b",
            text, re.IGNORECASE,
        )
        if m:
            candidate = m.group(1).strip()
            if not re.fullmatch(r"(19|20)\d{2}", candidate):
                result["receipt_id"] = candidate

        # Vendor name -- first meaningful alphabetic line
        for line in lines[:5]:
            if len(line) >= 3 and re.search(r"[A-Za-z]", line):
                if not re.match(
                    r"^[\d/\-\.]+$|^(receipt|invoice|bill|date|total|tel|phone|www)",
                    line, re.IGNORECASE,
                ):
                    result["vendor_name"] = line
                    break

        # Menu items
        item_re = re.compile(
            r"^(.{2,35}?)\s{2,}(?:x\s*\d+\s*)?[\$\u20b9\u20ac\xa3\xa5]?\s*([\d,]+(?:\.\d{2})?)\s*$",
            re.MULTILINE,
        )
        seen: set = set()
        for m in item_re.finditer(text):
            name = m.group(1).strip().rstrip(".")
            try:
                price = float(m.group(2).replace(",", ""))
            except ValueError:
                continue
            if price <= 0 or price > 1_000_000:
                continue
            if re.search(
                r"total|subtotal|tax|vat|tip|service|change|cash|discount",
                name, re.IGNORECASE,
            ):
                continue
            key = name.lower()
            if key not in seen:
                seen.add(key)
                result["menu_items"].append({"name": name, "price": price})

        return result

    # ── Public API ─────────────────────────────────────────────────────────────

    def extract(self, image_path: str) -> dict:
        """
        Full pipeline: EasyOCR -> LayoutLM/regex -> merge.
        Returns a dict ready to be stored as JSON.
        """
        words, boxes, raw_text = self._run_ocr(image_path)

        model_result = (
            self._extract_with_model(words, boxes)
            if self.model_loaded and words
            else {}
        )

        regex_result = self._extract_with_regex(raw_text)

        final = {
            "total_amount": model_result.get("total_amount") or regex_result.get("total_amount"),
            "date":         model_result.get("date")         or regex_result.get("date"),
            "vendor_name":  model_result.get("vendor_name")  or regex_result.get("vendor_name"),
            "receipt_id":   regex_result.get("receipt_id"),
            "menu_items":   model_result.get("menu_items")   or regex_result.get("menu_items", []),
            "raw_text":          raw_text,
            "word_count":        len(words),
            "extraction_method": "layoutlm+easyocr" if self.model_loaded else "easyocr+regex",
        }
        return final