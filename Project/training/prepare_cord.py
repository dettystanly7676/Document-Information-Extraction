# training/prepare_cord.py
# ─────────────────────────────────────────────
# Step 1 of training: Download the CORD v2 dataset from Hugging Face
# and convert it into the format our fine-tuning script expects.
#
# CORD (Consolidated Receipt Dataset) is a public dataset of receipt
# images with OCR text and labelled fields. It is the standard
# benchmark for document information extraction.
#
# Run this script ONCE before finetune.py:
#   python training/prepare_cord.py
#
# Output: training/cord_data/train.json  and  training/cord_data/val.json
# Each JSON file contains a list of samples, where each sample has:
#   - words:  list of word strings
#   - boxes:  list of [x1, y1, x2, y2] normalised to 0-1000
#   - labels: list of BIO label strings matching our label scheme
# ─────────────────────────────────────────────

import os
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── Our simplified label set ───────────────────────────────────────────────────
# CORD has 30+ fine-grained labels; we map them to 9 simplified ones.
LABEL_NAMES = [
    "O",
    "B-TOTAL", "I-TOTAL",
    "B-DATE",  "I-DATE",
    "B-VENDOR","I-VENDOR",
    "B-MENU",  "I-MENU",
]
LABEL2ID = {l: i for i, l in enumerate(LABEL_NAMES)}


# ── CORD label → our label mapping ────────────────────────────────────────────
def cord_label_to_ours(cord_label: str) -> str:
    """
    Map a CORD BIO label string to our simplified label.
    CORD labels look like 'B-TOTAL.TOTAL_PRICE' or 'B-MENU.NM'.
    """
    if cord_label == "O":
        return "O"

    prefix = cord_label[:2]  # 'B-' or 'I-'
    body   = cord_label[2:]  # everything after B-/I-

    if body.startswith("TOTAL"):
        return prefix + "TOTAL"
    if body.startswith("MENU"):
        return prefix + "MENU"
    if body.startswith("SUB_TOTAL"):
        return prefix + "TOTAL"   # treat subtotal as TOTAL entity

    # CORD v2 does not have DATE/VENDOR at the word level in its BIO tags;
    # those are only in the ground_truth JSON. We label them O here and
    # rely on regex for those fields at inference time.
    return "O"


def convert_split(hf_split, output_path: Path, max_samples: int = 300):
    """
    Convert one split (train/validation) of the CORD HuggingFace dataset
    into our JSON format and write it to output_path.
    """
    samples = []
    label_names = hf_split.features["ner_tags"].feature.names

    for idx, item in enumerate(hf_split):
        if idx >= max_samples:
            break

        words_data = item["words"]          # list of {'text': ..., 'box': [...]}
        ner_tags   = item["ner_tags"]       # list of integer label ids

        words  = [w["text"] for w in words_data]
        # boxes are already normalised to 0-1000 in CORD v2
        boxes  = [list(w["box"]) for w in words_data]
        labels = [
            cord_label_to_ours(label_names[tag_id])
            for tag_id in ner_tags
        ]

        # Skip empty samples
        if not words:
            continue

        samples.append({
            "words":  words,
            "boxes":  boxes,
            "labels": labels,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    logger.info("Saved %d samples to %s", len(samples), output_path)


def main():
    logger.info("Downloading CORD v2 dataset from Hugging Face …")
    logger.info("(This may take a few minutes on first run.)")

    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("Install Hugging Face datasets: pip install datasets")
        return

    # Download CORD v2 — the standard receipt NER benchmark
    dataset = load_dataset("naver-clova-ix/cord-v2")

    train_split = dataset["train"]
    val_split   = dataset["validation"]

    logger.info("Train samples: %d  |  Validation samples: %d",
                len(train_split), len(val_split))

    out_dir = Path(__file__).parent / "cord_data"

    # Use 300 train + 50 val (efficient for fine-tuning on CPU/free Colab)
    convert_split(train_split, out_dir / "train.json", max_samples=300)
    convert_split(val_split,   out_dir / "val.json",   max_samples=50)

    logger.info("")
    logger.info("✅ Done! Dataset saved to training/cord_data/")
    logger.info("   Next step: python training/finetune.py")


if __name__ == "__main__":
    main()
