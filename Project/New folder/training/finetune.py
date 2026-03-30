# training/finetune.py
# ─────────────────────────────────────────────
# Step 2 of training: Fine-tune LayoutLMv1 on the CORD receipt dataset.
#
# Model: microsoft/layoutlm-base-uncased
# Task:  Token classification (NER) — label each word as
#        TOTAL, DATE, VENDOR, MENU_ITEM, or OTHER
#
# Why LayoutLM?
#   LayoutLM extends BERT with 2D positional embeddings, so the model
#   understands WHERE each word appears on the page — crucial for
#   receipts where layout carries as much meaning as the text.
#
# Why parameter-efficient?
#   We fine-tune only the classification head + top 2 transformer layers.
#   This reduces training time from hours to minutes on a free Colab GPU.
#
# Prerequisites:
#   1. python training/prepare_cord.py   (creates training/cord_data/)
#   2. This script                       (saves model to models/layoutlm-finetuned/)
#
# Recommended: Run in Google Colab with a free T4 GPU.
#   Runtime → Change runtime type → T4 GPU
# ─────────────────────────────────────────────

import os
import json
import logging
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    LayoutLMTokenizerFast,
    LayoutLMForTokenClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────────
BASE_MODEL   = "microsoft/layoutlm-base-uncased"   # pre-trained checkpoint
DATA_DIR     = Path(__file__).parent / "cord_data"
OUTPUT_DIR   = Path(__file__).parent.parent / "models" / "layoutlm-finetuned"
MAX_LEN      = 512      # max tokens per sample
BATCH_SIZE   = 4        # 4 fits comfortably in Colab T4 memory
EPOCHS       = 5        # enough for good convergence on 300 samples
LR           = 5e-5     # standard fine-tuning learning rate

LABEL_NAMES = [
    "O",
    "B-TOTAL", "I-TOTAL",
    "B-DATE",  "I-DATE",
    "B-VENDOR","I-VENDOR",
    "B-MENU",  "I-MENU",
]
ID2LABEL = {i: l for i, l in enumerate(LABEL_NAMES)}
LABEL2ID = {l: i for i, l in enumerate(LABEL_NAMES)}
NUM_LABELS = len(LABEL_NAMES)
IGNORE_INDEX = -100   # PyTorch convention: tokens with this label are ignored in loss


# ── Dataset ────────────────────────────────────────────────────────────────────

class CORDDataset(Dataset):
    """
    Loads our pre-processed JSON files and tokenises them for LayoutLM.
    Each sample contains:
        input_ids, attention_mask, token_type_ids, bbox, labels
    """

    def __init__(self, json_path: Path, tokenizer: LayoutLMTokenizerFast):
        with open(json_path, encoding="utf-8") as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item   = self.data[idx]
        words  = item["words"]
        boxes  = item["boxes"]
        labels = [LABEL2ID.get(l, 0) for l in item["labels"]]

        encoding = self.tokenizer(
            words,
            boxes=boxes,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
            is_split_into_words=True,
        )

        # Align labels to sub-word tokens:
        # First sub-word of a word → keep its label
        # Subsequent sub-words of the same word → IGNORE_INDEX
        # Special tokens ([CLS], [SEP], padding) → IGNORE_INDEX
        word_ids    = encoding.word_ids(batch_index=0)
        token_labels = []
        seen_word_ids = set()

        for word_id in word_ids:
            if word_id is None:
                token_labels.append(IGNORE_INDEX)
            elif word_id in seen_word_ids:
                token_labels.append(IGNORE_INDEX)   # continuation sub-word
            else:
                seen_word_ids.add(word_id)
                if word_id < len(labels):
                    token_labels.append(labels[word_id])
                else:
                    token_labels.append(0)           # 'O' label

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "bbox":           encoding["bbox"].squeeze(0),
            "labels":         torch.tensor(token_labels, dtype=torch.long),
        }


# ── Training loop ──────────────────────────────────────────────────────────────

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Load tokenizer
    logger.info("Loading tokenizer …")
    tokenizer = LayoutLMTokenizerFast.from_pretrained(BASE_MODEL)

    # Load datasets
    train_dataset = CORDDataset(DATA_DIR / "train.json", tokenizer)
    val_dataset   = CORDDataset(DATA_DIR / "val.json",   tokenizer)
    logger.info("Train samples: %d  |  Val samples: %d",
                len(train_dataset), len(val_dataset))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

    # Load model
    logger.info("Loading base model: %s …", BASE_MODEL)
    model = LayoutLMForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # ── Parameter-efficient fine-tuning ────────────────────────────────────
    # Freeze all layers except the classification head and the last 2 encoder layers.
    # This speeds up training and reduces overfitting on small data.
    for name, param in model.named_parameters():
        param.requires_grad = False   # freeze everything first

    # Unfreeze classifier head
    for name, param in model.classifier.named_parameters():
        param.requires_grad = True

    # Unfreeze last 2 transformer blocks
    for name, param in model.layoutlm.encoder.layer[-2:].named_parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    logger.info("Trainable params: %d / %d (%.1f%%)",
                trainable, total, 100 * trainable / total)

    model.to(device)

    # Optimiser + schedule
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
    )
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    # ── Training ────────────────────────────────────────────────────────────
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()

            if step % 10 == 0:
                logger.info(
                    "Epoch %d/%d  step %d/%d  loss=%.4f",
                    epoch, EPOCHS, step, len(train_loader), loss.item()
                )

        avg_train = train_loss / len(train_loader)

        # Validate
        model.eval()
        val_loss = 0.0
        correct = total_tokens = 0

        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                val_loss += outputs.loss.item()

                preds   = torch.argmax(outputs.logits, dim=2)
                labels  = batch["labels"]
                mask    = labels != IGNORE_INDEX

                correct       += (preds[mask] == labels[mask]).sum().item()
                total_tokens  += mask.sum().item()

        avg_val = val_loss / len(val_loader)
        accuracy = 100 * correct / max(total_tokens, 1)

        logger.info(
            "── Epoch %d/%d  train_loss=%.4f  val_loss=%.4f  val_acc=%.1f%%",
            epoch, EPOCHS, avg_train, avg_val, accuracy
        )

        # Save best model
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(OUTPUT_DIR))
            tokenizer.save_pretrained(str(OUTPUT_DIR))
            logger.info("   ✅ Best model saved to %s", OUTPUT_DIR)

    logger.info("")
    logger.info("Training complete!")
    logger.info("Model saved to: %s", OUTPUT_DIR)
    logger.info("To use it, make sure MODEL_PATH in backend/config.py points to:")
    logger.info("  %s", OUTPUT_DIR)


if __name__ == "__main__":
    # Check that dataset exists
    if not (DATA_DIR / "train.json").exists():
        logger.error(
            "Dataset not found at %s\n"
            "Please run: python training/prepare_cord.py", DATA_DIR
        )
    else:
        train()
