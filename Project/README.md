# Receipt Intelligence — Document Information Extraction & QA System

A complete end-to-end system that:
- **Extracts** key fields (total amount, date, vendor, receipt ID, items) from receipt images
- **Stores** results in a local SQLite database
- **Answers** natural-language questions about extracted receipts via a chatbot
- **Serves** everything through a clean REST API + professional web UI

---

## Project Structure

```
receipt_extractor/
│
├── run.py                        ← START THE SERVER (run this)
├── requirements.txt
│
├── backend/
│   ├── main.py                   ← FastAPI app + model loading
│   ├── config.py                 ← All settings in one place
│   ├── database.py               ← SQLite setup (SQLAlchemy)
│   └── routers/
│       ├── extract.py            ← POST /extract, GET /receipts
│       └── query.py              ← POST /query
│
├── services/
│   ├── extractor.py              ← OCR + LayoutLM / regex extraction
│   └── qa_service.py             ← Question-answering logic
│
├── training/
│   ├── prepare_cord.py           ← Download & convert CORD dataset
│   ├── finetune.py               ← Fine-tune LayoutLM (run in Colab)
│   └── train_colab.ipynb         ← Colab notebook (easier for GPU)
│
├── frontend/
│   └── index.html                ← Full single-page UI
│
├── models/
│   └── layoutlm-finetuned/       ← Fine-tuned model goes here (after training)
│       ├── config.json
│       ├── pytorch_model.bin
│       └── tokenizer files...
│
├── uploads/                      ← Uploaded receipt images (auto-created)
└── data/
    └── receipts.db               ← SQLite database (auto-created)
```

---

## Quick Start (Local Machine)

### 1. Prerequisites

Install **Python 3.9+**:

**Windows:**



**macOS:**
```bash
# No extra system packages needed — PaddleOCR is pure Python
```

**Ubuntu/Debian:**
```bash
# No extra system packages needed — PaddleOCR is pure Python
```

---

### 2. Install Python dependencies

```bash
# Create a virtual environment (recommended)
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

---

### 3. Run the server

```bash
python run.py
```

Open your browser at **http://localhost:8000**

That's it! The system works immediately using **regex-based extraction** (no training required).

---

## Fine-tuning the Model (Optional but Recommended)

Fine-tuning improves extraction accuracy, especially for total amounts and menu items.

### Option A — Google Colab (Recommended, Free GPU)

1. Open `training/train_colab.ipynb` in Google Colab
2. Set runtime to **T4 GPU** (Runtime → Change runtime type → T4 GPU)
3. Run all cells — takes about **15–25 minutes**
4. Download `layoutlm-finetuned.zip` when prompted
5. Unzip it and place the folder at `models/layoutlm-finetuned/`
6. Restart your server — it will automatically use the fine-tuned model

### Option B — Local Machine

```bash
# Step 1: Download and prepare the CORD dataset
python training/prepare_cord.py

# Step 2: Fine-tune LayoutLM (slow on CPU, use Colab for GPU)
python training/finetune.py
```

The trained model is saved to `models/layoutlm-finetuned/` automatically.

---

## REST API Reference

### `POST /extract`
Upload a receipt image and extract structured data.

**Request:** `multipart/form-data` with field `file` (image)

**Response:**
```json
{
  "success": true,
  "receipt_id": 1,
  "filename": "receipt.jpg",
  "extracted_data": {
    "total_amount": "45.50",
    "date": "2024-03-15",
    "vendor_name": "WALMART SUPERCENTER",
    "receipt_id": "TXN-20240315",
    "menu_items": ["Milk", "Bread", "Eggs"],
    "extraction_method": "layoutlm+regex"
  },
  "created_at": "2024-03-15T10:30:00"
}
```

---

### `POST /query`
Ask a natural-language question about a receipt.

**Request body:**
```json
{
  "receipt_id": 1,
  "question": "What is the total amount?"
}
```

**Response:**
```json
{
  "success": true,
  "receipt_id": 1,
  "question": "What is the total amount?",
  "answer": "The total amount on this receipt is **45.50**."
}
```

---

### `GET /receipts`
List all previously extracted receipts (newest first, max 50).

### `GET /receipts/{id}`
Get a single receipt by its database ID.

### `GET /health`
Check server status and whether the fine-tuned model is loaded.

---

## System Architecture

```
User Browser
     │
     ▼
┌─────────────────────────────────────────┐
│           FastAPI Server                │
│  ┌─────────────┐   ┌─────────────────┐  │
│  │  /extract   │   │    /query        │  │
│  └──────┬──────┘   └────────┬────────┘  │
│         │                   │           │
│  ┌──────▼──────────────────▼────────┐  │
│  │         ReceiptExtractor          │  │
│  │  PaddleOCR → LayoutLM/Regex  │  │
│  └──────────────────────────────────┘  │
│  ┌──────────────────────────────────┐  │
│  │           QAService               │  │
│  │    Intent detection → Lookup      │  │
│  └──────────────────────────────────┘  │
│  ┌──────────────────────────────────┐  │
│  │      SQLite (receipts.db)         │  │
│  └──────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

---

## Model & Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Extraction model | LayoutLMv1 | Understands 2D layout (text position on page) — ideal for receipts. Runs on CPU. |
| Fine-tuning strategy | Freeze base, train top 2 layers + head | Parameter-efficient: fast training, less overfitting on small data |
| Dataset | CORD v2 (300 train / 50 val samples) | Standard receipt NER benchmark, free on Hugging Face |
| Fallback | Regex patterns | Works with zero training, ensures system always produces output |
| Database | SQLite | Zero configuration, single file, sufficient for this scale |
| API | FastAPI | Fast, auto-generates docs at /docs, modern Python |
| QA approach | Grounded retrieval | Answers always come from extracted data — no hallucination |

---

## Limitations & Future Improvements

**Current Limitations:**
- PaddleOCR handles skewed and low-res receipt text well and clarity
- Regex fallback may miss fields on complex receipt layouts
- LayoutLM v1 does not use visual (image pixel) features — LayoutLMv2/v3 would be better but requires more compute

**Possible Improvements:**
- Use LayoutLMv3 for better accuracy (uses image + text + layout together)
- Add LLM-based QA (e.g., GPT-4o, Gemini) for more natural conversations
- Support multi-page receipts / PDFs
- Add evaluation metrics (precision/recall/F1) for extraction accuracy
- Improve vendor detection with a business name database

---

## Troubleshooting

**"PaddleOCR is not installed" error:**
Run: pip install paddleocr paddlepaddle

```

**Server starts but UI is blank:**
Make sure you are visiting `http://localhost:8000` (not a different port).

**Model not loading:**
Ensure the fine-tuned model folder is at `models/layoutlm-finetuned/` and contains `config.json`.

---

## API Documentation

When the server is running, visit:
- **Interactive docs:** http://localhost:8000/docs
- **Alternative docs:** http://localhost:8000/redoc
