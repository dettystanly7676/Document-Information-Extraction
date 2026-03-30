# backend/database.py
# ─────────────────────────────────────────────
# SQLite database setup using SQLAlchemy.
# Stores every receipt extraction in a simple table.
# ─────────────────────────────────────────────

import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from backend.config import DATABASE_URL

# Create engine (SQLite file)
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}  # needed for SQLite + FastAPI
)

# Session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for all models
Base = declarative_base()


# ── Database Model ────────────────────────────────────────────────────────────

class ReceiptRecord(Base):
    """
    One row per uploaded receipt.
    extracted_data is stored as a JSON string so we can store
    any structure without changing the schema.
    """
    __tablename__ = "receipts"

    id               = Column(Integer, primary_key=True, index=True)
    filename         = Column(String(255), nullable=False)       # original filename
    image_path       = Column(String(512), nullable=False)       # path on disk
    extracted_data   = Column(Text, nullable=False, default="{}")  # JSON string
    raw_ocr_text     = Column(Text, nullable=True)               # raw OCR output
    extraction_method = Column(String(64), nullable=True)        # 'layoutlm' or 'regex'
    created_at       = Column(DateTime, default=datetime.utcnow)

    def get_extracted_data(self) -> dict:
        """Parse the JSON string back to a Python dict."""
        return json.loads(self.extracted_data)

    def set_extracted_data(self, data: dict):
        """Store a dict as JSON string."""
        self.extracted_data = json.dumps(data)


# ── Helpers ───────────────────────────────────────────────────────────────────

def create_tables():
    """Create all tables if they don't exist yet. Call once at startup."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """
    FastAPI dependency that provides a database session.
    Use it in route functions like:
        db: Session = Depends(get_db)
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
