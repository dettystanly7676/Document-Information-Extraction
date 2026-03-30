# run.py
# ─────────────────────────────────────────────
# Start the Receipt Extractor server.
# Run this from the project root:
#   python run.py
# ─────────────────────────────────────────────

import os
import sys

# ── Disable PaddlePaddle oneDNN (MKL-DNN) BEFORE anything else loads ─────────
# On Windows, PaddlePaddle's oneDNN backend raises:
#   NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support
#       [pir::ArrayAttribute<pir::DoubleAttribute>]
# Setting these env-vars before the paddle C++ runtime initialises
# routes inference through the plain CPU path instead.
os.environ["FLAGS_use_mkldnn"]           = "0"
os.environ["FLAGS_mkldnn_cache_capacity"] = "0"
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

# For PaddleOCR 3.x / PaddlePaddle 3.x on Windows: env vars alone do not
# stop the PIR executor from using oneDNN. paddle.set_flags() pushes the
# flag into the C++ runtime before any model is loaded.
try:
    import paddle
    paddle.set_flags({"FLAGS_use_mkldnn": False})
except Exception:
    pass  # paddle not installed yet, or flag name changed — env var is the fallback

# Make sure Python can find the project packages
sys.path.insert(0, os.path.dirname(__file__))

import uvicorn

if __name__ == "__main__":
    print()
    print("=" * 55)
    print("  Receipt Information Extraction System")
    print("  Server starting at  http://localhost:8000")
    print("  API docs at         http://localhost:8000/docs")
    print("=" * 55)
    print()

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,          # auto-restart on code changes (dev mode)
        log_level="info",
    )