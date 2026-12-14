"""Central configuration, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# minimal .env loader (no extra dependency); real environment variables take precedence
_env = BASE_DIR / ".env"
if _env.exists():
    for _line in _env.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.split(" #")[0].strip())
MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
RECORDS_DIR = Path(os.getenv("RECORDS_DIR", BASE_DIR / "records_store"))

# Computer vision
VEHICLE_MODEL_PATH = Path(os.getenv("VEHICLE_MODEL_PATH", MODELS_DIR / "yolov8n.onnx"))
DAMAGE_MODEL_PATH = Path(os.getenv("DAMAGE_MODEL_PATH", MODELS_DIR / "damage_yolov8.onnx"))
# Comma separated class names for the trained damage model (CarDD order by default)
DAMAGE_CLASSES = [c.strip() for c in os.getenv(
    "DAMAGE_CLASSES", "dent,scratch,crack,glass_shatter,lamp_broken,tire_flat"
).split(",")]
VEHICLE_CONF = float(os.getenv("VEHICLE_CONF", "0.35"))
DAMAGE_CONF = float(os.getenv("DAMAGE_CONF", "0.30"))

# LLM (any OpenAI-compatible endpoint: Groq, OpenAI, OpenRouter, Together, Ollama ...)
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))

# Vehicle metadata
ENABLE_NHTSA_LOOKUP = os.getenv("ENABLE_NHTSA_LOOKUP", "true").lower() == "true"
METADATA_CSV = Path(os.getenv("METADATA_CSV", DATA_DIR / "vehicle_metadata.csv"))

API_KEY = os.getenv("API_KEY", "")  # optional: if set, required as X-API-Key header
MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "10"))
