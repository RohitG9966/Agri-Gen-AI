"""Application configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


class Config:
    """Base configuration for the AgriGen AI Flask backend."""

    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-in-production")
    HOST = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT = int(os.getenv("FLASK_PORT", "5000"))
    DEBUG = os.getenv("FLASK_DEBUG", "True").lower() in ("1", "true", "yes")

    IS_VERCEL = os.getenv("VERCEL", "").strip().lower() in ("1", "true", "yes")

    _raw_origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    CORS_ORIGINS = [
        origin.strip() for origin in _raw_origins.split(",") if origin.strip()
    ]
    _vercel_url = os.getenv("VERCEL_URL", "").strip()
    if _vercel_url and f"https://{_vercel_url}" not in CORS_ORIGINS:
        CORS_ORIGINS.append(f"https://{_vercel_url}")

    # Google Gemini API configuration
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL = (
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        or "gemini-3.5-flash-lite"
    )
    _raw_fallbacks = os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.5-flash,gemini-3.1-flash-lite",
    )
    GEMINI_FALLBACK_MODELS = [
        m.strip() for m in _raw_fallbacks.split(",") if m.strip()
    ]
    GEMINI_EMBEDDING_MODEL = (
        os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
        or "gemini-embedding-001"
    )
    try:
        GEMINI_TIMEOUT_SECONDS = max(
            5.0, float(os.getenv("GEMINI_TIMEOUT_SECONDS", "45"))
        )
    except ValueError:
        GEMINI_TIMEOUT_SECONDS = 45.0
    try:
        GEMINI_PER_ATTEMPT_TIMEOUT_SECONDS = max(
            5.0,
            min(
                GEMINI_TIMEOUT_SECONDS,
                float(os.getenv("GEMINI_PER_ATTEMPT_TIMEOUT_SECONDS", "15")),
            ),
        )
    except ValueError:
        GEMINI_PER_ATTEMPT_TIMEOUT_SECONDS = min(15.0, GEMINI_TIMEOUT_SECONDS)
    try:
        GEMINI_RETRY_ATTEMPTS = max(
            1, min(3, int(os.getenv("GEMINI_RETRY_ATTEMPTS", "2")))
        )
    except ValueError:
        GEMINI_RETRY_ATTEMPTS = 2

    # Knowledge Base & FAISS RAG configuration
    _kb_dir = os.getenv("KNOWLEDGE_BASE_DIR", "knowledge_base/documents").strip()
    KNOWLEDGE_BASE_DIR = str(
        Path(_kb_dir) if Path(_kb_dir).is_absolute() else (BASE_DIR / _kb_dir)
    )
    _default_faiss_dir = "/tmp/faiss_index" if IS_VERCEL else "data/faiss_index"
    _faiss_dir = os.getenv("FAISS_INDEX_PATH", _default_faiss_dir).strip() or _default_faiss_dir
    FAISS_INDEX_PATH = str(
        Path(_faiss_dir) if Path(_faiss_dir).is_absolute() else (BASE_DIR / _faiss_dir)
    )
    try:
        RAG_CHUNK_SIZE = max(200, int(os.getenv("RAG_CHUNK_SIZE", "800")))
    except ValueError:
        RAG_CHUNK_SIZE = 800
    try:
        RAG_CHUNK_OVERLAP = max(0, int(os.getenv("RAG_CHUNK_OVERLAP", "150")))
    except ValueError:
        RAG_CHUNK_OVERLAP = 150
    try:
        RAG_TOP_K = max(1, min(20, int(os.getenv("RAG_TOP_K", "4"))))
    except ValueError:
        RAG_TOP_K = 4
    try:
        RAG_SIMILARITY_THRESHOLD = max(
            0.0, min(1.0, float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.55")))
        )
    except ValueError:
        RAG_SIMILARITY_THRESHOLD = 0.55

    # ML / PlantVillage MobileNetV2 configuration (Stage 4)
    _pv_dir = os.getenv("PLANTVILLAGE_DATASET_DIR", "data/plantvillage").strip()
    PLANTVILLAGE_DATASET_DIR = str(
        Path(_pv_dir) if Path(_pv_dir).is_absolute() else (BASE_DIR / _pv_dir)
    )
    _ml_model = os.getenv(
        "ML_MODEL_PATH", "ml/models/crop_disease_mobilenetv2.keras"
    ).strip()
    ML_MODEL_PATH = str(
        Path(_ml_model) if Path(_ml_model).is_absolute() else (BASE_DIR / _ml_model)
    )
    _ml_classes = os.getenv(
        "ML_CLASS_INDICES_PATH", "ml/models/class_indices.json"
    ).strip()
    ML_CLASS_INDICES_PATH = str(
        Path(_ml_classes)
        if Path(_ml_classes).is_absolute()
        else (BASE_DIR / _ml_classes)
    )
    _ml_eval = os.getenv(
        "ML_EVALUATION_REPORT_PATH", "ml/models/evaluation_report.json"
    ).strip()
    ML_EVALUATION_REPORT_PATH = str(
        Path(_ml_eval) if Path(_ml_eval).is_absolute() else (BASE_DIR / _ml_eval)
    )
    try:
        ML_IMAGE_SIZE = max(96, int(os.getenv("ML_IMAGE_SIZE", "224")))
    except ValueError:
        ML_IMAGE_SIZE = 224
    try:
        ML_BATCH_SIZE = max(1, int(os.getenv("ML_BATCH_SIZE", "32")))
    except ValueError:
        ML_BATCH_SIZE = 32
    try:
        MAX_CONTENT_LENGTH_MB = max(1, int(os.getenv("MAX_CONTENT_LENGTH_MB", "10")))
    except ValueError:
        MAX_CONTENT_LENGTH_MB = 10
    MAX_CONTENT_LENGTH = MAX_CONTENT_LENGTH_MB * 1024 * 1024

    # MongoDB configuration (Stage 6)
    MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
    MONGODB_DATABASE = (
        os.getenv("MONGODB_DATABASE", "").strip()
        or os.getenv("MONGODB_DB_NAME", "").strip()
        or "agrigen_ai"
    )
    try:
        MONGODB_SERVER_SELECTION_TIMEOUT_MS = max(
            250, int(os.getenv("MONGODB_SERVER_SELECTION_TIMEOUT_MS", "2000"))
        )
    except ValueError:
        MONGODB_SERVER_SELECTION_TIMEOUT_MS = 2000
    try:
        MONGODB_MAX_POOL_SIZE = max(
            1, int(os.getenv("MONGODB_MAX_POOL_SIZE", "20"))
        )
    except ValueError:
        MONGODB_MAX_POOL_SIZE = 20
    try:
        MONGODB_MIN_POOL_SIZE = max(
            0,
            min(
                MONGODB_MAX_POOL_SIZE,
                int(os.getenv("MONGODB_MIN_POOL_SIZE", "1")),
            ),
        )
    except ValueError:
        MONGODB_MIN_POOL_SIZE = 1
