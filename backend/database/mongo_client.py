"""MongoDB connection pooling, index setup, and health verification."""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

_PLACEHOLDER_URIS = {
    "",
    "your-mongodb-uri",
    "replace-with-mongodb-uri",
}

_CLIENT_LOCK = threading.Lock()
_CLIENT_CACHE: dict[tuple[str, int, int, int, int], MongoClient] = {}
_INDEXED_DBS: set[tuple[str, str, int]] = set()


def is_mongo_uri_configured(uri: str | None) -> bool:
    """Return True when a non-empty, non-placeholder MongoDB URI is provided."""
    if not uri:
        return False
    normalized = uri.strip()
    return bool(normalized) and normalized.lower() not in _PLACEHOLDER_URIS


def clear_mongo_cache() -> None:
    """Reset cached MongoDB clients and index tracking (primarily for tests)."""
    with _CLIENT_LOCK:
        for client in _CLIENT_CACHE.values():
            try:
                client.close()
            except Exception:
                pass
        _CLIENT_CACHE.clear()
        _INDEXED_DBS.clear()


def get_mongo_client(
    *,
    uri: str | None,
    server_selection_timeout_ms: int = 2000,
    max_pool_size: int = 20,
    min_pool_size: int = 1,
) -> MongoClient | None:
    """Return a pooled MongoClient instance, or None if URI is not configured."""
    if not is_mongo_uri_configured(uri):
        return None

    normalized = uri.strip()  # type: ignore[union-attr]
    uri_digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    timeout_ms = max(250, int(server_selection_timeout_ms))
    max_pool = max(1, int(max_pool_size))
    min_pool = max(0, min(max_pool, int(min_pool_size)))
    cache_key = (uri_digest, timeout_ms, max_pool, min_pool, id(MongoClient))

    with _CLIENT_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    client = MongoClient(
        normalized,
        maxPoolSize=max_pool,
        minPoolSize=min_pool,
        serverSelectionTimeoutMS=timeout_ms,
        connectTimeoutMS=timeout_ms,
        socketTimeoutMS=max(5000, timeout_ms * 2),
    )
    with _CLIENT_LOCK:
        _CLIENT_CACHE[cache_key] = client
    return client


def ensure_indexes(db: Database, *, cache_tag: tuple[str, str, int] | None = None) -> None:
    """Create collections/indexes idempotently for AgriGen AI Stage 6 schemas."""
    if cache_tag is not None:
        with _CLIENT_LOCK:
            if cache_tag in _INDEXED_DBS:
                return

    sessions = db["advisory_sessions"]
    sessions.create_index([("session_id", ASCENDING)], unique=True, name="uniq_session_id")
    sessions.create_index(
        [("client_id", ASCENDING), ("updated_at", DESCENDING)],
        name="idx_sessions_client_updated",
    )
    sessions.create_index([("updated_at", DESCENDING)], name="idx_sessions_updated")

    messages = db["advisory_messages"]
    messages.create_index([("message_id", ASCENDING)], unique=True, name="uniq_message_id")
    messages.create_index(
        [("session_id", ASCENDING), ("sequence", ASCENDING), ("created_at", ASCENDING)],
        name="idx_messages_session_seq_created",
    )
    messages.create_index(
        [("client_id", ASCENDING), ("created_at", DESCENDING)],
        name="idx_messages_client_created",
    )

    predictions = db["disease_predictions"]
    predictions.create_index(
        [("prediction_id", ASCENDING)], unique=True, name="uniq_prediction_id"
    )
    predictions.create_index(
        [("client_id", ASCENDING), ("created_at", DESCENDING)],
        name="idx_predictions_client_created",
    )
    predictions.create_index(
        [("crop", ASCENDING), ("disease", ASCENDING)],
        name="idx_predictions_crop_disease",
    )

    if cache_tag is not None:
        with _CLIENT_LOCK:
            _INDEXED_DBS.add(cache_tag)


def get_database(
    *,
    uri: str | None,
    database_name: str = "agrigen_ai",
    server_selection_timeout_ms: int = 2000,
    max_pool_size: int = 20,
    min_pool_size: int = 1,
    initialize_indexes: bool = True,
) -> Database | None:
    """Return a connected MongoDB Database with indexes initialized, or None if unavailable."""
    client = get_mongo_client(
        uri=uri,
        server_selection_timeout_ms=server_selection_timeout_ms,
        max_pool_size=max_pool_size,
        min_pool_size=min_pool_size,
    )
    if client is None:
        return None

    db_name = (database_name or "agrigen_ai").strip() or "agrigen_ai"
    try:
        db = client[db_name]
        if initialize_indexes:
            uri_digest = hashlib.sha256(uri.strip().encode("utf-8")).hexdigest()  # type: ignore[union-attr]
            ensure_indexes(db, cache_tag=(uri_digest, db_name, id(MongoClient)))
        return db
    except PyMongoError:
        return None


def check_database_health(
    *,
    uri: str | None,
    database_name: str = "agrigen_ai",
    server_selection_timeout_ms: int = 2000,
    max_pool_size: int = 20,
    min_pool_size: int = 1,
) -> dict[str, Any]:
    """Ping MongoDB safely without ever exposing connection URI or credentials."""
    db_name = (database_name or "agrigen_ai").strip() or "agrigen_ai"
    if not is_mongo_uri_configured(uri):
        return {
            "configured": False,
            "connected": False,
            "status": "not_configured",
            "database": db_name,
            "latency_ms": None,
            "collections": [],
            "message": "MongoDB URI is not configured. Add MONGODB_URI to backend/.env to enable persistence.",
        }

    client = get_mongo_client(
        uri=uri,
        server_selection_timeout_ms=server_selection_timeout_ms,
        max_pool_size=max_pool_size,
        min_pool_size=min_pool_size,
    )
    if client is None:
        return {
            "configured": False,
            "connected": False,
            "status": "not_configured",
            "database": db_name,
            "latency_ms": None,
            "collections": [],
            "message": "MongoDB URI is not configured.",
        }

    t0 = time.monotonic()
    try:
        client.admin.command("ping")
        db = client[db_name]
        uri_digest = hashlib.sha256(uri.strip().encode("utf-8")).hexdigest()  # type: ignore[union-attr]
        ensure_indexes(db, cache_tag=(uri_digest, db_name, id(MongoClient)))
        collections = sorted(db.list_collection_names())
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "configured": True,
            "connected": True,
            "status": "connected",
            "database": db_name,
            "latency_ms": latency_ms,
            "collections": collections,
            "message": f"Connected to MongoDB database '{db_name}'.",
        }
    except PyMongoError:
        return {
            "configured": True,
            "connected": False,
            "status": "unavailable",
            "database": db_name,
            "latency_ms": None,
            "collections": [],
            "message": (
                "MongoDB is currently unavailable. AI Advisory, RAG, and Disease Detection "
                "continue to work without history persistence."
            ),
        }
    except Exception:
        return {
            "configured": True,
            "connected": False,
            "status": "unavailable",
            "database": db_name,
            "latency_ms": None,
            "collections": [],
            "message": "Unable to reach MongoDB right now.",
        }
