"""MongoDB repositories and document schemas for AgriGen AI history persistence."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

CLIENT_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")
SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def validate_client_id(raw_id: Any) -> str:
    """Validate an opaque client workspace identifier (not user authentication)."""
    if not isinstance(raw_id, str):
        raise ValueError("A valid X-Client-ID header is required.")
    cleaned = raw_id.strip()
    if not CLIENT_ID_PATTERN.match(cleaned):
        raise ValueError(
            "X-Client-ID must be 8-64 characters of letters, digits, '-' or '_'."
        )
    return cleaned


def validate_session_id(raw_id: Any) -> str:
    """Validate a conversation session identifier."""
    if not isinstance(raw_id, str):
        raise ValueError("Session ID must be a string.")
    cleaned = raw_id.strip()
    if not SESSION_ID_PATTERN.match(cleaned):
        raise ValueError(
            "Session ID must be 8-64 characters of letters, digits, '-' or '_'."
        )
    return cleaned


def _serialize_value(val: Any) -> Any:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            val = val.replace(tzinfo=timezone.utc)
        return val.isoformat()
    if isinstance(val, list):
        return [_serialize_value(item) for item in val]
    if isinstance(val, dict):
        return {k: _serialize_value(v) for k, v in val.items() if k != "_id"}
    return val


def _serialize_doc(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if doc is None:
        return None
    return _serialize_value(doc)


def save_advisory_turn(
    db: Database,
    *,
    client_id: str,
    session_id: str | None,
    payload: dict[str, str],
    advice: str,
    model_name: str,
    rag: dict[str, Any],
) -> dict[str, Any]:
    """Persist an advisory session and user+assistant message pair in MongoDB."""
    now = datetime.now(timezone.utc)
    assistant_time = now + timedelta(milliseconds=1)

    target_session_id = session_id or str(uuid.uuid4())
    title_query = payload["user_query"][:80].strip()
    session_title = f"{payload['crop_name']} — {title_query}"

    sessions_col = db["advisory_sessions"]
    messages_col = db["advisory_messages"]

    existing = sessions_col.find_one(
        {"session_id": target_session_id},
        {"_id": 0, "client_id": 1, "message_count": 1},
    )
    if existing is not None and existing.get("client_id") != client_id:
        # Prevent modifying or appending to another client's session_id
        target_session_id = str(uuid.uuid4())
        base_seq = 0
    elif existing is not None:
        base_seq = int(existing.get("message_count", 0))
    else:
        base_seq = 0

    try:
        sessions_col.update_one(
            {"session_id": target_session_id, "client_id": client_id},
            {
                "$set": {
                    "crop_name": payload["crop_name"],
                    "soil_type": payload["soil_type"],
                    "location": payload["location"],
                    "season": payload["season"],
                    "fertilizer_type": payload["fertilizer_type"],
                    "irrigation_method": payload["irrigation_method"],
                    "language": payload["language"],
                    "updated_at": assistant_time,
                },
                "$setOnInsert": {
                    "session_id": target_session_id,
                    "client_id": client_id,
                    "title": session_title,
                    "created_at": now,
                },
                "$inc": {"message_count": 2},
            },
            upsert=True,
        )
    except DuplicateKeyError:
        target_session_id = str(uuid.uuid4())
        sessions_col.insert_one(
            {
                "session_id": target_session_id,
                "client_id": client_id,
                "crop_name": payload["crop_name"],
                "soil_type": payload["soil_type"],
                "location": payload["location"],
                "season": payload["season"],
                "fertilizer_type": payload["fertilizer_type"],
                "irrigation_method": payload["irrigation_method"],
                "language": payload["language"],
                "title": session_title,
                "message_count": 2,
                "created_at": now,
                "updated_at": assistant_time,
            }
        )

    context_snapshot = {
        "crop_name": payload["crop_name"],
        "soil_type": payload["soil_type"],
        "location": payload["location"],
        "season": payload["season"],
        "fertilizer_type": payload["fertilizer_type"],
        "irrigation_method": payload["irrigation_method"],
        "language": payload["language"],
    }

    user_doc = {
        "message_id": str(uuid.uuid4()),
        "session_id": target_session_id,
        "client_id": client_id,
        "sequence": base_seq + 1,
        "role": "user",
        "content": payload["user_query"],
        "language": payload["language"],
        "context": context_snapshot,
        "created_at": now,
    }
    assistant_doc = {
        "message_id": str(uuid.uuid4()),
        "session_id": target_session_id,
        "client_id": client_id,
        "sequence": base_seq + 2,
        "role": "assistant",
        "content": advice,
        "language": payload["language"],
        "model": model_name,
        "rag": {
            "retrieval_status": rag.get("retrieval_status"),
            "threshold": rag.get("threshold"),
            "retrieved_count": rag.get("retrieved_count", 0),
            "sources": rag.get("sources", []),
        },
        "created_at": assistant_time,
    }
    messages_col.insert_many([user_doc, assistant_doc])

    return {
        "session_id": target_session_id,
        "user_message_id": user_doc["message_id"],
        "assistant_message_id": assistant_doc["message_id"],
    }


def save_disease_prediction_record(
    db: Database,
    *,
    client_id: str,
    image_filename: str | None,
    image_info: dict[str, Any],
    prediction: dict[str, Any],
    top_predictions: list[dict[str, Any]],
    language: str,
    guidance_status: str,
    guidance: str | None,
    guidance_error: str | None,
) -> str:
    """Persist crop disease prediction metadata (without raw image binaries)."""
    prediction_id = str(uuid.uuid4())
    safe_name = Path(image_filename or "leaf_image").name[:160]
    now = datetime.now(timezone.utc)

    record = {
        "prediction_id": prediction_id,
        "client_id": client_id,
        "image_filename": safe_name,
        "image_info": dict(image_info or {}),
        "crop": prediction.get("crop"),
        "disease": prediction.get("disease"),
        "raw_label": prediction.get("raw_label"),
        "is_healthy": bool(prediction.get("is_healthy", False)),
        "confidence": float(prediction.get("confidence", 0.0)),
        "top_predictions": list(top_predictions or []),
        "language": language,
        "guidance_status": guidance_status,
        "guidance": guidance,
        "guidance_error": guidance_error,
        "created_at": now,
    }
    db["disease_predictions"].insert_one(record)
    return prediction_id


def list_advisory_sessions(
    db: Database,
    *,
    client_id: str,
    limit: int = 20,
    skip: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """List advisory sessions belonging strictly to client_id."""
    query = {"client_id": client_id}
    col = db["advisory_sessions"]
    total = col.count_documents(query)
    cursor = (
        col.find(query, {"_id": 0})
        .sort("updated_at", DESCENDING)
        .skip(max(0, skip))
        .limit(max(1, min(limit, 50)))
    )
    return [_serialize_doc(doc) for doc in cursor if doc is not None], int(total)


def get_advisory_session_with_messages(
    db: Database,
    *,
    session_id: str,
    client_id: str,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Retrieve one advisory session and its ordered messages for client_id."""
    session_doc = db["advisory_sessions"].find_one(
        {"session_id": session_id, "client_id": client_id},
        {"_id": 0},
    )
    if session_doc is None:
        return None, []

    cursor = db["advisory_messages"].find(
        {"session_id": session_id, "client_id": client_id},
        {"_id": 0},
    ).sort([("sequence", ASCENDING), ("created_at", ASCENDING)])
    messages = [_serialize_doc(doc) for doc in cursor if doc is not None]
    return _serialize_doc(session_doc), messages


def list_disease_predictions(
    db: Database,
    *,
    client_id: str,
    limit: int = 20,
    skip: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """List crop disease prediction metadata belonging strictly to client_id."""
    query = {"client_id": client_id}
    col = db["disease_predictions"]
    total = col.count_documents(query)
    cursor = (
        col.find(query, {"_id": 0})
        .sort("created_at", DESCENDING)
        .skip(max(0, skip))
        .limit(max(1, min(limit, 50)))
    )
    return [_serialize_doc(doc) for doc in cursor if doc is not None], int(total)
