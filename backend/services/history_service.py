"""Non-blocking persistence service for advisory chats and disease predictions."""

from __future__ import annotations

import uuid
from typing import Any

from flask import current_app
from pymongo.errors import PyMongoError

from database.mongo_client import get_database
from database.repositories import (
    save_advisory_turn,
    save_disease_prediction_record,
    validate_client_id,
    validate_session_id,
)


def _get_configured_database():
    return get_database(
        uri=current_app.config.get("MONGODB_URI", ""),
        database_name=current_app.config.get("MONGODB_DATABASE", "agrigen_ai"),
        server_selection_timeout_ms=int(
            current_app.config.get("MONGODB_SERVER_SELECTION_TIMEOUT_MS", 2000)
        ),
        max_pool_size=int(current_app.config.get("MONGODB_MAX_POOL_SIZE", 20)),
        min_pool_size=int(current_app.config.get("MONGODB_MIN_POOL_SIZE", 1)),
    )


def resolve_optional_client_id(raw_client_id: Any) -> str:
    """Return validated client_id if provided, or an anonymous ephemeral ID."""
    if isinstance(raw_client_id, str) and raw_client_id.strip():
        return validate_client_id(raw_client_id)
    return f"anon_{uuid.uuid4().hex[:16]}"


def persist_advisory_interaction(
    *,
    raw_client_id: Any,
    raw_session_id: Any,
    payload: dict[str, str],
    advice: str,
    model_name: str,
    rag: dict[str, Any],
) -> dict[str, Any]:
    """Persist an advisory turn safely; never block or fail AI responses."""
    try:
        client_id = resolve_optional_client_id(raw_client_id)
    except ValueError:
        client_id = f"anon_{uuid.uuid4().hex[:16]}"

    session_id: str | None = None
    if isinstance(raw_session_id, str) and raw_session_id.strip():
        try:
            session_id = validate_session_id(raw_session_id)
        except ValueError:
            session_id = None

    fallback_session = session_id or str(uuid.uuid4())
    db = _get_configured_database()
    if db is None:
        return {
            "persisted": False,
            "session_id": fallback_session,
            "persistence_note": "MongoDB is unavailable; conversation was not saved.",
        }

    try:
        saved = save_advisory_turn(
            db,
            client_id=client_id,
            session_id=session_id,
            payload=payload,
            advice=advice,
            model_name=model_name,
            rag=rag,
        )
        return {
            "persisted": True,
            "session_id": saved["session_id"],
            "persistence_note": None,
        }
    except (PyMongoError, Exception):
        return {
            "persisted": False,
            "session_id": fallback_session,
            "persistence_note": "MongoDB write failed; conversation was not saved.",
        }


def persist_disease_prediction(
    *,
    raw_client_id: Any,
    image_filename: str | None,
    image_info: dict[str, Any],
    prediction: dict[str, Any],
    top_predictions: list[dict[str, Any]],
    language: str,
    guidance_status: str,
    guidance: str | None,
    guidance_error: str | None,
) -> dict[str, Any]:
    """Persist disease prediction metadata safely without raw binary image data."""
    try:
        client_id = resolve_optional_client_id(raw_client_id)
    except ValueError:
        client_id = f"anon_{uuid.uuid4().hex[:16]}"

    db = _get_configured_database()
    if db is None:
        return {
            "persisted": False,
            "prediction_id": None,
            "persistence_note": "MongoDB is unavailable; prediction was not saved.",
        }

    try:
        prediction_id = save_disease_prediction_record(
            db,
            client_id=client_id,
            image_filename=image_filename,
            image_info=image_info,
            prediction=prediction,
            top_predictions=top_predictions,
            language=language,
            guidance_status=guidance_status,
            guidance=guidance,
            guidance_error=guidance_error,
        )
        return {
            "persisted": True,
            "prediction_id": prediction_id,
            "persistence_note": None,
        }
    except (PyMongoError, Exception):
        return {
            "persisted": False,
            "prediction_id": None,
            "persistence_note": "MongoDB write failed; prediction was not saved.",
        }
