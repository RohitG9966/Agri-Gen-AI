"""MongoDB status and user history retrieval routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request
from pymongo.errors import PyMongoError

from database.mongo_client import check_database_health, get_database
from database.repositories import (
    get_advisory_session_with_messages,
    list_advisory_sessions,
    list_disease_predictions,
    validate_client_id,
    validate_session_id,
)

history_bp = Blueprint("history", __name__, url_prefix="/api")


def _parse_pagination() -> tuple[int, int]:
    raw_limit = request.args.get("limit", "20")
    raw_skip = request.args.get("skip", "0")
    try:
        limit = int(raw_limit)
        skip = int(raw_skip)
        if not (1 <= limit <= 50) or skip < 0:
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            "Pagination parameters must satisfy 1 <= limit <= 50 and skip >= 0."
        ) from exc
    return limit, skip


def _require_client_id() -> str:
    raw = request.headers.get("X-Client-ID")
    return validate_client_id(raw)


def _get_db_or_error():
    db = get_database(
        uri=current_app.config.get("MONGODB_URI", ""),
        database_name=current_app.config.get("MONGODB_DATABASE", "agrigen_ai"),
        server_selection_timeout_ms=int(
            current_app.config.get("MONGODB_SERVER_SELECTION_TIMEOUT_MS", 2000)
        ),
        max_pool_size=int(current_app.config.get("MONGODB_MAX_POOL_SIZE", 20)),
        min_pool_size=int(current_app.config.get("MONGODB_MIN_POOL_SIZE", 1)),
    )
    if db is None:
        return None, (
            jsonify(
                {
                    "error": (
                        "MongoDB is unavailable or not configured. History cannot be retrieved right now."
                    ),
                    "code": "DATABASE_UNAVAILABLE",
                }
            ),
            503,
        )
    return db, None


@history_bp.get("/database/status")
def database_status():
    """Return safe MongoDB health and collection status."""
    status = check_database_health(
        uri=current_app.config.get("MONGODB_URI", ""),
        database_name=current_app.config.get("MONGODB_DATABASE", "agrigen_ai"),
        server_selection_timeout_ms=int(
            current_app.config.get("MONGODB_SERVER_SELECTION_TIMEOUT_MS", 2000)
        ),
        max_pool_size=int(current_app.config.get("MONGODB_MAX_POOL_SIZE", 20)),
        min_pool_size=int(current_app.config.get("MONGODB_MIN_POOL_SIZE", 1)),
    )
    return jsonify({"status": "ok", **status}), 200


@history_bp.get("/history/advisory")
def advisory_history_list():
    """List advisory conversation sessions for the requesting X-Client-ID."""
    try:
        client_id = _require_client_id()
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "CLIENT_ID_REQUIRED"}), 400

    try:
        limit, skip = _parse_pagination()
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "VALIDATION_ERROR"}), 400

    db, err_resp = _get_db_or_error()
    if err_resp is not None:
        return err_resp

    try:
        sessions, total = list_advisory_sessions(
            db, client_id=client_id, limit=limit, skip=skip
        )
    except PyMongoError:
        return (
            jsonify(
                {
                    "error": "Unable to read advisory history from MongoDB.",
                    "code": "DATABASE_UNAVAILABLE",
                }
            ),
            503,
        )

    return (
        jsonify(
            {
                "status": "ok",
                "total": total,
                "limit": limit,
                "skip": skip,
                "sessions": sessions,
            }
        ),
        200,
    )


@history_bp.get("/history/advisory/<session_id>")
def advisory_history_detail(session_id: str):
    """Retrieve messages for a single advisory session owned by X-Client-ID."""
    try:
        client_id = _require_client_id()
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "CLIENT_ID_REQUIRED"}), 400

    try:
        cleaned_session_id = validate_session_id(session_id)
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_SESSION_ID"}), 400

    db, err_resp = _get_db_or_error()
    if err_resp is not None:
        return err_resp

    try:
        session_doc, messages = get_advisory_session_with_messages(
            db, session_id=cleaned_session_id, client_id=client_id
        )
    except PyMongoError:
        return (
            jsonify(
                {
                    "error": "Unable to read session messages from MongoDB.",
                    "code": "DATABASE_UNAVAILABLE",
                }
            ),
            503,
        )

    if session_doc is None:
        return (
            jsonify(
                {
                    "error": "Advisory session not found for this client.",
                    "code": "SESSION_NOT_FOUND",
                }
            ),
            404,
        )

    return (
        jsonify(
            {
                "status": "ok",
                "session": session_doc,
                "messages": messages,
            }
        ),
        200,
    )


@history_bp.get("/history/disease")
def disease_history_list():
    """List crop disease prediction metadata for the requesting X-Client-ID."""
    try:
        client_id = _require_client_id()
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "CLIENT_ID_REQUIRED"}), 400

    try:
        limit, skip = _parse_pagination()
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "VALIDATION_ERROR"}), 400

    db, err_resp = _get_db_or_error()
    if err_resp is not None:
        return err_resp

    try:
        predictions, total = list_disease_predictions(
            db, client_id=client_id, limit=limit, skip=skip
        )
    except PyMongoError:
        return (
            jsonify(
                {
                    "error": "Unable to read disease prediction history from MongoDB.",
                    "code": "DATABASE_UNAVAILABLE",
                }
            ),
            503,
        )

    return (
        jsonify(
            {
                "status": "ok",
                "total": total,
                "limit": limit,
                "skip": skip,
                "predictions": predictions,
            }
        ),
        200,
    )
