"""Agricultural advisory API routes for AgriGen AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from flask import Blueprint, current_app, jsonify, request

from services.gemini_service import AdvisoryServiceError
from services.history_service import persist_advisory_interaction

advisory_bp = Blueprint("advisory", __name__, url_prefix="/api/advisory")

FIELD_LIMITS: dict[str, tuple[str, int]] = {
    "crop_name": ("Crop Name", 100),
    "soil_type": ("Soil Type", 100),
    "location": ("Location", 150),
    "season": ("Season", 100),
    "fertilizer_type": ("Fertilizer Type", 100),
    "irrigation_method": ("Irrigation Method", 100),
    "language": ("Language Preference", 60),
    "user_query": ("User Query", 2000),
}


def validate_advisory_payload(
    raw_data: Any,
) -> tuple[dict[str, str] | None, list[dict[str, str]] | None, dict[str, str]]:
    """Validate and sanitize incoming advisory chat JSON payload."""
    if not isinstance(raw_data, dict):
        return None, None, {"body": "Request body must be a JSON object."}

    errors: dict[str, str] = {}
    cleaned: dict[str, str] = {}

    for field, (label, max_len) in FIELD_LIMITS.items():
        value = raw_data.get(field)
        if not isinstance(value, str):
            errors[field] = f"{label} is required and must be text."
            continue

        stripped = value.strip()
        if not stripped:
            errors[field] = f"{label} cannot be empty."
            continue

        if len(stripped) > max_len:
            errors[field] = f"{label} must be at most {max_len} characters."
            continue

        cleaned[field] = stripped

    history_cleaned: list[dict[str, str]] = []
    raw_history = raw_data.get("history")
    if raw_history is not None:
        if not isinstance(raw_history, list):
            errors["history"] = "Conversation history must be a list."
        else:
            for idx, item in enumerate(raw_history[-10:]):
                if not isinstance(item, dict):
                    errors["history"] = f"History item {idx} must be an object."
                    break
                role = item.get("role")
                content = item.get("content")
                if role not in ("user", "assistant"):
                    errors["history"] = (
                        f"History item {idx} role must be 'user' or 'assistant'."
                    )
                    break
                if not isinstance(content, str) or not content.strip():
                    errors["history"] = (
                        f"History item {idx} content must be non-empty text."
                    )
                    break
                history_cleaned.append(
                    {"role": role, "content": content.strip()[:2000]}
                )

    if errors:
        return None, None, errors

    return cleaned, history_cleaned, {}


@advisory_bp.post("/chat")
def advisory_chat():
    """Handle agricultural advisory queries using Google Gemini."""
    raw_data = request.get_json(silent=True)
    if raw_data is None:
        return (
            jsonify(
                {
                    "error": "Request body must be valid JSON.",
                    "code": "INVALID_JSON",
                }
            ),
            400,
        )

    cleaned_payload, history, validation_errors = validate_advisory_payload(raw_data)
    if validation_errors or cleaned_payload is None:
        return (
            jsonify(
                {
                    "error": "Please check the submitted agricultural input fields.",
                    "code": "VALIDATION_ERROR",
                    "details": validation_errors,
                }
            ),
            400,
        )

    api_key = current_app.config.get("GEMINI_API_KEY", "")
    model_name = current_app.config.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    fallback_models = current_app.config.get(
        "GEMINI_FALLBACK_MODELS",
        ("gemini-3.5-flash", "gemini-3.1-flash-lite"),
    )
    embedding_model = current_app.config.get(
        "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
    )
    index_dir = current_app.config["FAISS_INDEX_PATH"]
    timeout_seconds = float(current_app.config.get("GEMINI_TIMEOUT_SECONDS", 45.0))
    per_attempt_timeout_seconds = float(
        current_app.config.get("GEMINI_PER_ATTEMPT_TIMEOUT_SECONDS", 15.0)
    )
    retry_attempts = int(current_app.config.get("GEMINI_RETRY_ATTEMPTS", 2))
    top_k = int(current_app.config.get("RAG_TOP_K", 4))
    similarity_threshold = float(
        current_app.config.get("RAG_SIMILARITY_THRESHOLD", 0.55)
    )

    try:
        from services.rag_service import generate_rag_advisory

        rag_result = generate_rag_advisory(
            cleaned_payload,
            api_key=api_key,
            chat_model=model_name,
            fallback_models=fallback_models,
            embedding_model=embedding_model,
            index_dir=index_dir,
            timeout_seconds=timeout_seconds,
            per_attempt_timeout_seconds=per_attempt_timeout_seconds,
            retry_attempts=retry_attempts,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            history=history,
        )
    except AdvisoryServiceError as exc:
        return (
            jsonify(
                {
                    "error": exc.message,
                    "code": exc.code,
                }
            ),
            exc.status_code,
        )
    except Exception:
        return (
            jsonify(
                {
                    "error": "An unexpected server error occurred while processing the advisory request.",
                    "code": "INTERNAL_ERROR",
                }
            ),
            500,
        )

    persistence = persist_advisory_interaction(
        raw_client_id=request.headers.get("X-Client-ID") or raw_data.get("client_id"),
        raw_session_id=raw_data.get("session_id"),
        payload=cleaned_payload,
        advice=rag_result["advice"],
        model_name=model_name,
        rag=rag_result["rag"],
    )

    return (
        jsonify(
            {
                "status": "ok",
                "model": model_name,
                "language": cleaned_payload["language"],
                "advice": rag_result["advice"],
                "rag": rag_result["rag"],
                "session_id": persistence["session_id"],
                "persisted": persistence["persisted"],
                "persistence_note": persistence["persistence_note"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ),
        200,
    )
