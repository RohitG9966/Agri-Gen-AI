"""Plant disease detection and model status API routes."""

from __future__ import annotations

from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify, request

from ml.dataset import InvalidImageError
from services.disease_service import (
    ModelNotAvailableError,
    generate_disease_guidance,
    get_model_status,
    predict_plant_disease,
)
from services.gemini_service import AdvisoryServiceError
from services.history_service import persist_disease_prediction

disease_bp = Blueprint("disease", __name__, url_prefix="/api")


@disease_bp.get("/model/status")
def model_status():
    """Return availability and evaluation summary for the MobileNetV2 disease model."""
    status = get_model_status(
        model_path=current_app.config["ML_MODEL_PATH"],
        class_indices_path=current_app.config["ML_CLASS_INDICES_PATH"],
        evaluation_report_path=current_app.config["ML_EVALUATION_REPORT_PATH"],
        image_size=int(current_app.config.get("ML_IMAGE_SIZE", 224)),
    )
    return jsonify({"status": "ok", **status}), 200


@disease_bp.post("/disease/predict")
def predict_disease():
    """Analyze an uploaded crop leaf image and optionally generate Gemini guidance."""
    if "image" not in request.files:
        return (
            jsonify(
                {
                    "error": "An image file field named 'image' is required.",
                    "code": "IMAGE_REQUIRED",
                }
            ),
            400,
        )

    uploaded = request.files["image"]
    if not uploaded or not uploaded.filename:
        return (
            jsonify(
                {
                    "error": "Please select a valid leaf image file to upload.",
                    "code": "IMAGE_REQUIRED",
                }
            ),
            400,
        )

    image_bytes = uploaded.read()
    max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 10 * 1024 * 1024))
    if len(image_bytes) > max_bytes:
        return (
            jsonify(
                {
                    "error": f"Image file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
                    "code": "FILE_TOO_LARGE",
                }
            ),
            400,
        )

    language = (request.form.get("language") or "English").strip()[:60] or "English"
    include_guidance = (
        request.form.get("include_guidance", "true").strip().lower()
        not in ("0", "false", "no")
    )

    try:
        inference = predict_plant_disease(
            image_bytes,
            model_path=current_app.config["ML_MODEL_PATH"],
            class_indices_path=current_app.config["ML_CLASS_INDICES_PATH"],
            image_size=int(current_app.config.get("ML_IMAGE_SIZE", 224)),
        )
    except InvalidImageError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400
    except ModelNotAvailableError as exc:
        return jsonify({"error": exc.message, "code": exc.code}), exc.status_code
    except Exception:
        return (
            jsonify(
                {
                    "error": "An unexpected error occurred while analyzing the leaf image.",
                    "code": "PREDICTION_ERROR",
                }
            ),
            500,
        )
    finally:
        # Release uploaded image buffer before Gemini guidance HTTP calls.
        del image_bytes

    guidance_text = None
    guidance_status = "skipped"
    guidance_error = None

    if include_guidance:
        try:
            guidance_text = generate_disease_guidance(
                inference["prediction"],
                api_key=current_app.config.get("GEMINI_API_KEY", ""),
                model_name=current_app.config.get(
                    "GEMINI_MODEL", "gemini-3.5-flash-lite"
                ),
                fallback_models=current_app.config.get(
                    "GEMINI_FALLBACK_MODELS",
                    ("gemini-3.5-flash", "gemini-3.1-flash-lite"),
                ),
                timeout_seconds=float(
                    current_app.config.get("GEMINI_TIMEOUT_SECONDS", 45.0)
                ),
                per_attempt_timeout_seconds=float(
                    current_app.config.get("GEMINI_PER_ATTEMPT_TIMEOUT_SECONDS", 15.0)
                ),
                retry_attempts=int(current_app.config.get("GEMINI_RETRY_ATTEMPTS", 2)),
                language=language,
            )
            guidance_status = "ok"
        except AdvisoryServiceError as exc:
            guidance_status = "unavailable"
            guidance_error = exc.message
        except Exception:
            guidance_status = "unavailable"
            guidance_error = "Unable to generate Gemini disease guidance right now."

    persistence = persist_disease_prediction(
        raw_client_id=request.headers.get("X-Client-ID") or request.form.get("client_id"),
        image_filename=uploaded.filename,
        image_info=inference["image_info"],
        prediction=inference["prediction"],
        top_predictions=inference["top_predictions"],
        language=language,
        guidance_status=guidance_status,
        guidance=guidance_text,
        guidance_error=guidance_error,
    )

    return (
        jsonify(
            {
                "status": "ok",
                "prediction": inference["prediction"],
                "top_predictions": inference["top_predictions"],
                "image_info": inference["image_info"],
                "language": language,
                "guidance_status": guidance_status,
                "guidance": guidance_text,
                "guidance_error": guidance_error,
                "prediction_id": persistence["prediction_id"],
                "persisted": persistence["persisted"],
                "persistence_note": persistence["persistence_note"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ),
        200,
    )
