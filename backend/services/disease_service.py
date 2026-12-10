"""Plant disease CNN inference service and Gemini clinical guidance."""

from __future__ import annotations

import gc
import json
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import tensorflow as tf

from ml.dataset import (
    InvalidImageError,
    parse_plantvillage_label,
    preprocess_image_bytes,
)
from services.gemini_service import (
    AdvisoryServiceError,
    MissingApiKeyError,
    generate_content_with_fallback,
    is_api_key_configured,
)

_PREDICT_SEMAPHORE = threading.BoundedSemaphore(1)
_TF_CONFIG_LOCK = threading.Lock()
_TF_CONFIGURED = False


def _configure_tf_runtime(tf_module: Any) -> None:
    """Apply conservative CPU threading limits before loading Keras weights."""
    global _TF_CONFIGURED
    if _TF_CONFIGURED:
        return
    with _TF_CONFIG_LOCK:
        if _TF_CONFIGURED:
            return
        try:
            intra_threads = max(1, int(os.getenv("TF_NUM_INTRAOP_THREADS", "1")))
            inter_threads = max(1, int(os.getenv("TF_NUM_INTEROP_THREADS", "1")))
            tf_module.config.threading.set_intra_op_parallelism_threads(intra_threads)
            tf_module.config.threading.set_inter_op_parallelism_threads(inter_threads)
        except (RuntimeError, ValueError):
            # TensorFlow runtime may already be initialized (e.g. during unit tests).
            pass
        _TF_CONFIGURED = True


def _load_class_map(class_indices_path: Path) -> dict[str, dict[str, Any]]:
    """Load and normalize PlantVillage class index metadata from JSON."""
    raw_classes = json.loads(class_indices_path.read_text(encoding="utf-8"))
    if not isinstance(raw_classes, dict) or not raw_classes:
        raise ValueError("class_indices.json is empty or invalid.")

    class_map: dict[str, dict[str, Any]] = {}
    for idx_key, value in raw_classes.items():
        if isinstance(value, dict) and "crop" in value and "disease" in value:
            class_map[str(idx_key)] = value
        elif isinstance(value, str):
            class_map[str(idx_key)] = parse_plantvillage_label(value)
        else:
            raise ValueError(f"Invalid class entry for index {idx_key}.")
    return class_map


class ModelNotAvailableError(AdvisoryServiceError):
    """Raised when the trained MobileNetV2 disease model or class index is missing."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            status_code=503,
            code="MODEL_NOT_FOUND",
            message=message
            or (
                "No trained plant disease detection model is currently available. "
                "Train the MobileNetV2 model on the PlantVillage dataset using "
                "backend/ml/train.py first."
            ),
        )


class _ModelCache:
    """Thread-safe cache keyed by model file path and modification timestamp."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, float, str, float] | None = None
        self._model: tf.keras.Model | None = None
        self._class_map: dict[str, dict[str, Any]] | None = None

    def get_or_load(
        self, model_path: Path, class_indices_path: Path
    ) -> tuple[tf.keras.Model, dict[str, dict[str, Any]]]:
        if not model_path.is_file() or not class_indices_path.is_file():
            raise ModelNotAvailableError()

        cache_key = (
            str(model_path),
            model_path.stat().st_mtime,
            str(class_indices_path),
            class_indices_path.stat().st_mtime,
        )

        with self._lock:
            if (
                self._key == cache_key
                and self._model is not None
                and self._class_map is not None
            ):
                return self._model, self._class_map

            try:
                import tensorflow as tf

                _configure_tf_runtime(tf)
                class_map = _load_class_map(class_indices_path)
                loaded_model = tf.keras.models.load_model(str(model_path), compile=False)
            except Exception as exc:
                raise ModelNotAvailableError(
                    "Trained disease model artifacts exist but could not be loaded cleanly."
                ) from exc

            self._key = cache_key
            self._model = loaded_model
            self._class_map = class_map
            return loaded_model, class_map

    def clear(self) -> None:
        with self._lock:
            self._key = None
            self._model = None
            self._class_map = None


_MODEL_CACHE = _ModelCache()


def clear_model_cache() -> None:
    """Clear the cached TensorFlow model (useful for tests)."""
    _MODEL_CACHE.clear()


def _read_evaluation_summary(eval_report_path: Path) -> dict[str, Any] | None:
    """Read real evaluation metrics from disk if evaluation_report.json exists."""
    if not eval_report_path.is_file():
        return None
    try:
        data = json.loads(eval_report_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        training = data.get("training") or {}
        evaluation = data.get("evaluation") or {}
        return {
            "trained_at": data.get("trained_at"),
            "dataset_counts": data.get("dataset_counts"),
            "final_train_accuracy": training.get("final_train_accuracy"),
            "best_val_accuracy": training.get("best_val_accuracy"),
            "test_accuracy": evaluation.get("test_accuracy"),
            "macro_precision": evaluation.get("macro_precision"),
            "macro_recall": evaluation.get("macro_recall"),
            "macro_f1_score": evaluation.get("macro_f1_score"),
        }
    except (OSError, json.JSONDecodeError):
        return None


def get_model_status(
    *,
    model_path: str | Path,
    class_indices_path: str | Path,
    evaluation_report_path: str | Path,
    image_size: int = 224,
) -> dict[str, Any]:
    """Return honest availability and metadata without loading TensorFlow weights."""
    m_path = Path(model_path).resolve()
    c_path = Path(class_indices_path).resolve()
    e_path = Path(evaluation_report_path).resolve()

    if not m_path.is_file() or not c_path.is_file() or m_path.stat().st_size <= 0:
        return {
            "model_ready": False,
            "model_architecture": "MobileNetV2 (ImageNet Transfer Learning)",
            "model_path": str(m_path),
            "image_size": image_size,
            "class_count": 0,
            "classes": [],
            "evaluation": None,
            "message": (
                "No trained MobileNetV2 model is currently present on disk. "
                "Prepare the PlantVillage dataset and run backend/ml/train.py to enable predictions."
            ),
        }

    try:
        class_map = _load_class_map(c_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {
            "model_ready": False,
            "model_architecture": "MobileNetV2 (ImageNet Transfer Learning)",
            "model_path": str(m_path),
            "image_size": image_size,
            "class_count": 0,
            "classes": [],
            "evaluation": None,
            "message": "Trained disease model artifacts exist but could not be loaded cleanly.",
        }

    ordered_classes = [
        class_map[key] for key in sorted(class_map.keys(), key=lambda k: int(k))
    ]
    return {
        "model_ready": True,
        "model_architecture": "MobileNetV2 (ImageNet Transfer Learning)",
        "model_path": str(m_path),
        "image_size": image_size,
        "class_count": len(ordered_classes),
        "classes": ordered_classes,
        "evaluation": _read_evaluation_summary(e_path),
        "message": f"MobileNetV2 model ready across {len(ordered_classes)} PlantVillage classes.",
    }


def predict_plant_disease(
    image_bytes: bytes,
    *,
    model_path: str | Path,
    class_indices_path: str | Path,
    image_size: int = 224,
    top_k: int = 3,
) -> dict[str, Any]:
    """Validate/preprocess leaf image bytes and run real MobileNetV2 inference."""
    import numpy as np

    m_path = Path(model_path).resolve()
    c_path = Path(class_indices_path).resolve()
    tensor = None
    raw_probs = None
    try:
        with _PREDICT_SEMAPHORE:
            tensor, image_meta = preprocess_image_bytes(
                image_bytes, target_size=(image_size, image_size)
            )
            model, class_map = _MODEL_CACHE.get_or_load(m_path, c_path)
            raw_probs = model.predict(tensor, verbose=0)
            probs = np.asarray(raw_probs[0], dtype=np.float64)
    finally:
        del tensor, raw_probs

    if probs.ndim != 1 or probs.size == 0:
        raise ModelNotAvailableError("Model produced an invalid prediction vector.")

    sorted_indices = np.argsort(probs)[::-1][: max(1, min(top_k, probs.size))]
    top_predictions = []
    for idx in sorted_indices:
        entry = class_map.get(str(int(idx)))
        if entry is None:
            entry = parse_plantvillage_label(f"Class_{int(idx)}")
        top_predictions.append(
            {
                "class_index": int(idx),
                "raw_label": entry.get("raw_label", f"Class_{int(idx)}"),
                "crop": entry.get("crop", "Unknown Crop"),
                "disease": entry.get("disease", "Unknown"),
                "is_healthy": bool(entry.get("is_healthy", False)),
                "confidence": round(float(probs[int(idx)]), 6),
            }
        )

    del probs
    gc.collect()

    return {
        "prediction": top_predictions[0],
        "top_predictions": top_predictions,
        "image_info": image_meta,
    }


def build_disease_guidance_prompts(
    prediction: dict[str, Any],
    *,
    language: str = "English",
) -> tuple[str, str]:
    """Build Gemini prompt for structured crop disease explanation and guidance."""
    system_instruction = (
        "You are AgriGen AI, an intelligent agricultural plant health assistant.\n\n"
        f"LANGUAGE REQUIREMENT:\n"
        f"- Write the entire response in {language}.\n\n"
        "REQUIRED RESPONSE STRUCTURE:\n"
        "Organize your response clearly using these 5 numbered sections "
        "(localize headings naturally if the language is not English):\n"
        "1. Disease Explanation\n"
        "2. Symptoms\n"
        "3. Treatment Recommendations\n"
        "4. Prevention Methods\n"
        "5. Additional Farming Guidance\n\n"
        "ACCURACY & SAFETY RULES:\n"
        "- Base your explanation on the CNN image classification result provided below.\n"
        "- Acknowledge that visual AI predictions are screening aids, not definitive lab diagnoses.\n"
        "- Do NOT invent chemical dosages, brand-specific pesticide prescriptions, or unverified claims.\n"
        "- If the plant is classified as Healthy, explain how to maintain crop health and preventive scouting.\n"
        "- Encourage confirming symptoms with a local agricultural extension officer or plant pathology lab before applying chemical treatments."
    )

    health_note = "Healthy leaf" if prediction.get("is_healthy") else "Disease detected"
    confidence_pct = round(float(prediction.get("confidence", 0.0)) * 100.0, 2)
    user_prompt = (
        "CNN Plant Health Classification Result:\n"
        f"- Predicted Crop: {prediction.get('crop')}\n"
        f"- Predicted Condition: {prediction.get('disease')} ({health_note})\n"
        f"- Raw Label: {prediction.get('raw_label')}\n"
        f"- Model Confidence: {confidence_pct}%\n"
        f"- Preferred Language: {language}\n\n"
        "Please provide clear, safe, farmer-friendly guidance following all 5 required sections."
    )
    return system_instruction, user_prompt


def generate_disease_guidance(
    prediction: dict[str, Any],
    *,
    api_key: str | None,
    model_name: str = "gemini-3.5-flash-lite",
    fallback_models: list[str] | tuple[str, ...] = (
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
    ),
    timeout_seconds: float = 45.0,
    per_attempt_timeout_seconds: float = 15.0,
    retry_attempts: int = 2,
    language: str = "English",
) -> str:
    """Generate structured Gemini disease guidance with bounded retries and fallback."""
    if not is_api_key_configured(api_key):
        raise MissingApiKeyError()

    system_instruction, user_prompt = build_disease_guidance_prompts(
        prediction, language=language
    )
    text, _ = generate_content_with_fallback(
        api_key=api_key,
        primary_model=model_name,
        fallback_models=fallback_models,
        contents=user_prompt,
        system_instruction=system_instruction,
        temperature=0.35,
        total_timeout_seconds=timeout_seconds,
        per_attempt_timeout_seconds=per_attempt_timeout_seconds,
        retry_attempts=retry_attempts,
    )
    return text
