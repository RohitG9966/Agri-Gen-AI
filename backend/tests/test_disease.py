"""Stage 4 automated tests for PlantVillage dataset, MobileNetV2, and disease APIs."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google.genai import errors as genai_errors  # noqa: E402

from app import create_app  # noqa: E402
from ml.dataset import (  # noqa: E402
    InvalidImageError,
    create_tf_dataset,
    discover_plantvillage_classes,
    parse_plantvillage_label,
    prepare_plantvillage_datasets,
    preprocess_image_bytes,
)
from ml.evaluate import evaluate_model, evaluate_predictions  # noqa: E402
from ml.model import build_mobilenetv2_model, unfreeze_for_fine_tuning  # noqa: E402
from services.disease_service import (  # noqa: E402
    build_disease_guidance_prompts,
    clear_model_cache,
    generate_disease_guidance,
)
from services.gemini_service import (  # noqa: E402
    GeminiAuthError,
    GeminiRateLimitError,
    GeminiUnavailableError,
    clear_genai_client_cache,
)


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (300, 240)) -> bytes:
    """Create valid synthetic RGB image bytes with spatial gradient in memory."""
    w, h = size
    x = np.linspace(20, 230, w, dtype=np.uint8)[None, :]
    y = np.linspace(30, 210, h, dtype=np.uint8)[:, None]
    rgb = np.stack(
        [
            np.broadcast_to(x, (h, w)),
            np.broadcast_to(y, (h, w)),
            ((np.broadcast_to(x, (h, w)).astype(np.uint16) + y) // 2).astype(np.uint8),
        ],
        axis=-1,
    )
    img = Image.fromarray(rgb, mode="RGB")
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class Stage4DiseaseDetectionTests(unittest.TestCase):
    """Verify PlantVillage preprocessing, MobileNetV2 model, evaluation, and APIs."""

    def setUp(self) -> None:
        clear_model_cache()
        clear_genai_client_cache()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmpdir.name)
        self.model_path = self.tmp_root / "models" / "crop_disease_mobilenetv2.keras"
        self.classes_path = self.tmp_root / "models" / "class_indices.json"
        self.eval_path = self.tmp_root / "models" / "evaluation_report.json"

        self.app = create_app()
        self.app.config["TESTING"] = True
        self.app.config["ML_MODEL_PATH"] = str(self.model_path)
        self.app.config["ML_CLASS_INDICES_PATH"] = str(self.classes_path)
        self.app.config["ML_EVALUATION_REPORT_PATH"] = str(self.eval_path)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        clear_model_cache()
        clear_genai_client_cache()
        self._tmpdir.cleanup()

    def _create_saved_test_model(self) -> None:
        """Build and save a real Keras MobileNetV2 classifier (random weights) for IO tests."""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        model, _ = build_mobilenetv2_model(
            num_classes=3,
            image_size=224,
            base_weights=None,
        )
        model.save(str(self.model_path))

        classes = {
            "0": parse_plantvillage_label("Potato___Early_blight"),
            "1": parse_plantvillage_label("Tomato___Early_blight"),
            "2": parse_plantvillage_label("Tomato___healthy"),
        }
        self.classes_path.write_text(json.dumps(classes, indent=2), encoding="utf-8")
        self.eval_path.write_text(
            json.dumps(
                {
                    "trained_at": "2026-12-08T00:00:00+00:00",
                    "dataset_counts": {"total": 30, "train": 21, "val": 4, "test": 5},
                    "training": {
                        "final_train_accuracy": 0.9,
                        "best_val_accuracy": 0.85,
                    },
                    "evaluation": {
                        "test_accuracy": 0.8,
                        "macro_precision": 0.8,
                        "macro_recall": 0.8,
                        "macro_f1_score": 0.8,
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def test_parse_plantvillage_label(self) -> None:
        diseased = parse_plantvillage_label("Tomato___Early_blight")
        self.assertEqual(diseased["crop"], "Tomato")
        self.assertEqual(diseased["disease"], "Early blight")
        self.assertFalse(diseased["is_healthy"])

        healthy = parse_plantvillage_label("Potato___healthy")
        self.assertEqual(healthy["crop"], "Potato")
        self.assertEqual(healthy["disease"], "Healthy")
        self.assertTrue(healthy["is_healthy"])

    def test_dataset_discovery_splitting_and_preprocessing(self) -> None:
        ds_root = self.tmp_root / "plantvillage"
        for cls_name in (
            "Apple___Apple_scab",
            "Potato___Late_blight",
            "Tomato___healthy",
        ):
            cls_dir = ds_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(6):
                (cls_dir / f"leaf_{idx}.jpg").write_bytes(_make_image_bytes("JPEG", (180, 180)))

        class_names, paths, labels = discover_plantvillage_classes(ds_root)
        self.assertEqual(
            class_names,
            ["Apple___Apple_scab", "Potato___Late_blight", "Tomato___healthy"],
        )
        self.assertEqual(len(paths), 18)
        self.assertEqual(len(labels), 18)

        prepared = prepare_plantvillage_datasets(ds_root, batch_size=4)
        self.assertEqual(prepared["num_classes"], 3)
        self.assertEqual(prepared["counts"]["total"], 18)
        self.assertGreater(prepared["counts"]["train"], 0)
        self.assertGreater(prepared["counts"]["val"], 0)
        self.assertGreater(prepared["counts"]["test"], 0)

        for batch_x, _ in prepared["test_ds"].take(1):
            self.assertEqual(tuple(batch_x.shape[1:]), (224, 224, 3))
            self.assertGreaterEqual(float(np.min(batch_x.numpy())), -1.01)
            self.assertLessEqual(float(np.max(batch_x.numpy())), 1.01)

    def test_image_bytes_preprocessing_and_invalid_images(self) -> None:
        tensor, meta = preprocess_image_bytes(_make_image_bytes("PNG", (400, 300)))
        self.assertEqual(tensor.shape, (1, 224, 224, 3))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(meta["format"], "PNG")
        self.assertEqual(meta["original_width"], 400)
        self.assertEqual(meta["original_height"], 300)

        with self.assertRaises(InvalidImageError):
            preprocess_image_bytes(b"")

        with self.assertRaises(InvalidImageError):
            preprocess_image_bytes(b"definitely not an image")

        with self.assertRaises(InvalidImageError):
            preprocess_image_bytes(_make_image_bytes("GIF", (64, 64)))

    def test_mobilenetv2_architecture_fine_tuning_and_evaluation(self) -> None:
        model, base_model = build_mobilenetv2_model(
            num_classes=3, image_size=224, base_weights=None
        )
        self.assertFalse(base_model.trainable)
        self.assertEqual(model.output_shape, (None, 3))

        unfreeze_for_fine_tuning(model, base_model, unfreeze_from_layer=-10)
        self.assertTrue(any(layer.trainable for layer in base_model.layers[-10:]))

        metrics = evaluate_predictions(
            [0, 1, 2, 0, 1, 2],
            [0, 1, 2, 0, 2, 2],
            ["Potato___Early_blight", "Tomato___Early_blight", "Tomato___healthy"],
        )
        self.assertAlmostEqual(metrics["test_accuracy"], 5 / 6, places=4)
        self.assertEqual(len(metrics["confusion_matrix"]), 3)
        self.assertIn("Tomato___healthy", metrics["classification_report"])

        # Real evaluate_model pass over a tf.data.Dataset
        ds_root = self.tmp_root / "pv_eval"
        for cls_name in (
            "Potato___Early_blight",
            "Tomato___Early_blight",
            "Tomato___healthy",
        ):
            d = ds_root / cls_name
            d.mkdir(parents=True, exist_ok=True)
            for idx in range(4):
                (d / f"img_{idx}.png").write_bytes(_make_image_bytes("PNG", (128, 128)))
        prepared = prepare_plantvillage_datasets(ds_root, batch_size=2)
        eval_res = evaluate_model(model, prepared["test_ds"], prepared["class_names"])
        self.assertIn("test_accuracy", eval_res)
        self.assertIn("macro_f1_score", eval_res)

    def test_model_status_and_predict_when_model_missing(self) -> None:
        status_resp = self.client.get("/api/model/status")
        self.assertEqual(status_resp.status_code, 200)
        status_data = status_resp.get_json()
        self.assertFalse(status_data["model_ready"])
        self.assertIsNone(status_data["evaluation"])

        # Missing image field -> 400
        missing_file = self.client.post("/api/disease/predict", data={})
        self.assertEqual(missing_file.status_code, 400)
        self.assertEqual(missing_file.get_json()["code"], "IMAGE_REQUIRED")

        # Invalid image bytes -> 400
        bad_img = self.client.post(
            "/api/disease/predict",
            data={"image": (BytesIO(b"bad bytes"), "leaf.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_img.status_code, 400)
        self.assertEqual(bad_img.get_json()["code"], "INVALID_IMAGE")

        # Valid image but missing trained model -> 503 MODEL_NOT_FOUND
        no_model = self.client.post(
            "/api/disease/predict",
            data={"image": (BytesIO(_make_image_bytes("JPEG")), "leaf.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(no_model.status_code, 503)
        self.assertEqual(no_model.get_json()["code"], "MODEL_NOT_FOUND")
        self.assertNotIn("prediction", no_model.get_json())

    @patch("routes.disease.generate_disease_guidance")
    def test_model_loading_and_prediction_with_saved_keras_model(
        self, mock_guidance: MagicMock
    ) -> None:
        self._create_saved_test_model()
        mock_guidance.return_value = (
            "1. Disease Explanation\nSample guidance.\n"
            "2. Symptoms\nSpots.\n"
            "3. Treatment Recommendations\nConsult expert.\n"
            "4. Prevention Methods\nAirflow.\n"
            "5. Additional Farming Guidance\nMonitor field."
        )

        status_resp = self.client.get("/api/model/status")
        self.assertEqual(status_resp.status_code, 200)
        status_data = status_resp.get_json()
        self.assertTrue(status_data["model_ready"])
        self.assertEqual(status_data["class_count"], 3)
        self.assertEqual(status_data["evaluation"]["test_accuracy"], 0.8)

        pred_resp = self.client.post(
            "/api/disease/predict",
            data={
                "image": (BytesIO(_make_image_bytes("JPEG", (256, 256))), "tomato.jpg"),
                "language": "English",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(pred_resp.status_code, 200)
        data = pred_resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("crop", data["prediction"])
        self.assertIn("disease", data["prediction"])
        self.assertGreaterEqual(data["prediction"]["confidence"], 0.0)
        self.assertLessEqual(data["prediction"]["confidence"], 1.0)
        self.assertEqual(len(data["top_predictions"]), 3)
        self.assertEqual(data["guidance_status"], "ok")
        self.assertIn("Disease Explanation", data["guidance"])

    @patch("routes.disease.generate_disease_guidance")
    def test_prediction_succeeds_honestly_when_gemini_guidance_fails(
        self, mock_guidance: MagicMock
    ) -> None:
        self._create_saved_test_model()
        mock_guidance.side_effect = GeminiUnavailableError()

        resp = self.client.post(
            "/api/disease/predict",
            data={"image": (BytesIO(_make_image_bytes("PNG")), "leaf.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("prediction", data)
        self.assertEqual(data["guidance_status"], "unavailable")
        self.assertIsNone(data["guidance"])
        self.assertTrue(data["guidance_error"])

    def test_disease_guidance_prompt_contains_all_required_sections(self) -> None:
        sys_prompt, user_prompt = build_disease_guidance_prompts(
            {
                "crop": "Tomato",
                "disease": "Early blight",
                "raw_label": "Tomato___Early_blight",
                "is_healthy": False,
                "confidence": 0.94,
            },
            language="Hindi",
        )
        self.assertIn("Hindi", sys_prompt)
        for section in (
            "1. Disease Explanation",
            "2. Symptoms",
            "3. Treatment Recommendations",
            "4. Prevention Methods",
            "5. Additional Farming Guidance",
        ):
            self.assertIn(section, sys_prompt)
        self.assertIn("94.0%", user_prompt)

    def test_preprocessing_parity_with_tf_training_pipeline(self) -> None:
        for ext, fmt in (("jpg", "JPEG"), ("png", "PNG"), ("bmp", "BMP")):
            raw = _make_image_bytes(fmt, (320, 240))
            img_path = self.tmp_root / f"parity.{ext}"
            img_path.write_bytes(raw)

            pred_tensor, meta = preprocess_image_bytes(raw, target_size=(224, 224))
            ds = create_tf_dataset(
                [str(img_path)],
                [0],
                image_size=(224, 224),
                batch_size=1,
                shuffle=False,
                augment=False,
            )
            train_tensor, _ = next(iter(ds))
            max_diff = float(np.max(np.abs(pred_tensor - train_tensor.numpy())))
            self.assertEqual(pred_tensor.shape, (1, 224, 224, 3))
            self.assertEqual(pred_tensor.dtype, np.float32)
            self.assertEqual(meta["format"], fmt)
            self.assertLessEqual(max_diff, 1e-6)

        # WEBP and EXIF-oriented JPEG remain supported and produce valid [-1, 1] tensors
        webp_tensor, webp_meta = preprocess_image_bytes(
            _make_image_bytes("WEBP", (280, 210)), target_size=(224, 224)
        )
        self.assertEqual(webp_meta["format"], "WEBP")
        self.assertEqual(webp_tensor.shape, (1, 224, 224, 3))
        self.assertGreaterEqual(float(webp_tensor.min()), -1.01)
        self.assertLessEqual(float(webp_tensor.max()), 1.01)

        # EXIF orientation=6 (90-degree rotation swaps 300x200 -> 200x300)
        rot_img = Image.new("RGB", (300, 200), color=(30, 140, 60))
        exif = rot_img.getexif()
        exif[274] = 6
        rot_buf = BytesIO()
        rot_img.save(rot_buf, format="JPEG", exif=exif)
        rot_tensor, rot_meta = preprocess_image_bytes(
            rot_buf.getvalue(), target_size=(224, 224)
        )
        self.assertEqual(rot_meta["original_width"], 200)
        self.assertEqual(rot_meta["original_height"], 300)
        self.assertEqual(rot_tensor.shape, (1, 224, 224, 3))

    @patch("services.gemini_service.genai.Client")
    def test_gemini_guidance_fallback_on_503_and_504(
        self, mock_client_cls: MagicMock
    ) -> None:
        sample_pred = {
            "crop": "Tomato",
            "disease": "Early blight",
            "raw_label": "Tomato___Early_blight",
            "is_healthy": False,
            "confidence": 0.91,
        }

        # Case 1: Primary 503 -> fallback succeeds
        ok_resp = MagicMock()
        ok_resp.text = "1. Disease Explanation\nRecovered via fallback."
        mock_client_cls.return_value.models.generate_content.side_effect = [
            genai_errors.APIError(
                503, {"error": {"message": "Overloaded", "status": "UNAVAILABLE"}}
            ),
            ok_resp,
        ]
        result = generate_disease_guidance(
            sample_pred,
            api_key="secret-test-key",
            model_name="gemini-3.5-flash-lite",
            fallback_models=("gemini-3.5-flash", "gemini-3.1-flash-lite"),
            timeout_seconds=30.0,
            per_attempt_timeout_seconds=10.0,
            retry_attempts=1,
        )
        self.assertIn("Recovered via fallback", result)
        called_models = [
            c.kwargs["model"]
            for c in mock_client_cls.return_value.models.generate_content.call_args_list
        ]
        self.assertEqual(
            called_models, ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
        )

        # Case 2: Primary 504 TimeoutError -> fallback succeeds
        mock_client_cls.return_value.models.generate_content.reset_mock()
        mock_client_cls.return_value.models.generate_content.side_effect = [
            TimeoutError("Socket timeout"),
            ok_resp,
        ]
        result2 = generate_disease_guidance(
            sample_pred,
            api_key="secret-test-key",
            model_name="gemini-3.5-flash-lite",
            fallback_models=("gemini-3.5-flash",),
            timeout_seconds=30.0,
            per_attempt_timeout_seconds=10.0,
            retry_attempts=1,
        )
        self.assertIn("Recovered via fallback", result2)

    @patch("services.gemini_service.genai.Client")
    def test_gemini_guidance_does_not_fallback_on_auth_or_rate_limit(
        self, mock_client_cls: MagicMock
    ) -> None:
        sample_pred = {
            "crop": "Tomato",
            "disease": "Healthy",
            "raw_label": "Tomato___healthy",
            "is_healthy": True,
            "confidence": 0.99,
        }

        mock_client_cls.return_value.models.generate_content.side_effect = (
            genai_errors.APIError(
                401, {"error": {"message": "Invalid key", "status": "UNAUTHENTICATED"}}
            )
        )
        with self.assertRaises(GeminiAuthError) as auth_ctx:
            generate_disease_guidance(
                sample_pred,
                api_key="secret-bad-key",
                model_name="gemini-3.5-flash-lite",
                fallback_models=("gemini-3.5-flash", "gemini-3.1-flash-lite"),
            )
        self.assertNotIn("secret-bad-key", str(auth_ctx.exception))
        self.assertEqual(
            mock_client_cls.return_value.models.generate_content.call_count, 1
        )

        mock_client_cls.return_value.models.generate_content.reset_mock()
        mock_client_cls.return_value.models.generate_content.side_effect = (
            genai_errors.APIError(
                429, {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}}
            )
        )
        with self.assertRaises(GeminiRateLimitError):
            generate_disease_guidance(
                sample_pred,
                api_key="secret-rate-key",
                model_name="gemini-3.5-flash-lite",
                fallback_models=("gemini-3.5-flash",),
            )
        self.assertEqual(
            mock_client_cls.return_value.models.generate_content.call_count, 1
        )

    @patch("services.gemini_service.genai.Client")
    def test_gemini_client_cache_reuses_client(
        self, mock_client_cls: MagicMock
    ) -> None:
        ok_resp = MagicMock()
        ok_resp.text = "1. Disease Explanation\nCached client OK."
        mock_client_cls.return_value.models.generate_content.return_value = ok_resp
        sample_pred = {
            "crop": "Potato",
            "disease": "Late blight",
            "raw_label": "Potato___Late_blight",
            "is_healthy": False,
            "confidence": 0.95,
        }

        for _ in range(3):
            generate_disease_guidance(
                sample_pred,
                api_key="cache-test-key",
                model_name="gemini-3.5-flash-lite",
                fallback_models=(),
                timeout_seconds=30.0,
                per_attempt_timeout_seconds=10.0,
                retry_attempts=2,
            )

        self.assertEqual(mock_client_cls.call_count, 1)

    @patch("services.gemini_service.genai.Client")
    def test_predict_endpoint_succeeds_when_all_gemini_models_fail_transiently(
        self, mock_client_cls: MagicMock
    ) -> None:
        self._create_saved_test_model()
        self.app.config["GEMINI_API_KEY"] = "secret-endpoint-key"
        self.app.config["GEMINI_FALLBACK_MODELS"] = ["gemini-3.5-flash"]
        mock_client_cls.return_value.models.generate_content.side_effect = (
            genai_errors.APIError(
                503, {"error": {"message": "Overloaded", "status": "UNAVAILABLE"}}
            )
        )

        resp = self.client.post(
            "/api/disease/predict",
            data={"image": (BytesIO(_make_image_bytes("JPEG")), "leaf.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("prediction", data)
        self.assertEqual(data["guidance_status"], "unavailable")
        self.assertIsNone(data["guidance"])
        self.assertNotIn("secret-endpoint-key", str(data))
        self.assertEqual(
            mock_client_cls.return_value.models.generate_content.call_count, 2
        )

    def test_model_status_does_not_load_keras_and_predict_loads_once(self) -> None:
        import tensorflow as tf
        import services.disease_service as ds

        self._create_saved_test_model()
        clear_model_cache()

        with patch.object(
            ds._MODEL_CACHE,
            "get_or_load",
            wraps=ds._MODEL_CACHE.get_or_load,
        ) as wrapped_cache_get:
            status_resp = self.client.get("/api/model/status")
            self.assertEqual(status_resp.status_code, 200)
            self.assertTrue(status_resp.get_json()["model_ready"])
            self.assertEqual(wrapped_cache_get.call_count, 0)

        with patch.object(
            tf.keras.models,
            "load_model",
            wraps=tf.keras.models.load_model,
        ) as wrapped_load_model:
            for _ in range(2):
                resp = self.client.post(
                    "/api/disease/predict",
                    data={
                        "image": (BytesIO(_make_image_bytes("JPEG")), "leaf.jpg"),
                        "include_guidance": "false",
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp.status_code, 200)
            self.assertEqual(wrapped_load_model.call_count, 1)

    def test_startup_health_and_model_status_defer_heavy_imports(self) -> None:
        import subprocess

        probe_script = (
            "import json, sys; "
            f"sys.path.insert(0, {str(BACKEND_DIR)!r}); "
            "import app as entry; "
            "c = entry.app.test_client(); "
            "h = c.get('/api/health'); "
            "m = c.get('/api/model/status'); "
            "k = c.get('/api/knowledge/status'); "
            "loaded = {name: (name in sys.modules) for name in ('tensorflow', 'sklearn', 'faiss', 'pypdf')}; "
            "print(json.dumps({'health': h.status_code, 'model_ready': m.get_json()['model_ready'], 'class_count': m.get_json()['class_count'], 'kb_status': k.status_code, 'loaded': loaded}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_script],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["health"], 200)
        self.assertEqual(payload["kb_status"], 200)
        self.assertTrue(payload["model_ready"])
        self.assertEqual(payload["class_count"], 38)
        self.assertFalse(payload["loaded"]["tensorflow"])
        self.assertFalse(payload["loaded"]["sklearn"])
        self.assertFalse(payload["loaded"]["faiss"])
        self.assertFalse(payload["loaded"]["pypdf"])


if __name__ == "__main__":
    unittest.main()
