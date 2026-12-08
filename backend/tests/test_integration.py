"""Stage 5 end-to-end integration tests across health, advisory, RAG, and disease modules."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from ml.dataset import parse_plantvillage_label  # noqa: E402
from ml.model import build_mobilenetv2_model  # noqa: E402
from services.disease_service import clear_model_cache  # noqa: E402
from services.gemini_service import (  # noqa: E402
    GeminiUnavailableError,
    clear_genai_client_cache,
)
from services.rag_service import generate_rag_advisory  # noqa: E402


def _make_jpeg() -> bytes:
    img = Image.new("RGB", (224, 224), color=(50, 150, 70))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class Stage5IntegrationTests(unittest.TestCase):
    """Verify integrated Flask routing, JSON error handlers, and cross-module compatibility."""

    def setUp(self) -> None:
        clear_model_cache()
        clear_genai_client_cache()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmpdir.name)
        self.docs_dir = self.tmp_root / "kb" / "documents"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir = self.tmp_root / "data" / "faiss_index"
        self.model_path = self.tmp_root / "models" / "crop_disease_mobilenetv2.keras"
        self.classes_path = self.tmp_root / "models" / "class_indices.json"
        self.eval_path = self.tmp_root / "models" / "evaluation_report.json"

        self.app = create_app()
        self.app.config["TESTING"] = True
        self.app.config["KNOWLEDGE_BASE_DIR"] = str(self.docs_dir)
        self.app.config["FAISS_INDEX_PATH"] = str(self.index_dir)
        self.app.config["ML_MODEL_PATH"] = str(self.model_path)
        self.app.config["ML_CLASS_INDICES_PATH"] = str(self.classes_path)
        self.app.config["ML_EVALUATION_REPORT_PATH"] = str(self.eval_path)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        clear_model_cache()
        clear_genai_client_cache()
        self._tmpdir.cleanup()

    def test_registered_routes_health_and_json_error_handlers(self) -> None:
        rules = {rule.rule for rule in self.app.url_map.iter_rules()}
        for expected in (
            "/api/health",
            "/api/advisory/chat",
            "/api/knowledge/status",
            "/api/knowledge/ingest",
            "/api/knowledge/search",
            "/api/model/status",
            "/api/disease/predict",
            "/api/database/status",
            "/api/history/advisory",
            "/api/history/disease",
        ):
            self.assertIn(expected, rules)

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        hdata = health.get_json()
        self.assertEqual(hdata["status"], "ok")
        self.assertGreaterEqual(hdata["stage"], 5)
        self.assertEqual(hdata["modules"]["advisory"], "active")
        self.assertEqual(hdata["modules"]["knowledge_rag"], "active")
        self.assertEqual(hdata["modules"]["disease_detection"], "active")

        not_found = self.client.get("/api/does-not-exist")
        self.assertEqual(not_found.status_code, 404)
        self.assertEqual(not_found.get_json()["code"], "NOT_FOUND")

        method_not_allowed = self.client.get("/api/advisory/chat")
        self.assertEqual(method_not_allowed.status_code, 405)
        self.assertEqual(method_not_allowed.get_json()["code"], "METHOD_NOT_ALLOWED")

    @patch("services.gemini_service.genai.Client")
    def test_multilingual_advisory_and_disease_coexist_without_conflict(
        self, mock_client_cls: MagicMock
    ) -> None:
        # Prepare minimal saved Keras model for disease endpoint
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        model, _ = build_mobilenetv2_model(
            num_classes=2, image_size=224, base_weights=None
        )
        model.save(str(self.model_path))
        self.classes_path.write_text(
            json.dumps(
                {
                    "0": parse_plantvillage_label("Tomato___Early_blight"),
                    "1": parse_plantvillage_label("Tomato___healthy"),
                }
            ),
            encoding="utf-8",
        )

        self.app.config["GEMINI_API_KEY"] = "integration-test-key"
        mock_resp = MagicMock()
        mock_resp.text = "1. Understanding the Query\nHindi advisory response."
        mock_client_cls.return_value.models.generate_content.return_value = mock_resp

        # 1. Knowledge status
        kb_resp = self.client.get("/api/knowledge/status")
        self.assertEqual(kb_resp.status_code, 200)

        # 2. Model status
        model_resp = self.client.get("/api/model/status")
        self.assertEqual(model_resp.status_code, 200)
        self.assertTrue(model_resp.get_json()["model_ready"])

        # 3. Multilingual Advisory request
        adv_resp = self.client.post(
            "/api/advisory/chat",
            json={
                "crop_name": "Tomato",
                "soil_type": "Loamy",
                "location": "Nashik, Maharashtra",
                "season": "Rabi (Winter)",
                "fertilizer_type": "Organic / Compost",
                "irrigation_method": "Drip Irrigation",
                "language": "Hindi",
                "user_query": "How to manage early blight?",
            },
        )
        self.assertEqual(adv_resp.status_code, 200)
        self.assertEqual(adv_resp.get_json()["language"], "Hindi")
        self.assertIn("rag", adv_resp.get_json())

        # 4. Disease prediction request
        pred_resp = self.client.post(
            "/api/disease/predict",
            data={"image": (BytesIO(_make_jpeg()), "tomato.jpg"), "language": "Hindi"},
            content_type="multipart/form-data",
        )
        self.assertEqual(pred_resp.status_code, 200)
        self.assertEqual(pred_resp.get_json()["guidance_status"], "ok")
        self.assertEqual(pred_resp.get_json()["language"], "Hindi")

    @patch("services.rag_service.generate_agricultural_advice")
    def test_rag_degrades_gracefully_when_vector_search_unavailable(
        self, mock_advice: MagicMock
    ) -> None:
        mock_advice.return_value = "1. Understanding the Query\nSafe general advice."
        mock_store = MagicMock()
        mock_store._store = MagicMock()
        mock_store.similarity_search.side_effect = GeminiUnavailableError()

        result = generate_rag_advisory(
            {
                "crop_name": "Wheat",
                "soil_type": "Alluvial",
                "location": "Punjab",
                "season": "Rabi",
                "fertilizer_type": "NPK Balanced",
                "irrigation_method": "Canal",
                "language": "English",
                "user_query": "Watering interval?",
            },
            api_key="test-key",
            index_dir=self.index_dir,
            vector_store=mock_store,
        )
        self.assertEqual(
            result["rag"]["retrieval_status"], "knowledge_base_unavailable"
        )
        self.assertEqual(result["rag"]["sources"], [])
        self.assertIn("Safe general advice", result["advice"])


if __name__ == "__main__":
    unittest.main()
