"""Stage 7 end-to-end validation for Workflows A, B, C, and security controls."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors
from langchain_core.embeddings import Embeddings
from PIL import Image
from pymongo.errors import ConnectionFailure

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from database.mongo_client import clear_mongo_cache  # noqa: E402
from ml.dataset import parse_plantvillage_label  # noqa: E402
from ml.model import build_mobilenetv2_model  # noqa: E402
from services.disease_service import clear_model_cache  # noqa: E402
from services.gemini_service import clear_genai_client_cache  # noqa: E402
from tests.test_database import InMemoryDatabase  # noqa: E402


class _WorkflowEmbeddings(Embeddings):
    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if ("blight" in low or "tomato" in low or "drip" in low) else 0.05,
            1.0 if ("wheat" in low or "canal" in low) else 0.05,
            1.0 if ("soil" in low or "compost" in low) else 0.05,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _make_jpeg_bytes(size: tuple[int, int] = (256, 256)) -> bytes:
    img = Image.new("RGB", size, color=(40, 145, 75))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class Stage7ValidationTests(unittest.TestCase):
    """Comprehensive Stage 7 integration, workflow, and security validation."""

    def setUp(self) -> None:
        clear_mongo_cache()
        clear_model_cache()
        clear_genai_client_cache()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmpdir.name)
        self.docs_dir = self.tmp_root / "kb" / "documents"
        (self.docs_dir / "06_crop_diseases").mkdir(parents=True, exist_ok=True)
        (self.docs_dir / "06_crop_diseases" / "tomato_blight_sample.txt").write_text(
            "[ILLUSTRATIVE SAMPLE] Tomato early blight spreads during damp mornings; "
            "drip irrigation and airflow reduce leaf wetness.",
            encoding="utf-8",
        )
        (self.docs_dir.parent / "metadata.json").write_text(
            json.dumps(
                {
                    "categories": {"06_crop_diseases": "Crop Diseases"},
                    "documents": {
                        "06_crop_diseases/tomato_blight_sample.txt": {
                            "title": "Illustrative Tomato Blight Guide",
                            "category": "Crop Diseases",
                            "source": "AgriGen Illustrative Sample",
                            "publication": "Sample Only",
                            "is_illustrative": True,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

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
        self.app.config["GEMINI_API_KEY"] = "test-stage7-key"
        self.app.config["MONGODB_URI"] = "mongodb://localhost:27017/agrigen_ai"
        self.app.config["MONGODB_DATABASE"] = "agrigen_ai"
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        clear_mongo_cache()
        clear_model_cache()
        clear_genai_client_cache()
        self._tmpdir.cleanup()

    def _create_saved_test_model(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        model, _ = build_mobilenetv2_model(num_classes=2, image_size=224, base_weights=None)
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

    @patch("services.gemini_service.genai.Client")
    @patch("database.mongo_client.MongoClient")
    def test_workflow_a_advisory_rag_gemini_persistence(
        self, mock_mongo_cls: MagicMock, mock_genai_cls: MagicMock
    ) -> None:
        fake_db = InMemoryDatabase("agrigen_ai")
        mock_mongo = MagicMock()
        mock_mongo.admin.command.return_value = {"ok": 1}
        mock_mongo.__getitem__.return_value = fake_db
        mock_mongo_cls.return_value = mock_mongo

        ok_resp = MagicMock()
        ok_resp.text = (
            "1. Understanding the Query\nGrounded in Illustrative Tomato Blight Guide.\n"
            "2. Recommended Farming Practice\nPrune lower leaves.\n"
            "3. Fertilizer Suggestions\nConsult soil lab.\n"
            "4. Irrigation Recommendations\nUse morning drip irrigation.\n"
            "5. Disease and Pest Prevention\nRotate crops.\n"
            "6. Additional Tips\nConsult local KVK."
        )
        mock_genai_cls.return_value.models.generate_content.return_value = ok_resp

        with patch(
            "services.rag_service.GeminiEmbeddingService",
            return_value=_WorkflowEmbeddings(),
        ):
            ingest_resp = self.client.post("/api/knowledge/ingest", json={})
            self.assertEqual(ingest_resp.status_code, 200)
            self.assertEqual(ingest_resp.get_json()["chunks_added"], 1)

            client_id = "stage7_client_a"
            chat_resp = self.client.post(
                "/api/advisory/chat",
                headers={"X-Client-ID": client_id},
                json={
                    "crop_name": "Tomato",
                    "soil_type": "Loamy",
                    "location": "Pune",
                    "season": "Rabi (Winter)",
                    "fertilizer_type": "Organic / Compost",
                    "irrigation_method": "Drip Irrigation",
                    "language": "English",
                    "user_query": "How do I prevent early blight with drip irrigation?",
                },
            )

        self.assertEqual(chat_resp.status_code, 200)
        chat_data = chat_resp.get_json()
        self.assertTrue(chat_data["persisted"])
        self.assertEqual(chat_data["rag"]["retrieval_status"], "grounded")
        self.assertEqual(chat_data["rag"]["retrieved_count"], 1)
        self.assertTrue(chat_data["rag"]["sources"][0]["is_illustrative"])
        session_id = chat_data["session_id"]

        hist_list = self.client.get("/api/history/advisory", headers={"X-Client-ID": client_id})
        self.assertEqual(hist_list.status_code, 200)
        self.assertEqual(len(hist_list.get_json()["sessions"]), 1)

        hist_detail = self.client.get(
            f"/api/history/advisory/{session_id}",
            headers={"X-Client-ID": client_id},
        )
        self.assertEqual(hist_detail.status_code, 200)
        msgs = hist_detail.get_json()["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[1]["rag"]["retrieval_status"], "grounded")
        self.assertEqual(
            msgs[1]["rag"]["sources"][0]["title"],
            "Illustrative Tomato Blight Guide",
        )

    @patch("services.gemini_service.genai.Client")
    @patch("database.mongo_client.MongoClient")
    def test_workflow_b_disease_cnn_gemini_fallback_and_persistence(
        self, mock_mongo_cls: MagicMock, mock_genai_cls: MagicMock
    ) -> None:
        fake_db = InMemoryDatabase("agrigen_ai")
        mock_mongo = MagicMock()
        mock_mongo.admin.command.return_value = {"ok": 1}
        mock_mongo.__getitem__.return_value = fake_db
        mock_mongo_cls.return_value = mock_mongo

        self._create_saved_test_model()

        # Simulate primary Gemini 503 -> fallback succeeds
        ok_guidance = MagicMock()
        ok_guidance.text = (
            "1. Disease Explanation\nGuidance via fallback.\n"
            "2. Symptoms\nSpots.\n"
            "3. Treatment Recommendations\nConsult expert.\n"
            "4. Prevention Methods\nAirflow.\n"
            "5. Additional Farming Guidance\nInspect weekly."
        )
        mock_genai_cls.return_value.models.generate_content.side_effect = [
            genai_errors.APIError(
                503, {"error": {"message": "Overloaded", "status": "UNAVAILABLE"}}
            ),
            ok_guidance,
        ]

        client_id = "stage7_client_b"
        pred_resp = self.client.post(
            "/api/disease/predict",
            headers={"X-Client-ID": client_id},
            data={"image": (BytesIO(_make_jpeg_bytes()), "leaf_scan.jpg"), "language": "English"},
            content_type="multipart/form-data",
        )
        self.assertEqual(pred_resp.status_code, 200)
        pdata = pred_resp.get_json()
        self.assertTrue(pdata["persisted"])
        self.assertEqual(pdata["guidance_status"], "ok")
        self.assertIn("Guidance via fallback", pdata["guidance"])

        hist_dis = self.client.get("/api/history/disease", headers={"X-Client-ID": client_id})
        self.assertEqual(hist_dis.status_code, 200)
        preds = hist_dis.get_json()["predictions"]
        self.assertEqual(len(preds), 1)
        self.assertEqual(preds[0]["image_filename"], "leaf_scan.jpg")
        self.assertFalse(any(isinstance(v, (bytes, bytearray)) for v in preds[0].values()))

    @patch("services.gemini_service.genai.Client")
    @patch("database.mongo_client.MongoClient")
    def test_workflow_c_mongodb_down_does_not_block_ai_or_cnn(
        self, mock_mongo_cls: MagicMock, mock_genai_cls: MagicMock
    ) -> None:
        mock_mongo = MagicMock()
        mock_mongo.admin.command.side_effect = ConnectionFailure("Mongo down")
        mock_mongo.__getitem__.side_effect = ConnectionFailure("Mongo down")
        mock_mongo_cls.return_value = mock_mongo

        ok_resp = MagicMock()
        ok_resp.text = "1. Understanding the Query\nResilient answer."
        mock_genai_cls.return_value.models.generate_content.return_value = ok_resp
        self._create_saved_test_model()

        db_stat = self.client.get("/api/database/status")
        self.assertEqual(db_stat.status_code, 200)
        self.assertFalse(db_stat.get_json()["connected"])

        adv_resp = self.client.post(
            "/api/advisory/chat",
            headers={"X-Client-ID": "stage7_client_c"},
            json={
                "crop_name": "Wheat",
                "soil_type": "Alluvial",
                "location": "Punjab",
                "season": "Rabi",
                "fertilizer_type": "NPK Balanced",
                "irrigation_method": "Canal",
                "language": "English",
                "user_query": "Best sowing time?",
            },
        )
        self.assertEqual(adv_resp.status_code, 200)
        self.assertFalse(adv_resp.get_json()["persisted"])
        self.assertIn("Resilient answer", adv_resp.get_json()["advice"])

        dis_resp = self.client.post(
            "/api/disease/predict",
            headers={"X-Client-ID": "stage7_client_c"},
            data={"image": (BytesIO(_make_jpeg_bytes()), "leaf.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(dis_resp.status_code, 200)
        self.assertFalse(dis_resp.get_json()["persisted"])
        self.assertIn("prediction", dis_resp.get_json())

    @patch("services.gemini_service.genai.Client")
    @patch("database.mongo_client.MongoClient")
    def test_security_no_secret_leak_and_upload_validation(
        self, mock_mongo_cls: MagicMock, mock_genai_cls: MagicMock
    ) -> None:
        gemini_secret = "SENTINEL_GEMINI_SECRET_999"
        mongo_secret = "SENTINEL_MONGO_PASS_888"
        self.app.config["GEMINI_API_KEY"] = gemini_secret
        self.app.config["MONGODB_URI"] = f"mongodb://admin:{mongo_secret}@mongo.internal:27017/agrigen"

        mock_mongo = MagicMock()
        mock_mongo.admin.command.side_effect = ConnectionFailure(f"auth failed for {mongo_secret}")
        mock_mongo_cls.return_value = mock_mongo

        mock_genai_cls.return_value.models.generate_content.side_effect = genai_errors.APIError(
            401, {"error": {"message": f"Bad key {gemini_secret}", "status": "UNAUTHENTICATED"}}
        )

        responses = [
            self.client.get("/api/health"),
            self.client.get("/api/database/status"),
            self.client.post(
                "/api/advisory/chat",
                json={
                    "crop_name": "Rice",
                    "soil_type": "Clay",
                    "location": "Assam",
                    "season": "Kharif",
                    "fertilizer_type": "Organic",
                    "irrigation_method": "Rainfed",
                    "language": "English",
                    "user_query": "Nursery care?",
                },
            ),
            self.client.post(
                "/api/disease/predict",
                data={"image": (BytesIO(b"not-an-image"), "bad.txt")},
                content_type="multipart/form-data",
            ),
        ]

        for resp in responses:
            text = resp.get_data(as_text=True)
            self.assertNotIn(gemini_secret, text)
            self.assertNotIn(mongo_secret, text)
            self.assertNotIn("mongo.internal", text)


if __name__ == "__main__":
    unittest.main()
