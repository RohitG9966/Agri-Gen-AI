"""Stage 6 automated tests for MongoDB persistence, indexes, history APIs, and fallback."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image
from pymongo.errors import ConnectionFailure

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from database.mongo_client import (  # noqa: E402
    check_database_health,
    clear_mongo_cache,
    ensure_indexes,
    is_mongo_uri_configured,
)
from ml.dataset import parse_plantvillage_label  # noqa: E402
from ml.model import build_mobilenetv2_model  # noqa: E402
from services.disease_service import clear_model_cache  # noqa: E402
from services.gemini_service import clear_genai_client_cache  # noqa: E402


class _InMemoryCursor:
    def __init__(self, docs: list[dict]) -> None:
        self._docs = list(docs)

    def sort(self, field_or_list, direction: int = 1) -> "_InMemoryCursor":
        if isinstance(field_or_list, list):
            for field, dir_val in reversed(field_or_list):
                self._docs.sort(
                    key=lambda d, f=field: d.get(f)
                    if d.get(f) is not None
                    else datetime.min.replace(tzinfo=timezone.utc),
                    reverse=dir_val < 0,
                )
        else:
            reverse = direction < 0
            self._docs.sort(
                key=lambda d: d.get(field_or_list)
                if d.get(field_or_list) is not None
                else datetime.min.replace(tzinfo=timezone.utc),
                reverse=reverse,
            )
        return self

    def skip(self, count: int) -> "_InMemoryCursor":
        self._docs = self._docs[count:]
        return self

    def limit(self, count: int) -> "_InMemoryCursor":
        self._docs = self._docs[:count]
        return self

    def __iter__(self):
        return iter(self._docs)


class InMemoryCollection:
    """Minimal in-memory PyMongo collection mock for Stage 6 tests."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.docs: list[dict] = []
        self.indexes: dict[str, dict] = {}

    def create_index(self, keys, **kwargs):
        idx_name = kwargs.get("name") or "_".join(f"{k}_{d}" for k, d in keys)
        self.indexes[idx_name] = {"keys": list(keys), "unique": bool(kwargs.get("unique", False))}
        return idx_name

    def _matches(self, doc: dict, query: dict) -> bool:
        return all(doc.get(k) == v for k, v in query.items())

    def _apply_projection(self, doc: dict, projection: dict | None) -> dict:
        copied = copy.deepcopy(doc)
        if not projection:
            return copied
        include_keys = {k for k, v in projection.items() if v and k != "_id"}
        exclude_keys = {k for k, v in projection.items() if not v}
        if include_keys:
            return {k: copied[k] for k in include_keys if k in copied}
        for k in exclude_keys:
            copied.pop(k, None)
        return copied

    def insert_one(self, doc: dict):
        self.docs.append(copy.deepcopy(doc))
        return MagicMock(inserted_id="mock_id")

    def insert_many(self, docs: list[dict]):
        for d in docs:
            self.docs.append(copy.deepcopy(d))
        return MagicMock(inserted_ids=["mock_id"] * len(docs))

    def update_one(self, query: dict, update: dict, upsert: bool = False):
        target = next((d for d in self.docs if self._matches(d, query)), None)
        if target is None:
            if not upsert:
                return MagicMock(matched_count=0, modified_count=0)
            target = dict(query)
            for k, v in update.get("$setOnInsert", {}).items():
                target[k] = copy.deepcopy(v)
            self.docs.append(target)

        for k, v in update.get("$set", {}).items():
            target[k] = copy.deepcopy(v)
        for k, delta in update.get("$inc", {}).items():
            target[k] = int(target.get(k, 0)) + int(delta)
        return MagicMock(matched_count=1, modified_count=1)

    def find_one(self, query: dict, projection: dict | None = None):
        for doc in self.docs:
            if self._matches(doc, query):
                return self._apply_projection(doc, projection)
        return None

    def find(self, query: dict, projection: dict | None = None) -> _InMemoryCursor:
        matched = [
            self._apply_projection(doc, projection)
            for doc in self.docs
            if self._matches(doc, query)
        ]
        return _InMemoryCursor(matched)

    def count_documents(self, query: dict) -> int:
        return sum(1 for doc in self.docs if self._matches(doc, query))


class InMemoryDatabase:
    """Minimal in-memory PyMongo Database mock."""

    def __init__(self, name: str = "agrigen_ai") -> None:
        self.name = name
        self._cols: dict[str, InMemoryCollection] = {}

    def __getitem__(self, name: str) -> InMemoryCollection:
        if name not in self._cols:
            self._cols[name] = InMemoryCollection(name)
        return self._cols[name]

    def list_collection_names(self) -> list[str]:
        return sorted(self._cols.keys())


def _make_jpeg() -> bytes:
    img = Image.new("RGB", (224, 224), color=(34, 139, 34))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class Stage6MongoPersistenceTests(unittest.TestCase):
    """Test MongoDB connection pooling, indexes, CRUD, isolation, and fallback."""

    def setUp(self) -> None:
        clear_mongo_cache()
        clear_model_cache()
        clear_genai_client_cache()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmpdir.name)
        self.index_dir = self.tmp_root / "faiss_index"
        self.model_path = self.tmp_root / "models" / "crop_disease_mobilenetv2.keras"
        self.classes_path = self.tmp_root / "models" / "class_indices.json"
        self.eval_path = self.tmp_root / "models" / "evaluation_report.json"

        self.app = create_app()
        self.app.config["TESTING"] = True
        self.app.config["FAISS_INDEX_PATH"] = str(self.index_dir)
        self.app.config["ML_MODEL_PATH"] = str(self.model_path)
        self.app.config["ML_CLASS_INDICES_PATH"] = str(self.classes_path)
        self.app.config["ML_EVALUATION_REPORT_PATH"] = str(self.eval_path)
        self.app.config["MONGODB_URI"] = "mongodb://user:secretpass@localhost:27017/agrigen_ai"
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

    def test_mongo_uri_detection_and_credential_redaction(self) -> None:
        self.assertFalse(is_mongo_uri_configured(""))
        self.assertFalse(is_mongo_uri_configured("your-mongodb-uri"))
        self.assertTrue(is_mongo_uri_configured("mongodb://localhost:27017/agrigen_ai"))

        status_missing = check_database_health(uri="", database_name="agrigen_ai")
        self.assertFalse(status_missing["connected"])
        self.assertEqual(status_missing["status"], "not_configured")

        with patch("database.mongo_client.MongoClient") as mock_mongo_cls:
            mock_client = MagicMock()
            mock_client.admin.command.side_effect = ConnectionFailure("down")
            mock_mongo_cls.return_value = mock_client

            status_down = check_database_health(
                uri="mongodb://admin:supersecret@db.example.com:27017/agrigen_ai",
                database_name="agrigen_ai",
            )
            self.assertFalse(status_down["connected"])
            self.assertEqual(status_down["status"], "unavailable")
            self.assertNotIn("supersecret", str(status_down))
            self.assertNotIn("db.example.com", str(status_down))

    def test_ensure_indexes_creates_all_three_collections_and_indexes(self) -> None:
        fake_db = InMemoryDatabase("agrigen_ai")
        ensure_indexes(fake_db)

        self.assertEqual(
            fake_db.list_collection_names(),
            ["advisory_messages", "advisory_sessions", "disease_predictions"],
        )
        self.assertIn("uniq_session_id", fake_db["advisory_sessions"].indexes)
        self.assertTrue(fake_db["advisory_sessions"].indexes["uniq_session_id"]["unique"])
        self.assertIn("idx_sessions_client_updated", fake_db["advisory_sessions"].indexes)
        self.assertIn("uniq_message_id", fake_db["advisory_messages"].indexes)
        self.assertIn("idx_messages_session_seq_created", fake_db["advisory_messages"].indexes)
        self.assertIn("uniq_prediction_id", fake_db["disease_predictions"].indexes)
        self.assertIn("idx_predictions_client_created", fake_db["disease_predictions"].indexes)

    @patch("database.mongo_client.MongoClient")
    def test_database_status_connected_via_mocked_mongo(self, mock_mongo_cls: MagicMock) -> None:
        fake_db = InMemoryDatabase("agrigen_ai")
        mock_client = MagicMock()
        mock_client.admin.command.return_value = {"ok": 1}
        mock_client.__getitem__.return_value = fake_db
        mock_mongo_cls.return_value = mock_client

        resp = self.client.get("/api/database/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["connected"])
        self.assertEqual(data["status"], "connected")
        self.assertEqual(data["database"], "agrigen_ai")
        self.assertIn("advisory_sessions", data["collections"])
        self.assertNotIn("secretpass", str(data))

    @patch("services.gemini_service.genai.Client")
    @patch("database.mongo_client.MongoClient")
    def test_advisory_and_disease_persistence_and_history_isolation(
        self, mock_mongo_cls: MagicMock, mock_genai_cls: MagicMock
    ) -> None:
        fake_db = InMemoryDatabase("agrigen_ai")
        mock_client = MagicMock()
        mock_client.admin.command.return_value = {"ok": 1}
        mock_client.__getitem__.return_value = fake_db
        mock_mongo_cls.return_value = mock_client

        self.app.config["GEMINI_API_KEY"] = "test-key"
        mock_resp = MagicMock()
        mock_resp.text = "1. Understanding the Query\nGrounded response."
        mock_genai_cls.return_value.models.generate_content.return_value = mock_resp

        self._create_saved_test_model()

        client_a = "client_alpha_1234"
        client_b = "client_bravo_5678"

        # 1. Advisory turn 1 for Client A
        adv1 = self.client.post(
            "/api/advisory/chat",
            headers={"X-Client-ID": client_a},
            json={
                "crop_name": "Tomato",
                "soil_type": "Loamy",
                "location": "Pune",
                "season": "Rabi (Winter)",
                "fertilizer_type": "Organic / Compost",
                "irrigation_method": "Drip Irrigation",
                "language": "English",
                "user_query": "How do I prevent early blight?",
            },
        )
        self.assertEqual(adv1.status_code, 200)
        adv1_data = adv1.get_json()
        self.assertTrue(adv1_data["persisted"])
        session_id = adv1_data["session_id"]

        # 2. Advisory turn 2 appending to the same session for Client A
        adv2 = self.client.post(
            "/api/advisory/chat",
            headers={"X-Client-ID": client_a},
            json={
                "crop_name": "Tomato",
                "soil_type": "Loamy",
                "location": "Pune",
                "season": "Rabi (Winter)",
                "fertilizer_type": "Organic / Compost",
                "irrigation_method": "Drip Irrigation",
                "language": "English",
                "user_query": "What spacing helps airflow?",
                "session_id": session_id,
            },
        )
        self.assertEqual(adv2.status_code, 200)
        self.assertEqual(adv2.get_json()["session_id"], session_id)

        # 3. Disease prediction for Client A (must not store binary image)
        jpeg_bytes = _make_jpeg()
        dis_resp = self.client.post(
            "/api/disease/predict",
            headers={"X-Client-ID": client_a},
            data={"image": (BytesIO(jpeg_bytes), "tomato_sample.jpg"), "language": "English"},
            content_type="multipart/form-data",
        )
        self.assertEqual(dis_resp.status_code, 200)
        dis_data = dis_resp.get_json()
        self.assertTrue(dis_data["persisted"])
        self.assertTrue(dis_data["prediction_id"])

        stored_pred = fake_db["disease_predictions"].docs[0]
        self.assertEqual(stored_pred["image_filename"], "tomato_sample.jpg")
        self.assertNotIn("image_bytes", stored_pred)
        self.assertNotIn("image", stored_pred)
        self.assertFalse(any(isinstance(v, (bytes, bytearray)) for v in stored_pred.values()))

        # 4. Client A retrieves advisory history & session detail
        hist_adv = self.client.get(
            "/api/history/advisory", headers={"X-Client-ID": client_a}
        )
        self.assertEqual(hist_adv.status_code, 200)
        sessions = hist_adv.get_json()["sessions"]
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["message_count"], 4)

        hist_detail = self.client.get(
            f"/api/history/advisory/{session_id}",
            headers={"X-Client-ID": client_a},
        )
        self.assertEqual(hist_detail.status_code, 200)
        msgs = hist_detail.get_json()["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant"])
        self.assertIn("rag", msgs[1])

        # 5. Client A retrieves disease history
        hist_dis = self.client.get(
            "/api/history/disease", headers={"X-Client-ID": client_a}
        )
        self.assertEqual(hist_dis.status_code, 200)
        self.assertEqual(len(hist_dis.get_json()["predictions"]), 1)

        # 6. Client B CANNOT see or access Client A's history or session_id
        other_list = self.client.get(
            "/api/history/advisory", headers={"X-Client-ID": client_b}
        )
        self.assertEqual(other_list.status_code, 200)
        self.assertEqual(other_list.get_json()["sessions"], [])

        other_detail = self.client.get(
            f"/api/history/advisory/{session_id}",
            headers={"X-Client-ID": client_b},
        )
        self.assertEqual(other_detail.status_code, 404)
        self.assertEqual(other_detail.get_json()["code"], "SESSION_NOT_FOUND")

        # 7. Validation checks for missing/invalid X-Client-ID and invalid session_id
        missing_cid = self.client.get("/api/history/advisory")
        self.assertEqual(missing_cid.status_code, 400)
        self.assertEqual(missing_cid.get_json()["code"], "CLIENT_ID_REQUIRED")

        bad_sid = self.client.get(
            "/api/history/advisory/bad$id", headers={"X-Client-ID": client_a}
        )
        self.assertEqual(bad_sid.status_code, 400)
        self.assertEqual(bad_sid.get_json()["code"], "INVALID_SESSION_ID")

    @patch("services.gemini_service.genai.Client")
    def test_ai_and_cnn_keep_working_when_mongodb_unavailable(
        self, mock_genai_cls: MagicMock
    ) -> None:
        # Force MongoDB unconfigured / unavailable
        self.app.config["MONGODB_URI"] = ""
        self.app.config["GEMINI_API_KEY"] = "test-key"
        mock_resp = MagicMock()
        mock_resp.text = "1. Understanding the Query\nWorks offline from DB."
        mock_genai_cls.return_value.models.generate_content.return_value = mock_resp
        self._create_saved_test_model()

        # History endpoints safely report 503 DATABASE_UNAVAILABLE
        hist = self.client.get(
            "/api/history/advisory", headers={"X-Client-ID": "client_alpha_1234"}
        )
        self.assertEqual(hist.status_code, 503)
        self.assertEqual(hist.get_json()["code"], "DATABASE_UNAVAILABLE")

        # Advisory still succeeds (200) with persisted=False
        adv = self.client.post(
            "/api/advisory/chat",
            headers={"X-Client-ID": "client_alpha_1234"},
            json={
                "crop_name": "Wheat",
                "soil_type": "Alluvial",
                "location": "Punjab",
                "season": "Rabi",
                "fertilizer_type": "NPK Balanced",
                "irrigation_method": "Canal",
                "language": "English",
                "user_query": "Best irrigation schedule?",
            },
        )
        self.assertEqual(adv.status_code, 200)
        self.assertFalse(adv.get_json()["persisted"])
        self.assertIn("Works offline from DB", adv.get_json()["advice"])

        # Disease CNN prediction still succeeds (200) with persisted=False
        dis = self.client.post(
            "/api/disease/predict",
            headers={"X-Client-ID": "client_alpha_1234"},
            data={"image": (BytesIO(_make_jpeg()), "leaf.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(dis.status_code, 200)
        self.assertFalse(dis.get_json()["persisted"])
        self.assertIn("prediction", dis.get_json())


if __name__ == "__main__":
    unittest.main()
