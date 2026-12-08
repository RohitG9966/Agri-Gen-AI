"""Stage 2 automated tests for health and Gemini agricultural advisory API."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google.genai import errors as genai_errors  # noqa: E402

from app import create_app  # noqa: E402
from services.gemini_service import (  # noqa: E402
    build_advisory_prompts,
    is_api_key_configured,
)


def valid_payload() -> dict[str, str]:
    """Return a complete, valid advisory payload."""
    return {
        "crop_name": "Wheat",
        "soil_type": "Alluvial",
        "location": "Punjab, India",
        "season": "Rabi (Winter)",
        "fertilizer_type": "NPK Balanced",
        "irrigation_method": "Canal / Tube Well",
        "language": "English",
        "user_query": "How should I manage early yellowing in seedlings?",
    }


class Stage2AdvisoryTests(unittest.TestCase):
    """Verify health endpoint, input validation, error mapping, and SDK wiring."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.app.config["FAISS_INDEX_PATH"] = str(
            Path(self._tmpdir.name) / "faiss_index"
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["service"], "AgriGen AI Backend")

    def test_advisory_rejects_non_json(self) -> None:
        resp = self.client.post("/api/advisory/chat", data="not json")
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertEqual(data["code"], "INVALID_JSON")

    def test_advisory_validates_required_fields(self) -> None:
        payload = valid_payload()
        payload["crop_name"] = "   "
        del payload["location"]

        resp = self.client.post("/api/advisory/chat", json=payload)
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertEqual(data["code"], "VALIDATION_ERROR")
        self.assertIn("crop_name", data["details"])
        self.assertIn("location", data["details"])

    def test_missing_or_placeholder_api_key_returns_503(self) -> None:
        for bad_key in ("", "   ", "your-google-gemini-api-key"):
            self.app.config["GEMINI_API_KEY"] = bad_key
            resp = self.client.post("/api/advisory/chat", json=valid_payload())
            self.assertEqual(resp.status_code, 503)
            data = resp.get_json()
            self.assertEqual(data["code"], "API_KEY_MISSING")
            self.assertNotIn("advice", data)

    def test_prompt_contains_all_required_sections_and_inputs(self) -> None:
        payload = valid_payload()
        payload["language"] = "Hindi"
        system_prompt, user_prompt = build_advisory_prompts(payload)

        self.assertIn("Hindi", system_prompt)
        for heading in (
            "1. Understanding the Query",
            "2. Recommended Farming Practice",
            "3. Fertilizer Suggestions",
            "4. Irrigation Recommendations",
            "5. Disease and Pest Prevention",
            "6. Additional Tips",
        ):
            self.assertIn(heading, system_prompt)

        for value in payload.values():
            self.assertIn(value, user_prompt)

    @patch("services.gemini_service.genai.Client")
    def test_timeout_maps_to_504(self, mock_client_cls: MagicMock) -> None:
        self.app.config["GEMINI_API_KEY"] = "test-configured-key"
        mock_client_cls.return_value.models.generate_content.side_effect = (
            TimeoutError("Request timed out")
        )

        resp = self.client.post("/api/advisory/chat", json=valid_payload())
        self.assertEqual(resp.status_code, 504)
        data = resp.get_json()
        self.assertEqual(data["code"], "GEMINI_TIMEOUT")
        self.assertNotIn("test-configured-key", str(data))

    @patch("services.gemini_service.genai.Client")
    def test_rate_limit_maps_to_429(self, mock_client_cls: MagicMock) -> None:
        self.app.config["GEMINI_API_KEY"] = "test-configured-key"
        mock_client_cls.return_value.models.generate_content.side_effect = (
            genai_errors.APIError(
                429,
                {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
            )
        )

        resp = self.client.post("/api/advisory/chat", json=valid_payload())
        self.assertEqual(resp.status_code, 429)
        self.assertEqual(resp.get_json()["code"], "RATE_LIMITED")

    @patch("services.gemini_service.genai.Client")
    def test_service_unavailable_maps_to_503(self, mock_client_cls: MagicMock) -> None:
        self.app.config["GEMINI_API_KEY"] = "test-configured-key"
        mock_client_cls.return_value.models.generate_content.side_effect = (
            genai_errors.APIError(
                503,
                {"error": {"message": "Service unavailable", "status": "UNAVAILABLE"}},
            )
        )

        resp = self.client.post("/api/advisory/chat", json=valid_payload())
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.get_json()["code"], "SERVICE_UNAVAILABLE")

    @patch("services.gemini_service.genai.Client")
    def test_successful_advisory_response_shape(self, mock_client_cls: MagicMock) -> None:
        self.app.config["GEMINI_API_KEY"] = "test-configured-key"
        mock_response = MagicMock()
        mock_response.text = "1. Understanding the Query\nTest structured response."
        mock_client_cls.return_value.models.generate_content.return_value = (
            mock_response
        )

        resp = self.client.post("/api/advisory/chat", json=valid_payload())
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["language"], "English")
        self.assertIn("Understanding the Query", data["advice"])

    def test_live_gemini_integration_if_key_configured(self) -> None:
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not is_api_key_configured(key):
            self.skipTest("No live GEMINI_API_KEY configured in environment.")

        resp = self.client.post("/api/advisory/chat", json=valid_payload())
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["advice"])


if __name__ == "__main__":
    unittest.main()
