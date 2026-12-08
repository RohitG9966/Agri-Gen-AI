"""Stage 3 automated tests for document processing, FAISS cosine RAG, and API routes."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google.genai import errors as genai_errors  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402

from app import create_app  # noqa: E402
from services.document_loader import clean_text, load_documents  # noqa: E402
from services.embedding_service import GeminiEmbeddingService  # noqa: E402
from services.gemini_service import (  # noqa: E402
    GeminiRateLimitError,
    MissingApiKeyError,
    build_advisory_prompts,
    is_api_key_configured,
)
from services.rag_service import generate_rag_advisory  # noqa: E402
from services.text_splitter import split_documents  # noqa: E402
from services.vector_store import AgrigenVectorStore  # noqa: E402


def _make_minimal_pdf(text: str) -> bytes:
    """Create a minimal single-page uncompressed PDF containing ASCII text."""
    safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    return bytes(body) + b"".join(xref) + trailer


class DeterministicKeywordEmbeddings(Embeddings):
    """Deterministic test embeddings mapping agricultural topics into orthogonal axes."""

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            1.0 if ("drip" in lowered or "irrigation" in lowered or "water" in lowered) else 0.05,
            1.0 if ("blight" in lowered or "fungal" in lowered or "disease" in lowered) else 0.05,
            1.0 if ("soil" in lowered or "compost" in lowered or "ph" in lowered) else 0.05,
            1.0 if ("harvest" in lowered or "storage" in lowered or "grain" in lowered) else 0.05,
        ]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class Stage3RAGTests(unittest.TestCase):
    """Automated tests for Stage 3 document processing, FAISS, and RAG endpoints."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self._tmpdir.name)
        self.docs_dir = self.tmp_root / "knowledge_base" / "documents"
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir = self.tmp_root / "data" / "faiss_index"

        self.app = create_app()
        self.app.config["TESTING"] = True
        self.app.config["KNOWLEDGE_BASE_DIR"] = str(self.docs_dir)
        self.app.config["FAISS_INDEX_PATH"] = str(self.index_dir)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_document_loader_cleans_text_and_loads_txt_md_pdf(self) -> None:
        self.assertEqual(clean_text("Hello   world\r\n\r\n\r\nNext\x00"), "Hello world\n\nNext")

        irr_dir = self.docs_dir / "05_irrigation_management"
        irr_dir.mkdir(parents=True, exist_ok=True)
        (irr_dir / "drip_guide.txt").write_text(
            "Drip irrigation   reduces evaporation.\n\n\nMorning watering helps.",
            encoding="utf-8",
        )
        (irr_dir / "notes.md").write_text(
            "# Soil Moisture\nCheck root zone moisture before irrigation.",
            encoding="utf-8",
        )
        (irr_dir / "sample.pdf").write_bytes(
            _make_minimal_pdf("Drip irrigation conserves water for tomato crops.")
        )

        loaded = load_documents(self.docs_dir)
        self.assertEqual(len(loaded), 3)
        file_types = {doc.metadata["file_type"] for doc in loaded}
        self.assertEqual(file_types, {"txt", "md", "pdf"})
        for doc in loaded:
            self.assertEqual(doc.metadata["category"], "Irrigation Management")
            self.assertTrue(doc.metadata["file_hash"])

        pdf_doc = next(d for d in loaded if d.metadata["file_type"] == "pdf")
        self.assertIn("Drip irrigation conserves water", pdf_doc.page_content)

    def test_document_loader_blocks_path_traversal(self) -> None:
        with self.assertRaises(ValueError):
            load_documents(self.docs_dir, target_paths=["../../secret.txt"])

    def test_text_splitter_preserves_metadata_and_chunk_ids(self) -> None:
        long_text = " ".join(["Crop rotation improves soil structure."] * 60)
        doc = Document(
            page_content=long_text,
            metadata={
                "title": "Rotation Guide",
                "category": "Farming Practices",
                "source": "Extension Manual",
                "file_hash": "abcdef1234567890",
                "page": 2,
            },
        )
        chunks = split_documents([doc], chunk_size=250, chunk_overlap=40)
        self.assertGreater(len(chunks), 2)
        for idx, chunk in enumerate(chunks):
            self.assertLessEqual(len(chunk.page_content), 250)
            self.assertEqual(chunk.metadata["title"], "Rotation Guide")
            self.assertEqual(chunk.metadata["category"], "Farming Practices")
            self.assertEqual(chunk.metadata["chunk_index"], idx)
            self.assertEqual(chunk.metadata["chunk_id"], f"abcdef123456_p2_c{idx}")

    def test_embedding_service_with_mocks_normalization_and_errors(self) -> None:
        svc_missing = GeminiEmbeddingService(api_key="")
        with self.assertRaises(MissingApiKeyError):
            svc_missing.embed_query("wheat")

        mock_client = MagicMock()
        mock_client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[3.0, 4.0]),
                SimpleNamespace(values=[0.0, 5.0]),
            ]
        )
        svc = GeminiEmbeddingService(api_key="test-key", client=mock_client)
        doc_vecs = svc.embed_documents(["doc one", "doc two"])
        self.assertEqual(len(doc_vecs), 2)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in doc_vecs[0])), 1.0, places=5)
        self.assertAlmostEqual(doc_vecs[0][0], 0.6, places=5)
        self.assertAlmostEqual(doc_vecs[0][1], 0.8, places=5)

        mock_client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[6.0, 8.0])]
        )
        q_vec = svc.embed_query("query text")
        self.assertEqual(len(q_vec), len(doc_vecs[0]))

        # Rate limit error mapping
        mock_client.models.embed_content.side_effect = genai_errors.APIError(
            429,
            {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )
        with self.assertRaises(GeminiRateLimitError):
            svc.embed_query("rate limited")

    def test_vector_store_cosine_similarity_persistence_and_incremental_add(self) -> None:
        embeddings = DeterministicKeywordEmbeddings()
        store = AgrigenVectorStore(
            index_dir=self.index_dir,
            embedding_service=embeddings,
            embedding_model_name="deterministic-test",
        )

        # Empty KB check
        empty_results, empty_status = store.similarity_search("drip irrigation")
        self.assertEqual(empty_results, [])
        self.assertEqual(empty_status, "knowledge_base_empty")

        chunk1 = Document(
            page_content="Drip irrigation keeps foliage dry and saves water.",
            metadata={
                "relative_path": "05_irrigation_management/drip.txt",
                "title": "Drip Guide",
                "category": "Irrigation Management",
                "source": "Test Source A",
                "file_hash": "hash_drip_1",
                "is_illustrative": True,
                "page": 1,
                "chunk_index": 0,
            },
        )
        chunk2 = Document(
            page_content="Soil pH and compost improve structure.",
            metadata={
                "relative_path": "03_soil_management/soil.txt",
                "title": "Soil Guide",
                "category": "Soil Management",
                "source": "Test Source B",
                "file_hash": "hash_soil_1",
                "is_illustrative": True,
                "page": 1,
                "chunk_index": 0,
            },
        )

        res1 = store.add_documents([chunk1])
        self.assertEqual(res1["chunks_added"], 1)
        self.assertTrue(store.exists_on_disk())

        # Incremental add without losing chunk1
        res2 = store.add_documents([chunk1, chunk2])
        self.assertEqual(res2["chunks_added"], 1)
        self.assertEqual(res2["total_chunks"], 2)
        self.assertIn("05_irrigation_management/drip.txt", res2["skipped_files"])

        # Reload fresh instance from disk
        reloaded = AgrigenVectorStore(
            index_dir=self.index_dir,
            embedding_service=embeddings,
            embedding_model_name="deterministic-test",
        )
        self.assertTrue(reloaded.load())
        self.assertEqual(reloaded.get_status()["total_chunks"], 2)

        # Exact cosine similarity verification
        matches, status = reloaded.similarity_search(
            "drip irrigation water", top_k=2, score_threshold=0.8
        )
        self.assertEqual(status, "grounded")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["title"], "Drip Guide")
        self.assertAlmostEqual(matches[0]["similarity_score"], 1.0, places=4)

        # High threshold filtering -> no_relevant_context
        none_matches, miss_status = reloaded.similarity_search(
            "grain harvest storage", top_k=2, score_threshold=0.95
        )
        self.assertEqual(none_matches, [])
        self.assertEqual(miss_status, "no_relevant_context")

    def test_rag_prompt_construction_grounded_and_missing(self) -> None:
        payload = {
            "crop_name": "Tomato",
            "soil_type": "Loamy",
            "location": "Pune",
            "season": "Rabi",
            "fertilizer_type": "Organic / Compost",
            "irrigation_method": "Drip Irrigation",
            "language": "English",
            "user_query": "How to prevent early blight?",
        }

        sys_grounded, user_grounded = build_advisory_prompts(
            payload,
            retrieved_sources=[
                {
                    "title": "Illustrative Disease Guide",
                    "category": "Crop Diseases",
                    "source": "Sample Source",
                    "is_illustrative": True,
                    "similarity_score": 0.91,
                    "content": "Avoid late-day overhead watering to reduce blight spread.",
                }
            ],
            retrieval_status="grounded",
        )
        self.assertIn("Cite the relevant retrieved source titles", sys_grounded)
        self.assertIn("Illustrative Disease Guide", user_grounded)
        self.assertIn("1. Understanding the Query", sys_grounded)

        sys_empty, user_empty = build_advisory_prompts(
            payload,
            retrieved_sources=[],
            retrieval_status="knowledge_base_empty",
        )
        self.assertIn("lacks sufficient supporting information", sys_empty)
        self.assertIn("None (no documents met the relevance threshold", user_empty)

    @patch("services.rag_service.generate_agricultural_advice")
    def test_rag_service_returns_sources_and_handles_empty_kb(
        self, mock_generate: MagicMock
    ) -> None:
        mock_generate.return_value = "1. Understanding the Query\nGrounded advice."
        embeddings = DeterministicKeywordEmbeddings()
        store = AgrigenVectorStore(
            index_dir=self.index_dir,
            embedding_service=embeddings,
        )

        payload = {
            "crop_name": "Tomato",
            "soil_type": "Loamy",
            "location": "Pune",
            "season": "Rabi",
            "fertilizer_type": "Organic / Compost",
            "irrigation_method": "Drip Irrigation",
            "language": "English",
            "user_query": "How to manage early blight?",
        }

        # Empty KB behavior
        res_empty = generate_rag_advisory(
            payload,
            api_key="test-key",
            index_dir=self.index_dir,
            vector_store=store,
        )
        self.assertEqual(res_empty["rag"]["retrieval_status"], "knowledge_base_empty")
        self.assertEqual(res_empty["rag"]["sources"], [])

        # Grounded KB behavior
        store.add_documents(
            [
                Document(
                    page_content="Early blight spreads in cool damp mornings; prune lower leaves.",
                    metadata={
                        "relative_path": "06_crop_diseases/blight.txt",
                        "title": "Blight Prevention Sample",
                        "category": "Crop Diseases",
                        "source": "AgriGen Illustrative Sample",
                        "publication": "Sample",
                        "is_illustrative": True,
                        "file_hash": "hash_blight",
                        "page": 1,
                        "chunk_index": 0,
                    },
                )
            ]
        )
        res_grounded = generate_rag_advisory(
            payload,
            api_key="test-key",
            index_dir=self.index_dir,
            similarity_threshold=0.5,
            vector_store=store,
        )
        self.assertEqual(res_grounded["rag"]["retrieval_status"], "grounded")
        self.assertEqual(res_grounded["rag"]["retrieved_count"], 1)
        self.assertEqual(
            res_grounded["rag"]["sources"][0]["title"], "Blight Prevention Sample"
        )

    def test_knowledge_routes_status_ingest_search_and_error_handling(self) -> None:
        # 1. Status when empty
        status_resp = self.client.get("/api/knowledge/status")
        self.assertEqual(status_resp.status_code, 200)
        status_data = status_resp.get_json()
        self.assertFalse(status_data["index_ready"])

        # 2. Search when KB empty
        search_empty = self.client.post(
            "/api/knowledge/search", json={"query": "tomato drip irrigation"}
        )
        self.assertEqual(search_empty.status_code, 200)
        self.assertEqual(
            search_empty.get_json()["retrieval_status"], "knowledge_base_empty"
        )

        # 3. Search validation errors
        bad_search = self.client.post("/api/knowledge/search", json={"query": "   "})
        self.assertEqual(bad_search.status_code, 400)

        # 4. Ingest missing API key check
        self.app.config["GEMINI_API_KEY"] = ""
        ingest_missing_key = self.client.post("/api/knowledge/ingest", json={})
        self.assertEqual(ingest_missing_key.status_code, 503)
        self.assertEqual(ingest_missing_key.get_json()["code"], "API_KEY_MISSING")

        # 5. Ingest and search with mocked GeminiEmbeddingService
        (self.docs_dir / "05_irrigation_management").mkdir(parents=True, exist_ok=True)
        (self.docs_dir / "05_irrigation_management" / "drip.txt").write_text(
            "Drip irrigation delivers water directly to tomato roots.",
            encoding="utf-8",
        )
        self.app.config["GEMINI_API_KEY"] = "test-key"

        with patch(
            "services.rag_service.GeminiEmbeddingService",
            return_value=DeterministicKeywordEmbeddings(),
        ):
            ingest_ok = self.client.post("/api/knowledge/ingest", json={})
            self.assertEqual(ingest_ok.status_code, 200)
            ingest_data = ingest_ok.get_json()
            self.assertEqual(ingest_data["files_found"], 1)
            self.assertEqual(ingest_data["chunks_added"], 1)

            search_ok = self.client.post(
                "/api/knowledge/search",
                json={"query": "drip irrigation", "top_k": 3, "threshold": 0.5},
            )
            self.assertEqual(search_ok.status_code, 200)
            search_data = search_ok.get_json()
            self.assertEqual(search_data["retrieval_status"], "grounded")
            self.assertEqual(len(search_data["results"]), 1)

            status_after = self.client.get("/api/knowledge/status")
            self.assertTrue(status_after.get_json()["index_ready"])

    def test_advisory_chat_preserves_compatibility_with_rag_metadata(self) -> None:
        self.app.config["GEMINI_API_KEY"] = "test-key"
        with patch(
            "services.rag_service.generate_agricultural_advice",
            return_value="1. Understanding the Query\nTest answer.",
        ):
            resp = self.client.post(
                "/api/advisory/chat",
                json={
                    "crop_name": "Wheat",
                    "soil_type": "Alluvial",
                    "location": "Punjab",
                    "season": "Rabi",
                    "fertilizer_type": "NPK Balanced",
                    "irrigation_method": "Canal / Tube Well",
                    "language": "English",
                    "user_query": "Best irrigation schedule?",
                },
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["language"], "English")
        self.assertIn("advice", data)
        self.assertIn("rag", data)
        self.assertEqual(data["rag"]["retrieval_status"], "knowledge_base_empty")

    def test_live_ingest_search_and_rag_advisory_if_api_key_configured(self) -> None:
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not is_api_key_configured(key):
            self.skipTest("No live GEMINI_API_KEY configured in environment.")

        # Copy 2 illustrative docs from real KB into temp docs_dir for isolated live test
        real_kb = BACKEND_DIR / "knowledge_base" / "documents"
        for rel in (
            "05_irrigation_management/irrigation_practices_illustrative.txt",
            "06_crop_diseases/disease_prevention_illustrative.txt",
        ):
            src = real_kb / rel
            dst = self.docs_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

        self.app.config["GEMINI_API_KEY"] = key
        ingest_resp = self.client.post("/api/knowledge/ingest", json={})
        self.assertEqual(ingest_resp.status_code, 200)
        self.assertEqual(ingest_resp.get_json()["files_found"], 2)

        chat_resp = self.client.post(
            "/api/advisory/chat",
            json={
                "crop_name": "Tomato",
                "soil_type": "Loamy",
                "location": "Pune, Maharashtra",
                "season": "Rabi (Winter)",
                "fertilizer_type": "Organic / Compost",
                "irrigation_method": "Drip Irrigation",
                "language": "English",
                "user_query": "How do drip irrigation and morning watering help prevent early blight?",
            },
        )
        self.assertEqual(chat_resp.status_code, 200)
        body = chat_resp.get_json()
        self.assertEqual(body["rag"]["retrieval_status"], "grounded")
        self.assertGreaterEqual(body["rag"]["retrieved_count"], 1)
        self.assertTrue(body["advice"])


if __name__ == "__main__":
    unittest.main()
