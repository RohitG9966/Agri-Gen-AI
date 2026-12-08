"""Google Gemini embedding service compatible with LangChain and FAISS."""

from __future__ import annotations

from typing import Any

import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langchain_core.embeddings import Embeddings

from services.gemini_service import (
    AdvisoryServiceError,
    MissingApiKeyError,
    _is_connection_exception,
    _is_timeout_exception,
    _map_api_error,
    is_api_key_configured,
)


def normalize_vector(values: list[float]) -> list[float]:
    """Normalize an embedding vector to unit L2 norm for cosine similarity."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise AdvisoryServiceError(
            status_code=502,
            code="INVALID_EMBEDDING",
            message="Received an empty embedding vector from the embedding service.",
        )
    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not np.isfinite(norm):
        raise AdvisoryServiceError(
            status_code=502,
            code="INVALID_EMBEDDING",
            message="Received a zero or non-finite embedding vector.",
        )
    return (arr / norm).tolist()


class GeminiEmbeddingService(Embeddings):
    """LangChain Embeddings wrapper backed by the Google Gen AI SDK."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model_name: str = "gemini-embedding-001",
        timeout_seconds: float = 45.0,
        batch_size: int = 32,
        client: Any = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name.strip() or "gemini-embedding-001"
        self.timeout_seconds = max(5.0, float(timeout_seconds))
        self.batch_size = max(1, int(batch_size))
        self._client = client
        self.dimension: int | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not is_api_key_configured(self.api_key):
            raise MissingApiKeyError()
        timeout_ms = max(1000, int(self.timeout_seconds * 1000))
        self._client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    def _embed_batch(
        self,
        texts: list[str],
        *,
        task_type: str,
    ) -> list[list[float]]:
        if not texts:
            return []

        client = self._get_client()
        try:
            response = client.models.embed_content(
                model=self.model_name,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
        except genai_errors.APIError as exc:
            raise _map_api_error(exc) from exc
        except Exception as exc:
            if _is_timeout_exception(exc):
                from services.gemini_service import GeminiTimeoutError

                raise GeminiTimeoutError() from exc
            if _is_connection_exception(exc):
                from services.gemini_service import GeminiUnavailableError

                raise GeminiUnavailableError() from exc
            raise AdvisoryServiceError(
                status_code=502,
                code="EMBEDDING_REQUEST_FAILED",
                message="An unexpected error occurred while generating embeddings.",
            ) from exc

        raw_embeddings = getattr(response, "embeddings", None)
        if not raw_embeddings or len(raw_embeddings) != len(texts):
            raise AdvisoryServiceError(
                status_code=502,
                code="INVALID_EMBEDDING_RESPONSE",
                message="Embedding response count did not match input texts.",
            )

        normalized_vectors: list[list[float]] = []
        for item in raw_embeddings:
            values = getattr(item, "values", None)
            if not values:
                raise AdvisoryServiceError(
                    status_code=502,
                    code="INVALID_EMBEDDING",
                    message="Embedding entry contained no vector values.",
                )
            unit_vec = normalize_vector(list(values))
            if self.dimension is None:
                self.dimension = len(unit_vec)
            elif len(unit_vec) != self.dimension:
                raise AdvisoryServiceError(
                    status_code=502,
                    code="EMBEDDING_DIMENSION_MISMATCH",
                    message=(
                        f"Inconsistent embedding dimension: expected {self.dimension}, "
                        f"got {len(unit_vec)}."
                    ),
                )
            normalized_vectors.append(unit_vec)

        return normalized_vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized document embeddings in batches."""
        if not texts:
            return []
        cleaned = [t.strip() for t in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(cleaned), self.batch_size):
            batch = cleaned[start : start + self.batch_size]
            vectors.extend(
                self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT")
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized query embedding compatible with document vectors."""
        stripped = (text or "").strip()
        if not stripped:
            raise ValueError("Query text for embedding cannot be empty.")
        vectors = self._embed_batch([stripped], task_type="RETRIEVAL_QUERY")
        return vectors[0]
