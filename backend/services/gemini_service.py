"""Google Gemini service for AgriGen AI agricultural advisory."""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

_PLACEHOLDER_KEYS = {
    "",
    "your-google-gemini-api-key",
    "your_google_gemini_api_key",
    "your-api-key",
}


class AdvisoryServiceError(Exception):
    """Base exception for Gemini advisory service errors."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class MissingApiKeyError(AdvisoryServiceError):
    """Raised when GEMINI_API_KEY is missing or still a placeholder."""

    def __init__(self) -> None:
        super().__init__(
            status_code=503,
            code="API_KEY_MISSING",
            message=(
                "Google Gemini API key is not configured on the server. "
                "Add GEMINI_API_KEY to backend/.env and restart the backend."
            ),
        )


class GeminiTimeoutError(AdvisoryServiceError):
    """Raised when a Gemini API request exceeds the configured timeout."""

    def __init__(self) -> None:
        super().__init__(
            status_code=504,
            code="GEMINI_TIMEOUT",
            message="The AI advisory request timed out. Please try again shortly.",
        )


class GeminiRateLimitError(AdvisoryServiceError):
    """Raised when Gemini API rate limits or quotas are exceeded."""

    def __init__(self) -> None:
        super().__init__(
            status_code=429,
            code="RATE_LIMITED",
            message=(
                "The AI advisory service is currently rate-limited. "
                "Please wait a moment before submitting another query."
            ),
        )


class GeminiUnavailableError(AdvisoryServiceError):
    """Raised when Gemini API is temporarily unreachable or unavailable."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            status_code=503,
            code="SERVICE_UNAVAILABLE",
            message=message
            or (
                "The AI advisory service is temporarily unavailable. "
                "Please try again later."
            ),
        )


class GeminiAuthError(AdvisoryServiceError):
    """Raised when Gemini rejects the configured API key."""

    def __init__(self) -> None:
        super().__init__(
            status_code=502,
            code="API_AUTH_FAILED",
            message=(
                "Google Gemini authentication failed. "
                "Please verify the server's GEMINI_API_KEY configuration."
            ),
        )


def is_api_key_configured(api_key: str | None) -> bool:
    """Return True when a non-empty, non-placeholder Gemini API key is present."""
    if not api_key:
        return False
    normalized = api_key.strip()
    return bool(normalized) and normalized.lower() not in _PLACEHOLDER_KEYS


_CLIENT_CACHE_LOCK = threading.Lock()
_CLIENT_CACHE: dict[tuple[str, int, int, int], Any] = {}


def clear_genai_client_cache() -> None:
    """Clear cached Google Gen AI client instances."""
    with _CLIENT_CACHE_LOCK:
        _CLIENT_CACHE.clear()


def build_http_options(
    *,
    per_attempt_timeout_seconds: float = 15.0,
    retry_attempts: int = 2,
) -> types.HttpOptions:
    """Construct bounded HttpOptions with finite per-attempt timeout and retries."""
    timeout_ms = max(1000, int(round(per_attempt_timeout_seconds * 1000)))
    attempts = max(1, min(3, int(retry_attempts)))
    retry_opts = types.HttpRetryOptions(
        attempts=attempts,
        initial_delay=0.8,
        max_delay=3.0,
        exp_base=2.0,
        http_status_codes=[408, 500, 502, 503, 504],
    )
    return types.HttpOptions(timeout=timeout_ms, retry_options=retry_opts)


def get_cached_genai_client(
    api_key: str,
    *,
    per_attempt_timeout_seconds: float = 15.0,
    retry_attempts: int = 2,
) -> Any:
    """Return a thread-safe cached genai.Client keyed by hashed key and HTTP settings."""
    normalized = api_key.strip()
    key_digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    timeout_ms = max(1000, int(round(per_attempt_timeout_seconds * 1000)))
    attempts = max(1, min(3, int(retry_attempts)))
    cache_key = (key_digest, timeout_ms, attempts, id(genai.Client))

    with _CLIENT_CACHE_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached

    http_options = build_http_options(
        per_attempt_timeout_seconds=per_attempt_timeout_seconds,
        retry_attempts=retry_attempts,
    )
    client = genai.Client(api_key=normalized, http_options=http_options)
    with _CLIENT_CACHE_LOCK:
        _CLIENT_CACHE[cache_key] = client
    return client


def is_transient_gemini_error(exc: AdvisoryServiceError) -> bool:
    """Return True only for transient 503/504 errors eligible for model fallback."""
    return isinstance(exc, (GeminiTimeoutError, GeminiUnavailableError))


def generate_content_with_fallback(
    *,
    api_key: str | None,
    primary_model: str,
    fallback_models: list[str] | tuple[str, ...] = (),
    contents: str,
    system_instruction: str,
    temperature: float = 0.35,
    total_timeout_seconds: float = 45.0,
    per_attempt_timeout_seconds: float = 15.0,
    retry_attempts: int = 2,
) -> tuple[str, str]:
    """Generate Gemini text with bounded retries, time budget, and transient fallback."""
    if not is_api_key_configured(api_key):
        raise MissingApiKeyError()

    ordered_models: list[str] = []
    for candidate in [primary_model, *fallback_models]:
        name = (candidate or "").strip()
        if name and name not in ordered_models:
            ordered_models.append(name)

    if not ordered_models:
        ordered_models = ["gemini-3.5-flash-lite"]

    deadline = time.monotonic() + max(5.0, float(total_timeout_seconds))
    last_transient_error: AdvisoryServiceError | None = None

    for idx, model_name in enumerate(ordered_models):
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            raise last_transient_error or GeminiTimeoutError()

        is_last = idx == len(ordered_models) - 1
        attempts_for_model = max(1, int(retry_attempts))
        # Ensure SDK retries on this model stay inside the remaining request budget
        per_call_timeout = min(
            float(per_attempt_timeout_seconds),
            max(1.0, remaining / attempts_for_model),
        )
        if per_call_timeout < 2.0:
            attempts_for_model = 1
            per_call_timeout = max(1.0, remaining)

        client = get_cached_genai_client(
            api_key,  # type: ignore[arg-type]
            per_attempt_timeout_seconds=per_call_timeout,
            retry_attempts=attempts_for_model,
        )

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            text: Any = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise GeminiUnavailableError(
                    "The AI service returned an empty response. Please try again."
                )
            return text.strip(), model_name
        except genai_errors.APIError as exc:
            mapped = _map_api_error(exc)
            if not is_transient_gemini_error(mapped) or is_last:
                raise mapped from exc
            last_transient_error = mapped
        except AdvisoryServiceError as exc:
            if not is_transient_gemini_error(exc) or is_last:
                raise
            last_transient_error = exc
        except Exception as exc:
            if _is_timeout_exception(exc):
                mapped_exc: AdvisoryServiceError = GeminiTimeoutError()
            elif _is_connection_exception(exc):
                mapped_exc = GeminiUnavailableError()
            else:
                raise AdvisoryServiceError(
                    status_code=502,
                    code="GEMINI_REQUEST_FAILED",
                    message="An unexpected error occurred while contacting the AI service.",
                ) from exc

            if is_last:
                raise mapped_exc from exc
            last_transient_error = mapped_exc

    raise last_transient_error or GeminiUnavailableError()


def build_advisory_prompts(
    payload: dict[str, str],
    history: list[dict[str, str]] | None = None,
    retrieved_sources: list[dict[str, Any]] | None = None,
    retrieval_status: str = "knowledge_base_empty",
) -> tuple[str, str]:
    """Build system instructions and RAG-grounded user prompt for Gemini."""
    language = payload["language"]

    if retrieved_sources:
        rag_instruction = (
            "KNOWLEDGE BASE GROUNDING RULES:\n"
            "- Use the retrieved agricultural knowledge context provided below as your primary grounding.\n"
            "- Cite the relevant retrieved source titles inline where used.\n"
            "- If any retrieved document is marked [ILLUSTRATIVE SAMPLE], note that it is an illustrative sample rather than an authoritative regional manual.\n"
            "- Do NOT fabricate citations, publication names, or unsupported details beyond the retrieved context and verified general agronomic principles.\n"
        )
    else:
        rag_instruction = (
            "KNOWLEDGE BASE STATUS NOTICE:\n"
            "- No sufficiently relevant documents were retrieved from the local agricultural knowledge base "
            f"(status: {retrieval_status}).\n"
            "- Explicitly inform the user that the local knowledge base lacks sufficient supporting information for this specific query.\n"
            "- Do NOT fabricate sources or claim that the answer is backed by verified knowledge base documents.\n"
        )

    system_instruction = (
        "You are AgriGen AI, an intelligent agricultural advisory and crop "
        "information assistant designed for farmers, students, and researchers.\n\n"
        f"LANGUAGE REQUIREMENT:\n"
        f"- Write the entire response in {language}.\n\n"
        "REQUIRED RESPONSE STRUCTURE:\n"
        "Organize your response clearly using these 6 numbered sections "
        "(localize the headings naturally when responding in a language other than English):\n"
        "1. Understanding the Query\n"
        "2. Recommended Farming Practice\n"
        "3. Fertilizer Suggestions\n"
        "4. Irrigation Recommendations\n"
        "5. Disease and Pest Prevention\n"
        "6. Additional Tips\n\n"
        f"{rag_instruction}\n"
        "ACCURACY & SAFETY RULES:\n"
        "- Tailor recommendations strictly to the provided crop, soil, location, "
        "season, fertilizer type, irrigation method, and question.\n"
        "- Do NOT invent specific agricultural facts, numeric chemical/fertilizer "
        "dosages, or pesticide prescriptions.\n"
        "- When local regulations, soil test values, or reliable crop-specific "
        "data are unavailable or uncertain, explicitly state that uncertainty.\n"
        "- Encourage consulting local agricultural extension officers, soil testing "
        "labs, or certified agronomists before applying chemical inputs or making "
        "high-risk farm decisions."
    )

    context_block = ""
    if retrieved_sources:
        formatted_chunks = []
        for idx, src in enumerate(retrieved_sources, start=1):
            label = (
                "ILLUSTRATIVE SAMPLE (Non-Authoritative)"
                if src.get("is_illustrative")
                else "Reference Document"
            )
            formatted_chunks.append(
                f"[Source {idx}] Title: {src.get('title')} | "
                f"Category: {src.get('category')} | "
                f"Source: {src.get('source')} | "
                f"Type: {label} | "
                f"Cosine Similarity: {src.get('similarity_score')}\n"
                f"Excerpt:\n{src.get('content') or src.get('snippet', '')}"
            )
        context_block = (
            "Retrieved Agricultural Knowledge Base Context:\n"
            + "\n\n".join(formatted_chunks)
            + "\n\n"
        )
    else:
        context_block = (
            "Retrieved Agricultural Knowledge Base Context:\n"
            "None (no documents met the relevance threshold or the knowledge base is empty).\n\n"
        )

    history_block = ""
    if history:
        turns = []
        for item in history[-6:]:
            speaker = "Farmer/User" if item["role"] == "user" else "AgriGen AI"
            turns.append(f"{speaker}: {item['content']}")
        history_block = "Recent Conversation Context:\n" + "\n".join(turns) + "\n\n"

    user_prompt = (
        f"{context_block}"
        f"{history_block}"
        "Farm & Crop Context:\n"
        f"- Crop Name: {payload['crop_name']}\n"
        f"- Soil Type: {payload['soil_type']}\n"
        f"- Location: {payload['location']}\n"
        f"- Season: {payload['season']}\n"
        f"- Fertilizer Type: {payload['fertilizer_type']}\n"
        f"- Irrigation Method: {payload['irrigation_method']}\n"
        f"- Preferred Language: {language}\n\n"
        f"User Query:\n{payload['user_query']}"
    )

    return system_instruction, user_prompt


def _is_timeout_exception(exc: Exception) -> bool:
    """Detect timeout exceptions across stdlib and httpx transport errors."""
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    return "timeout" in name


def _is_connection_exception(exc: Exception) -> bool:
    """Detect network/connection exceptions without exposing internals."""
    if isinstance(exc, ConnectionError):
        return True
    name = type(exc).__name__.lower()
    return "connect" in name or "network" in name or "remoteprotocol" in name


def _map_api_error(exc: genai_errors.APIError) -> AdvisoryServiceError:
    """Map Google Gen AI SDK APIError into a safe AdvisoryServiceError."""
    code = getattr(exc, "code", None)
    text = f"{getattr(exc, 'status', '')} {getattr(exc, 'message', '')}".upper()

    if code in (408, 504) or "DEADLINE_EXCEEDED" in text or "TIMEOUT" in text:
        return GeminiTimeoutError()

    if code == 429 or "RESOURCE_EXHAUSTED" in text or "RATE" in text or "QUOTA" in text:
        return GeminiRateLimitError()

    if code in (401, 403) or "API_KEY_INVALID" in text or "PERMISSION_DENIED" in text:
        return GeminiAuthError()

    if code == 404 or "NOT_FOUND" in text:
        return AdvisoryServiceError(
            status_code=502,
            code="MODEL_NOT_FOUND",
            message=(
                "The configured Gemini model is unavailable. "
                "Update GEMINI_MODEL in backend/.env to a supported model such as gemini-3.5-flash-lite."
            ),
        )

    if code in (500, 502, 503) or "UNAVAILABLE" in text:
        return GeminiUnavailableError()

    return AdvisoryServiceError(
        status_code=502,
        code="GEMINI_API_ERROR",
        message="Unable to obtain a response from the Gemini AI service.",
    )


def generate_agricultural_advice(
    payload: dict[str, str],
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
    history: list[dict[str, str]] | None = None,
    retrieved_sources: list[dict[str, Any]] | None = None,
    retrieval_status: str = "knowledge_base_empty",
) -> str:
    """Generate structured agricultural advice with bounded retries and fallback."""
    if not is_api_key_configured(api_key):
        raise MissingApiKeyError()

    system_instruction, user_prompt = build_advisory_prompts(
        payload,
        history=history,
        retrieved_sources=retrieved_sources,
        retrieval_status=retrieval_status,
    )
    text, _ = generate_content_with_fallback(
        api_key=api_key,
        primary_model=model_name,
        fallback_models=fallback_models,
        contents=user_prompt,
        system_instruction=system_instruction,
        temperature=0.4,
        total_timeout_seconds=timeout_seconds,
        per_attempt_timeout_seconds=per_attempt_timeout_seconds,
        retry_attempts=retry_attempts,
    )
    return text
