"""Retrieval-Augmented Generation (RAG) orchestration for AgriGen AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from services.document_loader import discover_document_files, load_documents
from services.embedding_service import GeminiEmbeddingService
from services.gemini_service import (
    GeminiTimeoutError,
    GeminiUnavailableError,
    MissingApiKeyError,
    generate_agricultural_advice,
    is_api_key_configured,
)
from services.text_splitter import split_documents
from services.vector_store import AgrigenVectorStore


def build_retrieval_query(payload: dict[str, str]) -> str:
    """Build a semantic search query combining crop context and user question."""
    parts = [
        f"Crop: {payload['crop_name']}",
        f"Soil: {payload['soil_type']}",
        f"Season: {payload['season']}",
        f"Location: {payload['location']}",
        f"Fertilizer: {payload['fertilizer_type']}",
        f"Irrigation: {payload['irrigation_method']}",
        f"Question: {payload['user_query']}",
    ]
    return " | ".join(parts)


def _public_source_entry(item: dict[str, Any]) -> dict[str, Any]:
    """Strip full chunk body when returning source summaries to the frontend."""
    return {
        "title": item.get("title"),
        "category": item.get("category"),
        "source": item.get("source"),
        "publication": item.get("publication"),
        "year": item.get("year"),
        "is_illustrative": bool(item.get("is_illustrative", False)),
        "relative_path": item.get("relative_path"),
        "page": item.get("page", 1),
        "chunk_index": item.get("chunk_index", 0),
        "similarity_score": item.get("similarity_score"),
        "snippet": item.get("snippet", ""),
    }


def create_vector_store(
    *,
    api_key: str | None,
    embedding_model: str,
    index_dir: str | Path,
    timeout_seconds: float = 45.0,
) -> AgrigenVectorStore:
    """Instantiate a Gemini-backed AgrigenVectorStore."""
    embedding_service = GeminiEmbeddingService(
        api_key=api_key,
        model_name=embedding_model,
        timeout_seconds=timeout_seconds,
    )
    return AgrigenVectorStore(
        index_dir=index_dir,
        embedding_service=embedding_service,
        embedding_model_name=embedding_model,
    )


def ingest_knowledge_base(
    *,
    docs_dir: str | Path,
    index_dir: str | Path,
    api_key: str | None,
    embedding_model: str = "gemini-embedding-001",
    timeout_seconds: float = 45.0,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    target_paths: list[str] | None = None,
    force_reindex: bool = False,
    vector_store: AgrigenVectorStore | None = None,
) -> dict[str, Any]:
    """Load, clean, split, embed, and persist agricultural knowledge documents."""
    if vector_store is None and not is_api_key_configured(api_key):
        raise MissingApiKeyError()

    docs = load_documents(docs_dir, target_paths=target_paths)
    if not docs:
        return {
            "files_found": 0,
            "chunks_created": 0,
            "chunks_added": 0,
            "skipped_files": [],
            "total_chunks": 0,
            "total_documents": 0,
        }

    chunks = split_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    store = vector_store or create_vector_store(
        api_key=api_key,
        embedding_model=embedding_model,
        index_dir=index_dir,
        timeout_seconds=timeout_seconds,
    )
    summary = store.add_documents(chunks, force_reindex=force_reindex)
    unique_files = {doc.metadata.get("relative_path") for doc in docs}

    return {
        "files_found": len(unique_files),
        "chunks_created": len(chunks),
        **summary,
        "status": store.get_status(),
    }


def search_knowledge_base(
    *,
    query: str,
    index_dir: str | Path,
    api_key: str | None,
    embedding_model: str = "gemini-embedding-001",
    timeout_seconds: float = 45.0,
    top_k: int = 4,
    score_threshold: float = 0.55,
    vector_store: AgrigenVectorStore | None = None,
) -> dict[str, Any]:
    """Perform cosine-similarity semantic search over the FAISS knowledge base."""
    store = vector_store or create_vector_store(
        api_key=api_key,
        embedding_model=embedding_model,
        index_dir=index_dir,
        timeout_seconds=timeout_seconds,
    )

    if not store.exists_on_disk() and store._store is None:
        return {
            "retrieval_status": "knowledge_base_empty",
            "threshold": score_threshold,
            "results": [],
        }

    if vector_store is None and not is_api_key_configured(api_key):
        raise MissingApiKeyError()

    matches, retrieval_status = store.similarity_search(
        query,
        top_k=top_k,
        score_threshold=score_threshold,
    )
    return {
        "retrieval_status": retrieval_status,
        "threshold": score_threshold,
        "results": [_public_source_entry(item) for item in matches],
    }


def get_knowledge_base_status(
    *,
    docs_dir: str | Path,
    index_dir: str | Path,
    embedding_model: str = "gemini-embedding-001",
    api_key: str | None = None,
) -> dict[str, Any]:
    """Inspect source documents on disk and FAISS index persistence status."""
    source_files = discover_document_files(docs_dir)
    store = create_vector_store(
        api_key=api_key,
        embedding_model=embedding_model,
        index_dir=index_dir,
    )
    index_status = store.get_status()
    return {
        "documents_dir": str(Path(docs_dir).resolve()),
        "source_file_count": len(source_files),
        **index_status,
    }


def generate_rag_advisory(
    payload: dict[str, str],
    *,
    api_key: str | None,
    chat_model: str = "gemini-3.5-flash-lite",
    fallback_models: list[str] | tuple[str, ...] = (
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
    ),
    embedding_model: str = "gemini-embedding-001",
    index_dir: str | Path,
    timeout_seconds: float = 45.0,
    per_attempt_timeout_seconds: float = 15.0,
    retry_attempts: int = 2,
    top_k: int = 4,
    similarity_threshold: float = 0.55,
    history: list[dict[str, str]] | None = None,
    vector_store: AgrigenVectorStore | None = None,
) -> dict[str, Any]:
    """Retrieve relevant knowledge base context and generate a grounded Gemini answer."""
    if not is_api_key_configured(api_key):
        raise MissingApiKeyError()

    store = vector_store or create_vector_store(
        api_key=api_key,
        embedding_model=embedding_model,
        index_dir=index_dir,
        timeout_seconds=per_attempt_timeout_seconds,
    )

    retrieved_items: list[dict[str, Any]] = []
    retrieval_status = "knowledge_base_empty"

    if store._store is not None or store.exists_on_disk():
        search_query = build_retrieval_query(payload)
        try:
            retrieved_items, retrieval_status = store.similarity_search(
                search_query,
                top_k=top_k,
                score_threshold=similarity_threshold,
            )
        except (GeminiTimeoutError, GeminiUnavailableError, OSError):
            retrieved_items = []
            retrieval_status = "knowledge_base_unavailable"

    advice = generate_agricultural_advice(
        payload,
        api_key=api_key,
        model_name=chat_model,
        fallback_models=fallback_models,
        timeout_seconds=timeout_seconds,
        per_attempt_timeout_seconds=per_attempt_timeout_seconds,
        retry_attempts=retry_attempts,
        history=history,
        retrieved_sources=retrieved_items,
        retrieval_status=retrieval_status,
    )

    return {
        "advice": advice,
        "rag": {
            "retrieval_status": retrieval_status,
            "threshold": similarity_threshold,
            "retrieved_count": len(retrieved_items),
            "sources": [_public_source_entry(item) for item in retrieved_items],
        },
    }
