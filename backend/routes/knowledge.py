"""Knowledge base ingestion, status, and semantic search routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from services.gemini_service import AdvisoryServiceError

knowledge_bp = Blueprint("knowledge", __name__, url_prefix="/api/knowledge")


@knowledge_bp.get("/status")
def knowledge_status():
    """Return knowledge base document count and FAISS index status."""
    from services.rag_service import get_knowledge_base_status

    docs_dir = current_app.config["KNOWLEDGE_BASE_DIR"]
    index_dir = current_app.config["FAISS_INDEX_PATH"]
    embedding_model = current_app.config.get(
        "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
    )
    api_key = current_app.config.get("GEMINI_API_KEY", "")

    status = get_knowledge_base_status(
        docs_dir=docs_dir,
        index_dir=index_dir,
        embedding_model=embedding_model,
        api_key=api_key,
    )
    return jsonify({"status": "ok", **status}), 200


@knowledge_bp.post("/ingest")
def knowledge_ingest():
    """Ingest agricultural documents into the FAISS vector database."""
    raw_data = request.get_json(silent=True)
    if request.data and raw_data is None:
        return (
            jsonify(
                {
                    "error": "Request body must be valid JSON.",
                    "code": "INVALID_JSON",
                }
            ),
            400,
        )

    payload = raw_data or {}
    if not isinstance(payload, dict):
        return (
            jsonify(
                {
                    "error": "Request body must be a JSON object.",
                    "code": "INVALID_JSON",
                }
            ),
            400,
        )

    target_paths = payload.get("paths")
    if target_paths is not None:
        if not isinstance(target_paths, list) or not target_paths:
            return (
                jsonify(
                    {
                        "error": "'paths' must be a non-empty list of relative file paths.",
                        "code": "VALIDATION_ERROR",
                    }
                ),
                400,
            )

    force_reindex = bool(payload.get("force_reindex", False))

    try:
        from services.rag_service import ingest_knowledge_base

        summary = ingest_knowledge_base(
            docs_dir=current_app.config["KNOWLEDGE_BASE_DIR"],
            index_dir=current_app.config["FAISS_INDEX_PATH"],
            api_key=current_app.config.get("GEMINI_API_KEY", ""),
            embedding_model=current_app.config.get(
                "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
            ),
            timeout_seconds=float(
                current_app.config.get("GEMINI_TIMEOUT_SECONDS", 45.0)
            ),
            chunk_size=int(current_app.config.get("RAG_CHUNK_SIZE", 800)),
            chunk_overlap=int(current_app.config.get("RAG_CHUNK_OVERLAP", 150)),
            target_paths=target_paths,
            force_reindex=force_reindex,
        )
    except ValueError as exc:
        return (
            jsonify(
                {
                    "error": str(exc),
                    "code": "VALIDATION_ERROR",
                }
            ),
            400,
        )
    except AdvisoryServiceError as exc:
        return jsonify({"error": exc.message, "code": exc.code}), exc.status_code
    except Exception:
        return (
            jsonify(
                {
                    "error": "An unexpected error occurred while ingesting documents.",
                    "code": "INTERNAL_ERROR",
                }
            ),
            500,
        )

    return jsonify({"status": "ok", **summary}), 200


@knowledge_bp.post("/search")
def knowledge_search():
    """Search indexed agricultural documents using cosine similarity."""
    raw_data = request.get_json(silent=True)
    if not isinstance(raw_data, dict):
        return (
            jsonify(
                {
                    "error": "Request body must be valid JSON.",
                    "code": "INVALID_JSON",
                }
            ),
            400,
        )

    query = raw_data.get("query")
    if not isinstance(query, str) or not query.strip():
        return (
            jsonify(
                {
                    "error": "Query must be a non-empty string.",
                    "code": "VALIDATION_ERROR",
                }
            ),
            400,
        )

    raw_top_k = raw_data.get("top_k", current_app.config.get("RAG_TOP_K", 4))
    raw_threshold = raw_data.get(
        "threshold", current_app.config.get("RAG_SIMILARITY_THRESHOLD", 0.55)
    )

    try:
        top_k = int(raw_top_k)
        if not 1 <= top_k <= 20:
            raise ValueError
    except (TypeError, ValueError):
        return (
            jsonify(
                {
                    "error": "'top_k' must be an integer between 1 and 20.",
                    "code": "VALIDATION_ERROR",
                }
            ),
            400,
        )

    try:
        threshold = float(raw_threshold)
        if not -1.0 <= threshold <= 1.0:
            raise ValueError
    except (TypeError, ValueError):
        return (
            jsonify(
                {
                    "error": "'threshold' must be a number between -1.0 and 1.0.",
                    "code": "VALIDATION_ERROR",
                }
            ),
            400,
        )

    try:
        from services.rag_service import search_knowledge_base

        result = search_knowledge_base(
            query=query.strip(),
            index_dir=current_app.config["FAISS_INDEX_PATH"],
            api_key=current_app.config.get("GEMINI_API_KEY", ""),
            embedding_model=current_app.config.get(
                "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
            ),
            timeout_seconds=float(
                current_app.config.get("GEMINI_TIMEOUT_SECONDS", 45.0)
            ),
            top_k=top_k,
            score_threshold=threshold,
        )
    except AdvisoryServiceError as exc:
        return jsonify({"error": exc.message, "code": exc.code}), exc.status_code
    except Exception:
        return (
            jsonify(
                {
                    "error": "An unexpected error occurred while searching the knowledge base.",
                    "code": "INTERNAL_ERROR",
                }
            ),
            500,
        )

    return jsonify({"status": "ok", "query": query.strip(), **result}), 200
