"""Health-check route blueprint for AgriGen AI."""

from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify

from database.mongo_client import is_mongo_uri_configured

health_bp = Blueprint("health", __name__, url_prefix="/api")


@health_bp.get("/health")
def health_check():
    """Return service liveness status for monitoring and frontend checks."""
    db_configured = is_mongo_uri_configured(
        current_app.config.get("MONGODB_URI", "")
    )
    return jsonify(
        {
            "status": "ok",
            "service": "AgriGen AI Backend",
            "version": "0.6.0",
            "stage": 6,
            "modules": {
                "advisory": "active",
                "knowledge_rag": "active",
                "disease_detection": "active",
                "database": "configured" if db_configured else "not_configured",
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    ), 200
