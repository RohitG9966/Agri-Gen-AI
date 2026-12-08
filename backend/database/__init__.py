"""MongoDB database package for AgriGen AI (Stage 6)."""

from .mongo_client import (
    check_database_health,
    clear_mongo_cache,
    ensure_indexes,
    get_database,
    get_mongo_client,
    is_mongo_uri_configured,
)
from .repositories import (
    get_advisory_session_with_messages,
    list_advisory_sessions,
    list_disease_predictions,
    save_advisory_turn,
    save_disease_prediction_record,
    validate_client_id,
    validate_session_id,
)

__all__ = [
    "check_database_health",
    "clear_mongo_cache",
    "ensure_indexes",
    "get_advisory_session_with_messages",
    "get_database",
    "get_mongo_client",
    "is_mongo_uri_configured",
    "list_advisory_sessions",
    "list_disease_predictions",
    "save_advisory_turn",
    "save_disease_prediction_record",
    "validate_client_id",
    "validate_session_id",
]
