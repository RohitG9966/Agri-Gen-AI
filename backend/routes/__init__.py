"""API route blueprint registration for AgriGen AI."""

from flask import Flask
from .advisory import advisory_bp
from .disease import disease_bp
from .health import health_bp
from .history import history_bp
from .knowledge import knowledge_bp


def register_routes(app: Flask) -> None:
    """Register all API blueprints with the Flask application."""
    app.register_blueprint(health_bp)
    app.register_blueprint(advisory_bp)
    app.register_blueprint(knowledge_bp)
    app.register_blueprint(disease_bp)
    app.register_blueprint(history_bp)
