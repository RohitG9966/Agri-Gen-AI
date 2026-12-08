"""AgriGen AI Flask application entry point."""

from flask import Flask, jsonify
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from config import Config
from routes import register_routes


def create_app() -> Flask:
    """Create and configure the AgriGen AI Flask application."""
    app = Flask(__name__)
    app.config.from_object(Config)

    CORS(app, resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}})
    register_routes(app)

    @app.errorhandler(413)
    def handle_payload_too_large(_exc: HTTPException):
        max_mb = int(app.config.get("MAX_CONTENT_LENGTH_MB", 10))
        return (
            jsonify(
                {
                    "error": f"Uploaded payload exceeds the {max_mb} MB size limit.",
                    "code": "FILE_TOO_LARGE",
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_exc: HTTPException):
        return jsonify({"error": "Endpoint not found.", "code": "NOT_FOUND"}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_exc: HTTPException):
        return (
            jsonify(
                {
                    "error": "HTTP method not allowed for this endpoint.",
                    "code": "METHOD_NOT_ALLOWED",
                }
            ),
            405,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=app.config["HOST"],
        port=app.config["PORT"],
        debug=app.config["DEBUG"],
    )
