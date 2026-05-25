import logging
import os

from flask import Flask, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from blueprints.transcribe import transcribe_bp
from utils.media import start_temp_sweeper

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("whisper-api")


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _rate_limit_key() -> str:
    """Prefer the API key (per-tenant) over IP (per-network)."""
    key = request.headers.get("X-API-Key")
    if key:
        return f"key:{key}"
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return f"key:{auth[7:].strip()}"
    return f"ip:{get_remote_address()}"


def _install_security_headers(app: Flask) -> None:
    @app.after_request
    def add_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )
        response.headers.setdefault("Cache-Control", "no-store")
        return response


def _install_error_handlers(app: Flask) -> None:
    @app.errorhandler(404)
    def _not_found(_e):
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(405)
    def _method_not_allowed(_e):
        return jsonify({"error": "method not allowed"}), 405

    @app.errorhandler(413)
    def _too_large(_e):
        return jsonify({"error": "payload too large"}), 413

    @app.errorhandler(429)
    def _rate_limited(e):
        retry = getattr(e, "retry_after", None)
        body = {"error": "rate limit exceeded"}
        if retry:
            body["retry_after"] = retry
        return jsonify(body), 429

    @app.errorhandler(Exception)
    def _uncaught(e):
        # Werkzeug HTTPExceptions already carry a code; let Flask handle them.
        code = getattr(e, "code", None)
        if isinstance(code, int) and 400 <= code < 600:
            return jsonify({"error": str(getattr(e, "description", "error")).lower()}), code
        logger.exception("Unhandled exception")
        return jsonify({"error": "internal server error"}), 500


def create_app() -> Flask:
    app = Flask(__name__)
    max_mb = int(os.environ.get("MAX_UPLOAD_MB", "2048"))
    app.config["MAX_CONTENT_LENGTH"] = max_mb * 1024 * 1024
    app.json.ensure_ascii = False

    default_limits = os.environ.get(
        "RATE_LIMIT_DEFAULT", "60 per minute;1000 per hour"
    ).split(";")
    storage_uri = os.environ.get("RATE_LIMIT_STORAGE_URI", "memory://")
    limiter = Limiter(
        key_func=_rate_limit_key,
        default_limits=[s.strip() for s in default_limits if s.strip()],
        storage_uri=storage_uri,
        strategy="fixed-window",
    )
    limiter.init_app(app)

    app.register_blueprint(transcribe_bp)

    # Stricter limit on the heavy transcription endpoints; exempt /health.
    transcription_limit = os.environ.get("RATE_LIMIT_TRANSCRIBE", "10 per minute")
    for view_name in (
        "transcribe.transcribe",
        "transcribe.transcribe_stream",
        "transcribe.transcribe_async",
    ):
        view = app.view_functions.get(view_name)
        if view is not None:
            limiter.limit(transcription_limit)(view)
    health_view = app.view_functions.get("transcribe.health")
    if health_view is not None:
        limiter.exempt(health_view)

    _install_security_headers(app)
    _install_error_handlers(app)

    if not os.environ.get("API_KEY", "").strip():
        logger.warning(
            "API_KEY env var is empty — protected endpoints will return 500. "
            "Set API_KEY before exposing the service."
        )

    if _env_bool("WHISPER_PRELOAD", False):
        from utils.transcription_backend import get_backend, get_backend_name
        try:
            get_backend()
        except Exception as e:
            logger.error(
                "Failed to preload %s backend: %s", get_backend_name(), e, exc_info=True
            )

    sweep_interval = int(os.environ.get("WHISPER_TEMP_SWEEP_INTERVAL_SEC", "900"))
    sweep_max_age = int(os.environ.get("WHISPER_TEMP_SWEEP_MAX_AGE_SEC", "3600"))
    start_temp_sweeper(interval_sec=sweep_interval, max_age_sec=sweep_max_age)

    return app


app = create_app()


if __name__ == "__main__":
    from waitress import serve

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    threads = int(os.environ.get("WAITRESS_THREADS", "4"))
    channel_timeout = int(os.environ.get("WAITRESS_CHANNEL_TIMEOUT", "3600"))

    logger.info(
        "Starting Waitress on %s:%d (threads=%d, channel_timeout=%ds)",
        host, port, threads, channel_timeout,
    )
    serve(app, host=host, port=port, threads=threads, channel_timeout=channel_timeout)
