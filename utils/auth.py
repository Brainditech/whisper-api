"""API key authentication.

Reads the expected key from the API_KEY env var. Comparison uses
hmac.compare_digest to avoid timing attacks. If API_KEY is unset
the server refuses every protected request: there is no implicit
"open" mode.
"""
from __future__ import annotations

import functools
import hmac
import logging
import os
from typing import Callable

from flask import jsonify, request

logger = logging.getLogger(__name__)


def _expected_key() -> str:
    return os.environ.get("API_KEY", "").strip()


def _provided_key() -> str:
    header = request.headers.get("X-API-Key", "").strip()
    if header:
        return header
    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_api_key(f: Callable) -> Callable:
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        expected = _expected_key()
        if not expected:
            logger.error("API_KEY env var is not set; refusing request")
            return jsonify({"error": "server misconfigured"}), 500
        provided = _provided_key()
        if not provided or not hmac.compare_digest(provided, expected):
            return jsonify({"error": "unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated
