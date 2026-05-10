"""Media input helpers: download URLs to a temp file, safe cleanup."""
from __future__ import annotations

import ipaddress
import logging
import os
import socket
import tempfile
import time
import threading
import glob
import uuid
from typing import Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

DOWNLOAD_CONNECT_TIMEOUT = int(os.environ.get("WHISPER_DOWNLOAD_CONNECT_TIMEOUT", "15"))
DOWNLOAD_READ_TIMEOUT = int(os.environ.get("WHISPER_DOWNLOAD_TIMEOUT", "600"))
MAX_DOWNLOAD_SIZE = (
    int(os.environ.get("WHISPER_MAX_DOWNLOAD_SIZE_MB", "2048")) * 1024 * 1024
)
MAX_REDIRECTS = int(os.environ.get("WHISPER_MAX_REDIRECTS", "3"))

ALLOWED_SCHEMES = {"http", "https"}
TEMP_PREFIX = "whisper_"


class MediaURLRefused(ValueError):
    """Raised when a URL is rejected by the SSRF policy."""


def _resolve_addresses(hostname: str):
    infos = socket.getaddrinfo(hostname, None)
    return [ipaddress.ip_address(info[4][0]) for info in infos]


def _is_public_ip(ip: ipaddress._BaseAddress) -> bool:
    if ip.is_private or ip.is_loopback or ip.is_link_local:
        return False
    if ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return False
    # Block IPv4-mapped/IPv6 transition that point to private IPv4
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and not _is_public_ip(ip.ipv4_mapped):
            return False
        if ip.sixtofour is not None and not _is_public_ip(ip.sixtofour):
            return False
    return True


def _validate_url(url: str) -> str:
    """Reject non-public schemes and addresses (anti-SSRF)."""
    parsed = urlparse(url)
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise MediaURLRefused("URL scheme not allowed")
    if not parsed.hostname:
        raise MediaURLRefused("URL must include hostname")
    try:
        addresses = _resolve_addresses(parsed.hostname)
    except (socket.gaierror, ValueError):
        raise MediaURLRefused("cannot resolve URL hostname")
    if not addresses:
        raise MediaURLRefused("cannot resolve URL hostname")
    for ip in addresses:
        if not _is_public_ip(ip):
            raise MediaURLRefused("URL points to a non-public address")
    return url


def _safe_extension_from_url(url: str) -> str:
    """Return a whitelisted file extension derived from the URL path.

    Falls back to ``.bin`` when no recognized media extension is present.
    """
    allowed = {
        ".mp3", ".mp4", ".wav", ".flac", ".ogg", ".oga", ".opus",
        ".m4a", ".aac", ".webm", ".mkv", ".avi", ".mov", ".wma",
    }
    parsed = urlparse(url)
    ext = os.path.splitext(parsed.path)[1].lower()
    if ext in allowed:
        return ext
    return ".bin"


def _new_temp_path(suffix: str) -> str:
    fd, tmp_path = tempfile.mkstemp(
        suffix=suffix, prefix=f"{TEMP_PREFIX}{uuid.uuid4().hex}_"
    )
    os.close(fd)
    return tmp_path


def _request_once(url: str) -> requests.Response:
    return requests.get(
        url,
        stream=True,
        timeout=(DOWNLOAD_CONNECT_TIMEOUT, DOWNLOAD_READ_TIMEOUT),
        headers={"User-Agent": "whisper-transcription-api/1.0"},
        allow_redirects=False,
    )


def download_to_temp(url: str) -> str:
    """Stream `url` to a temp file and return its absolute path.

    Performs SSRF-safe URL validation, follows up to ``MAX_REDIRECTS`` hops,
    and re-validates each hop. Raises ``MediaURLRefused`` on policy
    violations and ``ValueError`` on size/transport failures.
    """
    logger.info("Downloading media (host=%s)", urlparse(url).hostname)
    current_url = _validate_url(url)
    tmp_path = _new_temp_path(_safe_extension_from_url(current_url))

    total = 0
    try:
        # Manual redirect handling so we re-validate each hop.
        for hop in range(MAX_REDIRECTS + 1):
            resp = _request_once(current_url)
            if resp.is_redirect or resp.is_permanent_redirect:
                next_url = resp.headers.get("Location")
                resp.close()
                if not next_url:
                    raise ValueError("redirect without Location header")
                current_url = _validate_url(next_url)
                continue
            with resp:
                if resp.status_code != 200:
                    # Do not echo upstream URL or status to the caller.
                    logger.warning(
                        "Download upstream returned %s for %s",
                        resp.status_code, urlparse(current_url).hostname,
                    )
                    raise ValueError("media download failed")
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > MAX_DOWNLOAD_SIZE:
                            raise ValueError("download exceeded max size")
                        f.write(chunk)
            logger.info("Downloaded %d bytes to %s", total, tmp_path)
            return tmp_path
        raise ValueError("too many redirects")
    except Exception:
        safe_remove(tmp_path)
        raise


def safe_remove(path: Optional[str]) -> None:
    if not path:
        return
    if not os.path.exists(path):
        return
    try:
        os.remove(path)
    except OSError as e:
        logger.warning("Failed to remove %s: %s", path, e)


# --- Orphan temp file sweeper ---------------------------------------------

_sweeper_thread: Optional[threading.Thread] = None
_sweeper_started = threading.Lock()


def _sweep_temp(max_age_sec: int = 3600) -> int:
    pattern = os.path.join(tempfile.gettempdir(), f"{TEMP_PREFIX}*")
    now = time.time()
    removed = 0
    for path in glob.glob(pattern):
        try:
            if now - os.path.getmtime(path) > max_age_sec:
                os.remove(path)
                removed += 1
        except OSError:
            pass
    if removed:
        logger.info("Temp sweeper removed %d orphan file(s)", removed)
    return removed


def start_temp_sweeper(interval_sec: int = 900, max_age_sec: int = 3600) -> None:
    """Start a daemon thread that prunes orphan whisper_* temp files.

    Idempotent: the second call is a no-op.
    """
    global _sweeper_thread
    with _sweeper_started:
        if _sweeper_thread is not None and _sweeper_thread.is_alive():
            return

        def loop() -> None:
            while True:
                try:
                    _sweep_temp(max_age_sec)
                except Exception:
                    logger.exception("temp sweeper iteration failed")
                time.sleep(interval_sec)

        _sweeper_thread = threading.Thread(
            target=loop, name="whisper-temp-sweeper", daemon=True
        )
        _sweeper_thread.start()
        logger.info(
            "Temp sweeper started (interval=%ds, max_age=%ds)",
            interval_sec, max_age_sec,
        )
