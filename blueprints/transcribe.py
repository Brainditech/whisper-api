"""HTTP endpoints for transcription.

Routes
------
POST /transcribe          → synchronous JSON / text / srt / vtt response
POST /transcribe/stream   → NDJSON stream of segments as they're produced
POST /transcribe/async    → enqueue, returns {job_id}
GET  /jobs/<id>           → job status / result (supports response_format)
GET  /health              → liveness + model info
"""
from __future__ import annotations

import json as _json
import logging
import os
import re
import tempfile
import threading
import uuid
from typing import Any, Optional

from flask import Blueprint, Response, jsonify, request, stream_with_context

from utils.auth import require_api_key
from utils.formatters import to_plaintext, to_srt, to_vtt
from utils.jobs import JobQueue
from utils.media import MediaURLRefused, TEMP_PREFIX, download_to_temp, safe_remove
from utils.transcription_backend import (
    get_backend,
    get_backend_name,
    get_loaded_backend_or_none,
)
from utils.whisper_utils import TranscribeOptions

logger = logging.getLogger(__name__)

transcribe_bp = Blueprint("transcribe", __name__)

_BOOL_TRUE = {"1", "true", "yes", "on"}

# (mimetype, filename suffix) per response_format
_TEXTUAL_FORMATS = {
    "text": ("text/plain; charset=utf-8", "transcription.txt"),
    "srt": ("application/x-subrip; charset=utf-8", "transcription.srt"),
    "vtt": ("text/vtt; charset=utf-8", "transcription.vtt"),
}


def _textual_response(body: str, fmt: str) -> Response:
    mimetype, filename = _TEXTUAL_FORMATS[fmt]
    return Response(
        body,
        mimetype=mimetype,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


ALLOWED_MIME_PREFIXES = ("audio/", "video/")
# Octet-stream is allowed because faster-whisper feeds the file to ffmpeg,
# which sniffs the format itself; we still verify it is not a script/exe.
ALLOWED_EXTRA_MIME = {
    "application/octet-stream",
    "application/ogg",
    "application/x-matroska",
}

_job_queue: Optional[JobQueue] = None
_job_queue_lock = threading.Lock()

# Match the JobQueue's uuid4().hex output: exactly 32 lowercase hex chars.
_JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")


def get_job_queue() -> JobQueue:
    global _job_queue
    # Double-checked locking: serialise cold-start so concurrent first
    # requests cannot create two queues with two sets of worker threads.
    if _job_queue is None:
        with _job_queue_lock:
            if _job_queue is None:
                workers = int(os.environ.get("WHISPER_ASYNC_WORKERS", "1"))
                _job_queue = JobQueue(workers=workers)
    return _job_queue


# --- payload helpers -------------------------------------------------------

def _parse_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in _BOOL_TRUE


def _collect_payload() -> dict:
    """Merge form data, JSON body and query string into a single dict."""
    data: dict = {}
    if request.form:
        data.update(request.form.to_dict(flat=True))
    if request.is_json:
        body = request.get_json(silent=True) or {}
        if isinstance(body, dict):
            for k, v in body.items():
                if k != "file":
                    data[k] = v
    if request.args:
        for k, v in request.args.items():
            data.setdefault(k, v)
    return data


def _opt(payload: dict, key: str, default=None, cast=None):
    v = payload.get(key, default)
    if v is None or v == "":
        return default
    if cast is not None:
        try:
            return cast(v)
        except (TypeError, ValueError):
            return default
    return v


def _parse_options(payload: dict) -> TranscribeOptions:
    return TranscribeOptions(
        language=_opt(payload, "language"),
        task=_opt(payload, "task", "transcribe"),
        beam_size=_opt(payload, "beam_size", 5, int),
        temperature=_opt(payload, "temperature", 0.0, float),
        vad_filter=_parse_bool(payload.get("vad_filter"), True),
        vad_min_silence_ms=_opt(payload, "vad_min_silence_ms", 500, int),
        vad_speech_pad_ms=_opt(payload, "vad_speech_pad_ms", 100, int),
        word_timestamps=_parse_bool(payload.get("word_timestamps"), False),
        initial_prompt=_opt(payload, "initial_prompt"),
        condition_on_previous_text=_parse_bool(
            payload.get("condition_on_previous_text"), False
        ),
        no_speech_threshold=_opt(payload, "no_speech_threshold", 0.6, float),
        compression_ratio_threshold=_opt(
            payload, "compression_ratio_threshold", 2.4, float
        ),
        log_prob_threshold=_opt(payload, "log_prob_threshold", -1.0, float),
        batched=_parse_bool(
            payload.get("batched"),
            os.environ.get("WHISPER_BATCHED", "0").strip().lower() in _BOOL_TRUE,
        ),
        batch_size=_opt(payload, "batch_size", 8, int),
    )


def _validate_media_type(filepath: str) -> None:
    """Reject files that are clearly not audio/video.

    Best-effort: relies on libmagic when available, otherwise no-ops so the
    server never falsely 415s when the optional dep is missing.
    """
    try:
        import magic  # type: ignore
    except Exception:
        return
    try:
        m = magic.Magic(mime=True)
        mime = (m.from_file(filepath) or "").lower()
    except Exception:
        return
    if any(mime.startswith(p) for p in ALLOWED_MIME_PREFIXES):
        return
    if mime in ALLOWED_EXTRA_MIME:
        return
    logger.warning("Refused upload with MIME type %s", mime)
    raise UnsupportedMediaType("unsupported media type")


class UnsupportedMediaType(Exception):
    """Raised when the uploaded file is not audio/video."""


def _new_temp_path(suffix: str = ".bin") -> str:
    fd, tmp_filepath = tempfile.mkstemp(
        suffix=suffix, prefix=f"{TEMP_PREFIX}{uuid.uuid4().hex}_"
    )
    os.close(fd)
    return tmp_filepath


def _prepare_input_file(payload: dict) -> str:
    if "file" in request.files:
        f = request.files["file"]
        # Ignore the client-supplied filename: we generate our own UUID name
        # in the temp dir. Detect the real type via libmagic after save.
        tmp_filepath = _new_temp_path()
        f.save(tmp_filepath)
        try:
            _validate_media_type(tmp_filepath)
        except UnsupportedMediaType:
            safe_remove(tmp_filepath)
            raise
        logger.info("Saved upload to %s", tmp_filepath)
        return tmp_filepath

    url = payload.get("media_url") or payload.get("url")
    if url:
        return download_to_temp(url)

    raise ValueError("no file or media_url provided")


def _format_response(result: dict, fmt: str, metadata):
    fmt = (fmt or "json").lower()
    segments = result.get("segments", [])
    if fmt == "json":
        return jsonify(
            {
                # Backward-compat: older clients expect `transcription`.
                "transcription": result.get("text", ""),
                "text": result.get("text", ""),
                "segments": segments,
                "language": result.get("language"),
                "language_probability": result.get("language_probability"),
                "duration": result.get("duration"),
                "duration_after_vad": result.get("duration_after_vad"),
                "model": result.get("model"),
                "metadata": metadata,
            }
        )
    if fmt == "text":
        return _textual_response(to_plaintext(segments), "text")
    if fmt == "srt":
        return _textual_response(to_srt(segments), "srt")
    if fmt == "vtt":
        return _textual_response(to_vtt(segments), "vtt")
    return jsonify({"error": "unknown response_format"}), 400


# --- routes ----------------------------------------------------------------

@transcribe_bp.route("/transcribe", methods=["POST"])
@require_api_key
def transcribe():
    tmp_filepath = None
    try:
        payload = _collect_payload()
        metadata = payload.get("metadata")
        response_format = payload.get("response_format", "json")
        options = _parse_options(payload)
        tmp_filepath = _prepare_input_file(payload)

        logger.info(
            "Sync transcription start (lang=%s, vad=%s, cond_prev=%s, beam=%d, batched=%s)",
            options.language, options.vad_filter,
            options.condition_on_previous_text, options.beam_size, options.batched,
        )
        result = get_backend().transcribe(tmp_filepath, options)
        logger.info(
            "Sync transcription done: %d segments, duration=%s, lang=%s",
            len(result.get("segments", [])),
            result.get("duration"), result.get("language"),
        )
        return _format_response(result, response_format, metadata)

    except MediaURLRefused:
        return jsonify({"error": "media URL refused"}), 400
    except UnsupportedMediaType:
        return jsonify({"error": "unsupported media type"}), 415
    except ValueError as e:
        # Generic 400 for caller-side errors. Do not echo internals.
        logger.info("Sync transcription rejected: %s", e)
        return jsonify({"error": "bad request"}), 400
    except FileNotFoundError:
        return jsonify({"error": "input file not found"}), 404
    except Exception:
        logger.exception("Transcription failed")
        return jsonify({"error": "internal server error"}), 500
    finally:
        safe_remove(tmp_filepath)


@transcribe_bp.route("/transcribe/stream", methods=["POST"])
@require_api_key
def transcribe_stream():
    """Stream segments as NDJSON: one JSON object per line.

    The connection stays open for the whole transcription, but the
    client receives progress events as soon as each segment lands.
    """
    tmp_filepath = None
    try:
        payload = _collect_payload()
        options = _parse_options(payload)
        tmp_filepath = _prepare_input_file(payload)
    except MediaURLRefused:
        safe_remove(tmp_filepath)
        return jsonify({"error": "media URL refused"}), 400
    except UnsupportedMediaType:
        safe_remove(tmp_filepath)
        return jsonify({"error": "unsupported media type"}), 415
    except ValueError as e:
        safe_remove(tmp_filepath)
        logger.info("Stream prepare rejected: %s", e)
        return jsonify({"error": "bad request"}), 400
    except Exception:
        safe_remove(tmp_filepath)
        logger.exception("Failed to prepare streaming transcription")
        return jsonify({"error": "internal server error"}), 500

    service = get_backend()
    path = tmp_filepath

    def gen():
        try:
            total_duration: Optional[float] = None
            for seg in service.transcribe_iter(path, options):
                if total_duration is None and service.last_info:
                    total_duration = service.last_info.duration
                event = {
                    "type": "segment",
                    "id": seg.id,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "progress": (seg.end / total_duration) if total_duration else None,
                }
                yield _json.dumps(event, ensure_ascii=False) + "\n"
            info = service.last_info
            yield _json.dumps(
                {
                    "type": "done",
                    "language": info.language if info else None,
                    "language_probability": info.language_probability if info else None,
                    "duration": info.duration if info else None,
                },
                ensure_ascii=False,
            ) + "\n"
        except Exception:
            logger.exception("Streaming transcription failed")
            yield _json.dumps(
                {"type": "error", "error": "internal server error"},
                ensure_ascii=False,
            ) + "\n"
        finally:
            safe_remove(path)

    return Response(stream_with_context(gen()), mimetype="application/x-ndjson")


@transcribe_bp.route("/transcribe/async", methods=["POST"])
@require_api_key
def transcribe_async():
    """Enqueue a transcription and return a job id immediately.

    Useful for very long audios where keeping the HTTP connection open
    is impractical. Poll GET /jobs/<id> to retrieve the result.
    """
    tmp_filepath = None
    try:
        payload = _collect_payload()
        metadata = payload.get("metadata")
        options = _parse_options(payload)
        response_format = payload.get("response_format", "json")
        tmp_filepath = _prepare_input_file(payload)
    except MediaURLRefused:
        safe_remove(tmp_filepath)
        return jsonify({"error": "media URL refused"}), 400
    except UnsupportedMediaType:
        safe_remove(tmp_filepath)
        return jsonify({"error": "unsupported media type"}), 415
    except ValueError as e:
        safe_remove(tmp_filepath)
        logger.info("Async prepare rejected: %s", e)
        return jsonify({"error": "bad request"}), 400
    except Exception:
        safe_remove(tmp_filepath)
        logger.exception("Failed to prepare async job")
        return jsonify({"error": "internal server error"}), 500

    service = get_backend()
    path = tmp_filepath  # captured in closure; cleaned after run() exits

    def run(job):
        try:
            result = service.transcribe(path, options)
            job.duration_seconds = result.get("duration")
            job.progress_seconds = result.get("duration")
            return {
                "text": result.get("text"),
                "segments": result.get("segments"),
                "language": result.get("language"),
                "language_probability": result.get("language_probability"),
                "duration": result.get("duration"),
                "duration_after_vad": result.get("duration_after_vad"),
                "model": result.get("model"),
                "response_format": response_format,
            }
        finally:
            safe_remove(path)

    job = get_job_queue().submit(run, metadata=metadata)
    return jsonify({"job_id": job.id, "status": job.status}), 202


@transcribe_bp.route("/jobs/<job_id>", methods=["GET"])
@require_api_key
def job_status(job_id: str):
    if not _JOB_ID_RE.match(job_id):
        # Reject malformed ids before touching the queue. Same 404 as
        # a real miss so the endpoint stays a non-enumeration oracle.
        return jsonify({"error": "not found"}), 404
    job = get_job_queue().get(job_id)
    if not job:
        # Always 404 on miss; never reveal whether the id ever existed.
        return jsonify({"error": "not found"}), 404

    fmt = (request.args.get("response_format") or "json").lower()
    if (
        job.status == "done"
        and fmt != "json"
        and isinstance(job.result, dict)
        and "segments" in job.result
    ):
        segs = job.result["segments"]
        if fmt == "text":
            return _textual_response(to_plaintext(segs), "text")
        if fmt == "srt":
            return _textual_response(to_srt(segs), "srt")
        if fmt == "vtt":
            return _textual_response(to_vtt(segs), "vtt")
    return jsonify(job.to_dict())


@transcribe_bp.route("/health", methods=["GET"])
def health():
    """Liveness probe. Intentionally unauthenticated and minimal.

    Never triggers a model load — `get_loaded_backend_or_none()` only
    inspects the singleton attribute, so /health stays snappy even when
    `WHISPER_PRELOAD=0` and the model has not been touched yet.
    """
    try:
        backend = get_backend_name()
        svc = get_loaded_backend_or_none()
        if svc is None:
            return jsonify({"status": "ok", "backend": backend, "model_loaded": False})
        return jsonify(
            {
                "status": "ok",
                "backend": backend,
                "model": svc.model_name,
                "device": svc.device,
                "compute_type": svc.compute_type,
                "model_loaded": True,
            }
        )
    except Exception:
        logger.exception("Health check failed")
        return jsonify({"status": "error"}), 503
