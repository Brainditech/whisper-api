"""Backend factory for ASR services.

Selects the transcription backend at runtime based on the `BACKEND`
env var. Default is `whisper` (faster-whisper, the historical incumbent);
`cohere` switches to Cohere Transcribe via transformers.

All backends expose the same minimal interface used by the HTTP layer:

    instance.transcribe(filepath, options)      -> dict
    instance.transcribe_iter(filepath, options) -> Iterator[Segment]
    instance.last_info                          -> TranscribeInfo | None
    instance.model_name / instance.device / instance.compute_type

`TranscribeOptions` and `Segment` are reused as-is from `whisper_utils`
so existing callers (blueprints/transcribe.py) stay unchanged.
"""
from __future__ import annotations

import os
from typing import Protocol


def _backend_name() -> str:
    return (os.environ.get("BACKEND") or "whisper").strip().lower()


class TranscriptionBackend(Protocol):
    model_name: str
    device: str
    compute_type: str

    def transcribe(self, filepath: str, options): ...
    def transcribe_iter(self, filepath: str, options): ...


def get_backend() -> TranscriptionBackend:
    """Return the singleton backend selected by `BACKEND` env (default: whisper)."""
    name = _backend_name()
    if name == "whisper":
        from utils.whisper_utils import WhisperService
        return WhisperService.instance()
    if name == "cohere":
        from utils.cohere_utils import CohereService  # type: ignore
        return CohereService.instance()
    if name == "parakeet":
        from utils.parakeet_utils import ParakeetService  # type: ignore
        return ParakeetService.instance()
    raise ValueError(
        f"Unknown BACKEND={name!r}. Supported: 'whisper', 'cohere', 'parakeet'."
    )


def get_backend_name() -> str:
    """The currently-selected backend name (resolves env at call time)."""
    return _backend_name()


def sanitize_hf_error(exc: BaseException) -> str:
    """Best-effort redaction of `HF_TOKEN` from an exception's string form.

    HuggingFace error classes occasionally embed the offending token (or a
    request URL containing it) in their string repr. We never want that
    value flushed to logs or HTTP responses — wrap any `from_pretrained()`
    call in a try/except and pass the exception through this helper before
    logging it.
    """
    text = f"{type(exc).__name__}: {exc}"
    tok = (os.environ.get("HF_TOKEN") or "").strip()
    if tok and len(tok) >= 8:
        text = text.replace(tok, "***")
    return text


def get_loaded_backend_or_none():
    """Return the active backend singleton if it has been instantiated, else None.

    Unlike `get_backend()`, this never triggers a model load. Use it from
    liveness probes (`/health`) that must stay snappy and must not stall
    on first hit waiting for multi-GB model weights to download.
    """
    name = _backend_name()
    if name == "whisper":
        from utils.whisper_utils import WhisperService
        return WhisperService._instance
    if name == "cohere":
        from utils.cohere_utils import CohereService  # type: ignore
        return CohereService._instance
    if name == "parakeet":
        from utils.parakeet_utils import ParakeetService  # type: ignore
        return ParakeetService._instance
    return None
