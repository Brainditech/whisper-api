"""Parakeet TDT model service wrapper.

Singleton around `nvidia/parakeet-tdt-0.6b-v3` (CC-BY-4.0, 0.6B params,
multilingual TDT-style ASR from NVIDIA). Exposes the same minimal
interface as `WhisperService` / `CohereService`:

    transcribe(filepath, options)      -> dict (same shape as Whisper)
    transcribe_iter(filepath, options) -> Iterator[Segment] (single segment)
    last_info                          -> TranscribeInfo | None
    model_name / device / compute_type

Key differences from faster-whisper that the wrap papers over:
- Parakeet has no VAD; vad_filter / vad_* / no_speech_threshold /
  compression_ratio_threshold / log_prob_threshold are silently ignored.
- No per-segment timestamps surfaced by `generate`; we return one synthetic
  segment spanning [0, audio_duration] so SRT/VTT formatters keep working.
- No `initial_prompt`, no `language_probability`, no `task` translate.
- Parakeet TDT v3 is multilingual (auto-detects). `options.language` is
  forwarded as a hint when the processor accepts it; ignored otherwise.
- No HF gating (CC-BY-4.0), so no HF_TOKEN required (attribution is in
  the model name surfaced via /health and the response `model` field).
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import asdict
from typing import Any, Iterator, Optional

from utils.whisper_utils import Segment, TranscribeInfo, TranscribeOptions

logger = logging.getLogger(__name__)

_MODEL_ID = "nvidia/parakeet-tdt-0.6b-v3"


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v is not None and v != "" else default


def _detect_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    return "cuda" if _detect_cuda() else "cpu"


def _resolve_dtype(dtype: str, device: str):
    import torch
    if dtype and dtype != "auto":
        mapping = {
            "float16": torch.float16, "fp16": torch.float16,
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float32": torch.float32, "fp32": torch.float32,
        }
        if dtype.lower() not in mapping:
            raise ValueError(f"Unknown PARAKEET_DTYPE={dtype!r}")
        return mapping[dtype.lower()]
    return torch.bfloat16 if device == "cuda" else torch.float32


class ParakeetService:
    """Lazy-loaded singleton around Parakeet TDT v3."""

    _instance: Optional["ParakeetService"] = None
    _instance_lock: threading.Lock = threading.Lock()

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        download_root: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or _env("PARAKEET_MODEL", _MODEL_ID)
        self.device = _resolve_device(device or _env("PARAKEET_DEVICE", "auto"))
        self.compute_type = (dtype or _env("PARAKEET_DTYPE", "auto")).lower()
        self.download_root = download_root or _env("PARAKEET_DOWNLOAD_ROOT", "") or _env(
            "WHISPER_DOWNLOAD_ROOT", ""
        )
        self.max_new_tokens = int(_env("PARAKEET_MAX_NEW_TOKENS", "440"))

        logger.info(
            "Loading Parakeet model '%s' (device=%s, dtype=%s, download_root=%s)",
            self.model_name, self.device, self.compute_type,
            self.download_root or "<hf default>",
        )

        import torch
        from transformers import AutoModelForTDT, AutoProcessor

        torch_dtype = _resolve_dtype(self.compute_type, self.device)

        load_kwargs: dict[str, Any] = {"dtype": torch_dtype}
        if self.download_root:
            load_kwargs["cache_dir"] = self.download_root
        if self.device == "cuda":
            load_kwargs["device_map"] = "cuda"

        # Parakeet is not gated today, but wrap the load anyway so any
        # future auth-related exception is sanitized before reaching logs.
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                cache_dir=self.download_root or None,
            )
            self.model = AutoModelForTDT.from_pretrained(self.model_name, **load_kwargs)
        except Exception as exc:
            from utils.transcription_backend import sanitize_hf_error
            logger.error("Parakeet model load failed: %s", sanitize_hf_error(exc))
            raise RuntimeError(
                "Parakeet model load failed. Check network access to "
                "huggingface.co and that the model id is correct: "
                + self.model_name
            ) from None
        if self.device == "cpu":
            self.model = self.model.to("cpu")
        self.model.eval()

        # Sample rate expected by the feature extractor.
        self.sampling_rate = int(getattr(self.processor.feature_extractor, "sampling_rate", 16000))

        self._torch = torch
        self._tls = threading.local()
        self._warned_unsupported: set[str] = set()
        logger.info("Parakeet model loaded.")

    @classmethod
    def instance(cls) -> "ParakeetService":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def last_info(self) -> Optional[TranscribeInfo]:
        return getattr(self._tls, "last_info", None)

    def _warn_once(self, key: str, msg: str) -> None:
        if key in self._warned_unsupported:
            return
        self._warned_unsupported.add(key)
        logger.warning(msg)

    def _load_audio(self, filepath: str):
        from transformers.audio_utils import load_audio
        return load_audio(filepath, sampling_rate=self.sampling_rate)

    def transcribe_iter(
        self, filepath: str, options: Optional[TranscribeOptions] = None
    ) -> Iterator[Segment]:
        result = self.transcribe(filepath, options)
        for seg in result["segments"]:
            yield Segment(**seg)

    def transcribe(
        self, filepath: str, options: Optional[TranscribeOptions] = None
    ) -> dict:
        opts = options or TranscribeOptions()
        if not os.path.exists(filepath):
            raise FileNotFoundError("input file not found")

        if opts.initial_prompt:
            self._warn_once(
                "initial_prompt",
                "Parakeet backend ignores `initial_prompt` (unsupported).",
            )
        if opts.word_timestamps:
            self._warn_once(
                "word_timestamps",
                "Parakeet backend ignores `word_timestamps` (no per-word output exposed by generate()).",
            )
        if opts.task and opts.task != "transcribe":
            self._warn_once(
                "task",
                f"Parakeet backend ignores task={opts.task!r}; only transcription is supported.",
            )

        audio = self._load_audio(filepath)
        duration = float(len(audio)) / self.sampling_rate

        inputs = self.processor([audio], sampling_rate=self.sampling_rate)
        # Move tensors to the model's device AND cast float tensors to the
        # model's dtype (bf16 on GPU). Integer/bool tensors keep their dtype:
        # casting attention masks or token indices to bf16 would corrupt them.
        # Same safety pattern as cohere_utils.py — BatchFeature.to(dtype=...)
        # cannot be trusted to skip non-float tensors across transformers
        # versions.
        model_dtype = next(self.model.parameters()).dtype
        gen_inputs = {}
        for k, v in inputs.items():
            if not hasattr(v, "to"):
                gen_inputs[k] = v
                continue
            v = v.to(self.model.device)
            if v.is_floating_point():
                v = v.to(model_dtype)
            gen_inputs[k] = v

        with self._torch.inference_mode():
            output = self.model.generate(
                **gen_inputs,
                return_dict_in_generate=True,
                max_new_tokens=self.max_new_tokens,
            )

        sequences = getattr(output, "sequences", output)
        decoded = self.processor.decode(sequences, skip_special_tokens=True)
        if isinstance(decoded, (list, tuple)):
            text = (decoded[0] if decoded else "").strip()
        else:
            text = str(decoded).strip()

        # Echo language from caller if provided; Parakeet TDT v3 doesn't
        # publicly expose its detected language via generate().
        language_echo = (opts.language or "").strip() or None

        synthetic = Segment(
            id=0,
            start=0.0,
            end=duration,
            text=text,
            avg_logprob=None,
            no_speech_prob=None,
            compression_ratio=None,
            words=None,
        )

        self._tls.last_info = TranscribeInfo(
            language=language_echo,
            language_probability=None,
            duration=duration,
            duration_after_vad=None,
        )

        return {
            "text": text,
            "segments": [asdict(synthetic)],
            "language": language_echo,
            "language_probability": None,
            "duration": duration,
            "duration_after_vad": None,
            "model": self.model_name,
        }
