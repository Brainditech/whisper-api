"""Cohere Transcribe model service wrapper.

Singleton around `CohereLabs/cohere-transcribe-03-2026` (Apache 2.0, 2B params,
March 2026 release). Exposes the same minimal interface as `WhisperService`:

    transcribe(filepath, options)      -> dict (same shape as Whisper)
    transcribe_iter(filepath, options) -> Iterator[Segment] (single segment)
    last_info                          -> TranscribeInfo | None
    model_name / device / compute_type

Key differences from faster-whisper that the wrap papers over:
- Cohere has no built-in VAD; `vad_filter` / `vad_*` / `no_speech_threshold` /
  `compression_ratio_threshold` / `log_prob_threshold` are silently ignored.
- Cohere processor handles long-form chunking automatically via
  `audio_chunk_index` — no manual chunking layer needed.
- No segment-level timestamps. We return one synthetic segment spanning
  [0, audio_duration] so the downstream `to_srt` / `to_vtt` formatters still work.
- No `initial_prompt` API. Ignored with a one-time warning.
- No `language_probability` returned. Always None.
- Cohere requires an explicit language code. If `options.language` is unset,
  we fall back to `COHERE_DEFAULT_LANGUAGE` env (default `fr` since Voixify
  is FR-first). Pass `language="auto"` to let the processor decide.
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import asdict
from typing import Any, Iterator, Optional

from utils.whisper_utils import Segment, TranscribeInfo, TranscribeOptions

logger = logging.getLogger(__name__)

_MODEL_ID = "CohereLabs/cohere-transcribe-03-2026"
_DEFAULT_SAMPLE_RATE = 16000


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
    """Return a torch dtype suitable for the device.

    Defaults: bfloat16 on cuda, float32 on cpu. Override via COHERE_DTYPE.
    """
    import torch
    if dtype and dtype != "auto":
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if dtype.lower() not in mapping:
            raise ValueError(f"Unknown COHERE_DTYPE={dtype!r}")
        return mapping[dtype.lower()]
    return torch.bfloat16 if device == "cuda" else torch.float32


class CohereService:
    """Lazy-loaded singleton around Cohere Transcribe."""

    _instance: Optional["CohereService"] = None
    _instance_lock: threading.Lock = threading.Lock()

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        download_root: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or _env("COHERE_MODEL", _MODEL_ID)
        self.device = _resolve_device(device or _env("COHERE_DEVICE", "auto"))
        # compute_type is exposed for parity with WhisperService /health JSON.
        self.compute_type = (dtype or _env("COHERE_DTYPE", "auto")).lower()

        self.download_root = download_root or _env("COHERE_DOWNLOAD_ROOT", "") or _env(
            "WHISPER_DOWNLOAD_ROOT", ""
        )
        self.default_language = _env("COHERE_DEFAULT_LANGUAGE", "fr")
        self.max_new_tokens = int(_env("COHERE_MAX_NEW_TOKENS", "256"))

        logger.info(
            "Loading Cohere model '%s' (device=%s, dtype=%s, download_root=%s)",
            self.model_name, self.device, self.compute_type,
            self.download_root or "<hf default>",
        )

        # Import torch/transformers lazily so projects that never select the
        # cohere backend don't have to install ~5 GB of deps.
        import torch
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        torch_dtype = _resolve_dtype(self.compute_type, self.device)

        load_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
        if self.download_root:
            load_kwargs["cache_dir"] = self.download_root
        # device_map="auto" handles sharding for cuda; on cpu we move explicitly.
        if self.device == "cuda":
            load_kwargs["device_map"] = "auto"

        # Wrap the HF download in a sanitizing try/except. GatedRepoError
        # and 401/403 responses can carry the token in their string repr —
        # we refuse to let any of that leak into logs or HTTP responses.
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                cache_dir=self.download_root or None,
            )
            self.model = CohereAsrForConditionalGeneration.from_pretrained(
                self.model_name, **load_kwargs
            )
        except Exception as exc:
            from utils.transcription_backend import sanitize_hf_error
            logger.error("Cohere model load failed: %s", sanitize_hf_error(exc))
            raise RuntimeError(
                "Cohere model load failed. The repo is gated: accept the "
                "terms at https://huggingface.co/" + self.model_name
                + " and set HF_TOKEN with read access."
            ) from None
        if self.device == "cpu":
            self.model = self.model.to("cpu")
        self.model.eval()

        self._torch = torch
        self._tls = threading.local()
        self._warned_unsupported: set[str] = set()
        logger.info("Cohere model loaded.")

    @classmethod
    def instance(cls) -> "CohereService":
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
        """Decode `filepath` to a 16kHz mono float32 numpy array.

        Uses transformers' `load_audio` which shells out to ffmpeg.
        """
        from transformers.audio_utils import load_audio
        return load_audio(filepath, sampling_rate=_DEFAULT_SAMPLE_RATE)

    def _resolve_language(self, opts: TranscribeOptions) -> str:
        if opts.language and opts.language.strip():
            return opts.language.strip()
        return self.default_language

    def transcribe_iter(
        self, filepath: str, options: Optional[TranscribeOptions] = None
    ) -> Iterator[Segment]:
        """Yield a single synthetic segment spanning the whole audio.

        Cohere doesn't expose per-segment timestamps, so we can't stream.
        We still implement this method to match the WhisperService API.
        """
        result = self.transcribe(filepath, options)
        for seg in result["segments"]:
            yield Segment(**seg)

    def transcribe(
        self, filepath: str, options: Optional[TranscribeOptions] = None
    ) -> dict:
        opts = options or TranscribeOptions()
        if not os.path.exists(filepath):
            raise FileNotFoundError("input file not found")

        # Surface a one-time warning for options Cohere can't honor.
        if opts.initial_prompt:
            self._warn_once(
                "initial_prompt",
                "Cohere backend ignores `initial_prompt` (unsupported by the model).",
            )
        if opts.word_timestamps:
            self._warn_once(
                "word_timestamps",
                "Cohere backend ignores `word_timestamps` (no per-word output).",
            )
        if opts.task and opts.task != "transcribe":
            self._warn_once(
                "task",
                f"Cohere backend ignores task={opts.task!r}; only transcription is supported.",
            )

        audio = self._load_audio(filepath)
        duration = float(len(audio)) / _DEFAULT_SAMPLE_RATE
        language = self._resolve_language(opts)

        inputs = self.processor(
            audio,
            sampling_rate=_DEFAULT_SAMPLE_RATE,
            return_tensors="pt",
            language=language,
        )
        audio_chunk_index = inputs.get("audio_chunk_index")
        # Move tensors to the model's device AND cast float tensors to the
        # model's dtype (bf16 on GPU). Integer/bool tensors keep their dtype:
        # casting attention masks or token indices to bf16 would corrupt them.
        # `inputs` is a BatchFeature (dict-like) — also carries non-tensor
        # entries like `audio_chunk_index` which we leave untouched.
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
            outputs = self.model.generate(
                **gen_inputs,
                max_new_tokens=self.max_new_tokens,
            )

        # Cohere's processor `decode` accepts the chunked output along with
        # audio_chunk_index to reassemble long-form transcripts. The return
        # is a list-of-strings (one per batch element); we only ever batch=1.
        decoded = self.processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=audio_chunk_index,
            language=language,
        )
        if isinstance(decoded, list):
            text = (decoded[0] if decoded else "").strip()
        else:
            text = str(decoded).strip()

        # One synthetic segment so the SRT/VTT/plaintext formatters keep working.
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
            language=language,
            language_probability=None,
            duration=duration,
            duration_after_vad=None,
        )

        return {
            "text": text,
            "segments": [asdict(synthetic)],
            "language": language,
            "language_probability": None,
            "duration": duration,
            "duration_after_vad": None,
            "model": self.model_name,
        }
