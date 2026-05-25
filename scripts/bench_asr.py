#!/usr/bin/env python3
"""Standalone benchmark for the available ASR backends.

Compares cold-start load time, inference latency, and RTFx (audio_seconds /
inference_seconds) across one or more backends on the same audio file.

Usage:
    python scripts/bench_asr.py \
        --audio path/to/sample_fr.wav \
        --backends whisper,cohere \
        --language fr \
        --output bench_results.csv \
        --text-dump-dir bench_texts/

What it does (per backend):
1. Cold-start: import + load model. Measured once per backend per process.
2. Inference: run transcribe() on the audio file. Repeat --runs times if asked
   (default 1) and report median/min/max.
3. Dump CSV row and the full transcript text to a per-backend file.

Notes:
- This script imports the same wrappers used by the Flask app, so the bench
  reflects production behavior exactly.
- It does NOT modify the app or its config. Run it from your machine with
  the appropriate environment (CUDA + deps installed).
- BACKEND env var is NOT used here; pass --backends explicitly.
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Optional


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_backend(name: str):
    """Return a (service, model_label) pair for the given backend name."""
    if name == "whisper":
        mod = importlib.import_module("utils.whisper_utils")
        svc = mod.WhisperService()
        return svc, svc.model_name
    if name == "cohere":
        mod = importlib.import_module("utils.cohere_utils")
        svc = mod.CohereService()
        return svc, svc.model_name
    if name == "parakeet":
        mod = importlib.import_module("utils.parakeet_utils")
        svc = mod.ParakeetService()
        return svc, svc.model_name
    raise ValueError(f"Unknown backend: {name}")


def _free_cuda_mem() -> None:
    """Best-effort: drop CUDA caches between backends so loading the second
    model doesn't OOM on cards with tight VRAM (e.g. 8 GB laptops)."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _make_options(language: Optional[str]):
    from utils.whisper_utils import TranscribeOptions
    return TranscribeOptions(language=language)


def _probe_duration(path: str) -> Optional[float]:
    """Best-effort audio duration (seconds) via soundfile, then ffprobe."""
    try:
        import soundfile as sf  # type: ignore
        info = sf.info(path)
        if info.frames and info.samplerate:
            return info.frames / info.samplerate
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", path,
            ],
            stderr=subprocess.DEVNULL,
        )
        return float(out.decode().strip())
    except Exception:
        return None


def bench_backend(name: str, audio_path: str, language: Optional[str], runs: int):
    print(f"\n=== Backend: {name} ===")
    print(f"Loading model...")
    t0 = time.perf_counter()
    service, model_label = _load_backend(name)
    load_s = time.perf_counter() - t0
    print(f"  load: {load_s:.2f}s, model={model_label}, device={service.device}, "
          f"compute_type={getattr(service, 'compute_type', '-')}")

    options = _make_options(language)

    latencies = []
    last_result = None
    for i in range(runs):
        print(f"  run {i+1}/{runs}...", end="", flush=True)
        t0 = time.perf_counter()
        result = service.transcribe(audio_path, options)
        dt = time.perf_counter() - t0
        latencies.append(dt)
        last_result = result
        print(f" {dt:.2f}s")

    text = (last_result or {}).get("text", "") or ""
    duration = (last_result or {}).get("duration") or _probe_duration(audio_path)
    median = statistics.median(latencies)
    rtfx = (duration / median) if (duration and median > 0) else None

    return {
        "backend": name,
        "model": model_label,
        "device": service.device,
        "compute_type": getattr(service, "compute_type", "-"),
        "audio_duration_s": round(duration, 3) if duration else "",
        "load_s": round(load_s, 3),
        "latency_median_s": round(median, 3),
        "latency_min_s": round(min(latencies), 3),
        "latency_max_s": round(max(latencies), 3),
        "rtfx": round(rtfx, 2) if rtfx else "",
        "runs": runs,
        "text_chars": len(text),
        "text_preview": (text[:120].replace("\n", " ") + ("…" if len(text) > 120 else "")),
        "text_full": text,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, help="Audio file to transcribe")
    ap.add_argument(
        "--backends",
        default="whisper,cohere,parakeet",
        help="Comma-separated list of backends (default: whisper,cohere,parakeet)",
    )
    ap.add_argument("--language", default=None, help="Language code (e.g. fr, en). Auto-detect if omitted.")
    ap.add_argument("--runs", type=int, default=1, help="Number of inference runs per backend (default: 1)")
    ap.add_argument("--output", default="bench_results.csv", help="CSV output path")
    ap.add_argument(
        "--text-dump-dir",
        default="bench_texts",
        help="Directory to dump full transcripts (one file per backend)",
    )
    args = ap.parse_args()

    audio_path = os.path.abspath(args.audio)
    if not os.path.exists(audio_path):
        print(f"ERROR: audio file not found: {audio_path}", file=sys.stderr)
        return 2

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    if not backends:
        print("ERROR: no backends specified", file=sys.stderr)
        return 2

    text_dir = Path(args.text_dump_dir)
    text_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in backends:
        try:
            row = bench_backend(name, audio_path, args.language, args.runs)
        except Exception as e:
            import traceback
            print(f"  FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            traceback.print_exc()
            row = {
                "backend": name, "model": "", "device": "", "compute_type": "",
                "audio_duration_s": "", "load_s": "", "latency_median_s": "",
                "latency_min_s": "", "latency_max_s": "", "rtfx": "",
                "runs": args.runs, "text_chars": 0,
                "text_preview": f"ERROR: {type(e).__name__}: {e}",
                "text_full": "",
            }
        rows.append(row)
        if row.get("text_full"):
            (text_dir / f"{name}.txt").write_text(row["text_full"], encoding="utf-8")
        # Free CUDA memory before loading the next backend.
        _free_cuda_mem()

    csv_path = Path(args.output)
    fieldnames = [
        "backend", "model", "device", "compute_type",
        "audio_duration_s", "load_s",
        "latency_median_s", "latency_min_s", "latency_max_s",
        "rtfx", "runs", "text_chars", "text_preview",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"\n=== Summary ===")
    print(f"CSV : {csv_path}")
    print(f"Text: {text_dir}/")
    for r in rows:
        print(
            f"  {r['backend']:<8} "
            f"load={r['load_s']}s  "
            f"med_lat={r['latency_median_s']}s  "
            f"rtfx={r['rtfx']}  "
            f"chars={r['text_chars']}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
