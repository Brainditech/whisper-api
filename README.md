# Whisper Transcription API

Production-ready REST API around [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
tuned for **robust long-form transcription** (meetings, podcasts, multi-hour
recordings) on GPU.

## What's new in this revision

The previous version used to "drift" or hallucinate on audios longer than a
few minutes. This revision fixes that by adopting the modern long-form recipe:

- **`large-v3`** (configurable, also supports `large-v3-turbo` for ~8× speed).
- **VAD filter on by default** → silences are skipped, no more invented
  text during quiet passages.
- **`condition_on_previous_text=False`** → kills the runaway hallucination
  loop that occurs when Whisper's prior context is fed back in on long files.
- **Temperature fallback ladder** → automatic re-decoding when a window
  fails the compression / log-prob sanity checks.
- **Segments + timestamps** returned alongside the plain text.
- **Streaming endpoint** (NDJSON) — get segments as they're produced.
- **Async job endpoint** — submit huge files, poll for the result, never
  hold a long HTTP connection open.
- **SRT / VTT / text** output formats, in addition to JSON.
- **CUDA 12.4 + cuDNN 9** base image (required by faster-whisper 1.1+).
- **Pinned dependencies**, healthcheck, model cache volume, env-driven config.
- **Multi-backend ASR** — switch between `whisper` (default), `cohere`
  (Cohere Transcribe 03-2026, best FR typography) and `parakeet`
  (NVIDIA Parakeet TDT 0.6B v3, fastest) via the `BACKEND` env var.
  Same HTTP contract for all three. See *Switching backends* below.

The legacy `POST /transcribe` contract (`file` upload **or** `media_url`,
returns `{transcription, metadata}`) is preserved — the JSON response just
gained extra fields.

## Quick start

```bash
# 1. Pick a long random API key and put it in your environment / .env file.
export API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

docker compose up -d --build
# first request triggers a one-off model download into the `whisper-models` volume
curl -X POST http://localhost:8000/transcribe \
  -H "X-API-Key: $API_KEY" \
  -F "file=@/path/to/audio.mp3" \
  -F "language=fr"
```

Or without compose:

```bash
docker build -t whisper-api .
docker run -d --gpus all -p 8000:8000 \
  -v whisper-models:/models \
  -e API_KEY="$API_KEY" \
  -e WHISPER_MODEL=large-v3 \
  --name whisper-api whisper-api
```

> **Authentication.** Every endpoint except `/health` requires the API key
> via either `X-API-Key: <key>` or `Authorization: Bearer <key>`. If the
> server is started without `API_KEY` set, protected requests fail with
> 500 — the service refuses to run "open".

## Configuration

All settings are environment variables (see `.env.example` for the full list).
Key ones:

| Var | Default | Notes |
|-----|---------|-------|
| `API_KEY` | — | **Required.** Long random string. All protected endpoints reject requests without it. |
| `BACKEND` | `cohere` | `whisper` / `cohere` / `parakeet`. See *Switching backends* below. |
| `HF_TOKEN` | — | **Required when `BACKEND=cohere`** (gated HF repo). |
| `WHISPER_MODEL` | `large-v3-turbo` | Or `large-v3` (best quality), `medium`, `small`, `distil-large-v3`, ... |
| `WHISPER_DEVICE` | `auto` | `cuda` / `cpu` / `auto` |
| `WHISPER_COMPUTE_TYPE` | `auto` | `float16` (GPU) / `int8` (CPU) / `int8_float16` |
| `WHISPER_DOWNLOAD_ROOT` | `/models` | Persist model cache via a volume |
| `WHISPER_PRELOAD` | `0` | Load model at boot. Set to `1` once you've sized GPU + healthcheck `start-period`. |
| `WHISPER_BATCHED` | `0` | Default to `BatchedInferencePipeline` (~6-8× throughput on GPU) |
| `WHISPER_ASYNC_WORKERS` | `1` | Concurrent background transcriptions (each costs VRAM) |
| `MAX_UPLOAD_MB` | `2048` | multipart body limit |
| `WHISPER_MAX_DOWNLOAD_SIZE_MB` | `2048` | URL download limit |
| `WHISPER_DOWNLOAD_TIMEOUT` | `600` | URL read timeout (seconds) |
| `WHISPER_MAX_REDIRECTS` | `3` | Max hops on `media_url`; each hop is re-validated against the SSRF policy. |
| `RATE_LIMIT_DEFAULT` | `60 per minute;1000 per hour` | Per API key (or IP if no key). |
| `RATE_LIMIT_TRANSCRIBE` | `10 per minute` | Override for the heavy `/transcribe*` endpoints. |
| `RATE_LIMIT_STORAGE_URI` | `memory://` | Use `redis://...` in multi-instance deployments. |
| `WAITRESS_CHANNEL_TIMEOUT` | `3600` | Long-request safety net |

## Switching backends

The same HTTP contract is served by three ASR engines. Pick one per
deployment via `BACKEND`. The factory is a singleton — one backend
is loaded at a time, so VRAM stays predictable.

| Backend | Model | License | Approx VRAM | Speed (FR, GPU) | Notes |
|---------|-------|---------|-------------|-----------------|-------|
| `whisper` | `large-v3-turbo` (configurable) | MIT | ~3 GB | ~25× RTFx | Best long-form recipe, VAD, segments + word timestamps. Use when you need word timings. |
| `cohere` | `CohereLabs/cohere-transcribe-03-2026` | Apache 2.0 | ~4.7 GB | ~6× RTFx | **Default.** Best FR typography (spaces before `?`, colons). **Gated repo** — see below. |
| `parakeet` | `nvidia/parakeet-tdt-0.6b-v3` | CC-BY-4.0 | ~1.7 GB | ~60× RTFx | Fastest + smallest. Lighter punctuation, no per-segment timestamps. |

Switch without rebuilding the image — compose recreates the container
with the new env in ~3 seconds:

```bash
BACKEND=cohere   docker compose up -d --force-recreate whisper-api
BACKEND=parakeet docker compose up -d --force-recreate whisper-api
BACKEND=whisper  docker compose up -d --force-recreate whisper-api
```

The first request after a switch downloads the model into the
`whisper-models` volume (~2–6 GB depending on backend) and pins it in
VRAM. Subsequent requests run at full speed.

`/health` reports the active backend and whether the model is loaded:

```json
{"status":"ok","backend":"cohere","model":"CohereLabs/cohere-transcribe-03-2026","device":"cuda","compute_type":"auto","model_loaded":true}
```

### Cohere is a gated repository

Even though the weights are Apache 2.0, the HuggingFace mirror is gated.
Before `BACKEND=cohere` can download anything, you must:

1. Visit https://huggingface.co/CohereLabs/cohere-transcribe-03-2026 and
   click *Agree and access repository* on a HuggingFace account.
2. Generate a **read-scope** token at https://huggingface.co/settings/tokens.
3. Set it as `HF_TOKEN=hf_...` in your `.env` file (never commit it).

If `HF_TOKEN` is missing or the gate is not accepted, the container
fails the model load with a generic message — auth errors are
sanitized so the token never reaches logs or HTTP responses.

### Benchmarking

To compare the three backends on the same audio without committing to
one in production:

```bash
docker compose --profile bench run --rm bench \
  --audio /samples/your_sample.wav \
  --backends whisper,cohere,parakeet \
  --language fr \
  --runs 2
```

Drop your audio in `bench-samples/`. Results land in
`bench-results/bench_results.csv` and per-backend transcripts in
`bench-results/bench_texts/`.

## Endpoints

### `POST /transcribe` — synchronous

Form fields **or** JSON body:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | file | — | Audio/video upload (multipart only) |
| `media_url` | string | — | Remote URL to download instead |
| `metadata` | string | — | Echoed back in the response |
| `language` | string | auto | Force a language (`fr`, `en`, ...). Improves quality + speed. |
| `task` | string | `transcribe` | Or `translate` (translate to English) |
| `vad_filter` | bool | `true` | Strongly recommended for long audio |
| `vad_min_silence_ms` | int | `500` | Silence threshold for VAD |
| `vad_speech_pad_ms` | int | `100` | Padding around detected speech to avoid clipping word boundaries |
| `condition_on_previous_text` | bool | `false` | Set to `true` to restore the legacy (lossy) behavior |
| `beam_size` | int | `5` | Decoding beam |
| `temperature` | float | `0.0` | `0.0` enables the fallback ladder; any other value disables it |
| `batched` | bool | env `WHISPER_BATCHED` | Use `BatchedInferencePipeline` for ~6-8× throughput |
| `batch_size` | int | `8` | Batch size when `batched=true` |
| `word_timestamps` | bool | `false` | Per-word timings under each segment |
| `initial_prompt` | string | — | Lexicon hint (names, jargon) |
| `no_speech_threshold` | float | `0.6` | |
| `compression_ratio_threshold` | float | `2.4` | |
| `response_format` | string | `json` | `json` / `text` / `srt` / `vtt` |

Example:

```bash
curl -X POST http://localhost:8000/transcribe \
  -H "X-API-Key: $API_KEY" \
  -F "file=@meeting.mp4" \
  -F "language=fr" \
  -F "response_format=srt" \
  -o meeting.srt
```

JSON response:

```json
{
  "transcription": "...",
  "text": "...",
  "segments": [
    {"id": 0, "start": 0.0, "end": 4.32, "text": " ...", "avg_logprob": -0.21, "no_speech_prob": 0.01}
  ],
  "language": "fr",
  "language_probability": 0.99,
  "duration": 612.4,
  "duration_after_vad": 588.1,
  "model": "large-v3",
  "metadata": null
}
```

### `POST /transcribe/stream` — NDJSON stream

Same parameters as `/transcribe`. The connection stays open, but you receive
one JSON line per segment **as soon as it's produced** — useful for
progress UIs on long files.

```
{"type":"segment","id":0,"start":0.0,"end":4.32,"text":" ...","progress":0.007}
{"type":"segment","id":1,"start":4.32,"end":9.10,"text":" ...","progress":0.014}
...
{"type":"done","language":"fr","duration":612.4}
```

### `POST /transcribe/async` — background job

Same parameters; returns immediately:

```json
{"job_id": "9f2c...", "status": "queued"}
```

Then poll:

```bash
curl -H "X-API-Key: $API_KEY" http://localhost:8000/jobs/9f2c...
curl -H "X-API-Key: $API_KEY" "http://localhost:8000/jobs/9f2c...?response_format=srt"
```

> The earlier `GET /jobs` listing endpoint was removed: it leaked every
> caller's transcripts to anyone holding an API key. Treat the `job_id`
> as a bearer secret and look it up directly.

### `GET /health`

Unauthenticated, used by liveness probes.

```json
{"status":"ok","model":"large-v3","device":"cuda","compute_type":"float16"}
```

## Why long audios used to fail

faster-whisper inherits the OpenAI Whisper sliding-window decoder. With its
defaults:

1. Each 30-second window can hallucinate on silences (no VAD).
2. The decoded text of one window is fed as **prompt** to the next
   (`condition_on_previous_text=True`). One bad window can poison every
   subsequent window — the model gets stuck repeating the same phrase, or
   drifts off-topic for the rest of the file.

This API now defaults to **VAD on** + **prior-text off**. If you really
need the legacy behavior, pass `condition_on_previous_text=true` per-request.

## n8n workflow

The TikTok scraper workflow under `n8n_workflows/` still works — it posts a
binary file to `POST /transcribe` exactly like before. To get SRT subtitles
back instead, add `response_format=srt` to the form data.

## Project layout

```
whisper-transcription-api/
├── app.py                    Flask + Waitress entrypoint
├── Dockerfile                CUDA 12.4 + cuDNN 9 + ffmpeg
├── docker-compose.yml        GPU-aware compose file
├── requirements.txt          Pinned versions
├── .env.example              All env vars documented
├── blueprints/
│   └── transcribe.py         HTTP routes
├── utils/
│   ├── whisper_utils.py      Model singleton + transcription options
│   ├── media.py              URL download (timeouts, size cap)
│   ├── formatters.py         SRT / VTT / text
│   └── jobs.py               In-process async job queue
└── n8n_workflows/            Sample TikTok→transcript pipeline
```

## License

MIT — see `LICENSE`.
