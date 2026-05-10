FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WHISPER_MODEL=large-v3-turbo \
    WHISPER_DEVICE=auto \
    WHISPER_COMPUTE_TYPE=auto \
    WHISPER_DOWNLOAD_ROOT=/models \
    WHISPER_PRELOAD=0

RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        ffmpeg python3 python3-pip ca-certificates curl libmagic1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python && ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN groupadd -r whisper \
    && useradd -r -g whisper -d /app -s /sbin/nologin whisper \
    && mkdir -p /models \
    && chown -R whisper:whisper /app /models

VOLUME ["/models"]

USER whisper

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=600s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["python", "app.py"]
