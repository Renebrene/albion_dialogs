# АЛЬБИОН: Расшифровка диалогов — GPU-ready image
#
# Base: CUDA 12.4 runtime + cuDNN 9 (matches ctranslate2 4.9+ / faster-whisper).
# Ubuntu 24.04 ships Python 3.12. The image runs `python3 app.py` (threaded
# Flask server) because the app keeps its own persistent model-pool process.
#
# Build:  docker build -t albion-dialogs .
# Run:    docker compose up -d
#
# Optional heavy backends are NOT baked in to keep the image reproducible:
#   - Nemotron diarization: separate venv (requirements-nemotron.txt)
#   - DeepFilterNet: scripts/setup_deepfilter_venv.sh (Python 3.11 + torch CPU)
# Mount persistent data/models via volumes (docker-compose.yml does this).

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ALBION_HOST=0.0.0.0 \
    ALBION_PORT=5005 \
    ALBION_TEMP_DIR=/app/data/tmp \
    HF_HOME=/app/models/huggingface \
    XDG_CACHE_HOME=/app/models/cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv \
        ffmpeg libsndfile1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN python3 -m pip install --break-system-packages -r requirements.txt

COPY . .
RUN mkdir -p /app/data /app/models

EXPOSE 5005

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5005/api/health || exit 1

CMD ["python3", "app.py"]
