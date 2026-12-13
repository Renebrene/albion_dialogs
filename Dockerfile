# АЛЬБИОН: Расшифровка диалогов — образ для Docker
#
# Базовый образ выбирается при сборке:
#   GPU (по умолчанию): nvidia/cuda:12.4.1-cudnn-runtime-ubuntu24.04
#   CPU:                python:3.12-slim
# Docker Compose-файлы передают BASE_IMAGE и TORCH_INDEX_URL автоматически
# (docker-compose.yml — GPU, docker-compose.cpu.yml — CPU).
#
# Сборка/запуск:
#   cp .env.example .env
#   docker compose up -d --build            # GPU
#   docker compose -f docker-compose.cpu.yml up -d --build   # CPU
# или одной командой: scripts/docker_deploy.sh
#
# Тяжёлые опциональные движки НЕ встроены, чтобы образ оставался воспроизводимым:
#   - Nemotron diarization: отдельное окружение (requirements-nemotron.txt)
#   - DeepFilterNet: scripts/setup_deepfilter_venv.sh (Python 3.11 + torch CPU)
# Данные и модели подключаются томами (см. docker-compose.yml).

ARG BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    ALBION_HOST=0.0.0.0 \
    ALBION_PORT=5005 \
    ALBION_TEMP_DIR=/app/data/tmp \
    HF_HOME=/app/models/huggingface \
    XDG_CACHE_HOME=/app/models/cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv \
        ffmpeg libsndfile1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv "$VIRTUAL_ENV"

WORKDIR /app

COPY requirements.txt ./

# TORCH_INDEX_URL: cu124 для GPU, cpu для CPU-сборки.
# INSTALL_OPTIONAL_DIARIZATION=true добавит pyannote.audio (тяжёлый, нужен HF-токен).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
ARG INSTALL_OPTIONAL_DIARIZATION=false

RUN pip install --no-cache-dir torch --index-url "${TORCH_INDEX_URL}" \
    && grep -viE '^pyannote' requirements.txt > /tmp/requirements-docker.txt \
    && if [ "${INSTALL_OPTIONAL_DIARIZATION}" = "true" ]; then echo 'pyannote.audio' >> /tmp/requirements-docker.txt; fi \
    && pip install --no-cache-dir -r /tmp/requirements-docker.txt

COPY . .
RUN mkdir -p /app/data /app/models

EXPOSE 5005

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://127.0.0.1:5005/api/health || exit 1

CMD ["python3", "app.py"]
