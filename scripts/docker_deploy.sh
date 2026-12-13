#!/usr/bin/env bash
# Подготовка и запуск АЛЬБИОН: Расшифровка диалогов в Docker.
# Сам выбирает GPU- или CPU-вариант compose.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null 2>&1; then
    echo "Ошибка: Docker не установлен. См. DEPLOY.md, раздел «Требования»." >&2
    exit 1
fi

if docker compose version >/dev/null 2>&1; then
    COMPOSE=(docker compose)
elif command -v docker-compose >/dev/null 2>&1; then
    COMPOSE=(docker-compose)
else
    echo "Ошибка: не найден docker compose (плагин) или docker-compose." >&2
    exit 1
fi

if [ ! -f .env ]; then
    cp .env.example .env
    echo "Создан .env из .env.example (порт 5005, TZ Europe/Moscow)."
fi

mkdir -p data models

COMPOSE_FILE=docker-compose.cpu.yml
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    if docker info 2>/dev/null | grep -qi nvidia; then
        COMPOSE_FILE=docker-compose.yml
        echo "Видеокарта NVIDIA и runtime обнаружены: сборка GPU."
    else
        echo "NVIDIA-драйвер есть, но nvidia runtime в Docker не настроен: сборка CPU."
        echo "(Установите nvidia-container-toolkit, чтобы использовать GPU.)"
    fi
else
    echo "Видеокарта NVIDIA не обнаружена: сборка CPU."
fi

echo "Запуск: ${COMPOSE[*]} -f $COMPOSE_FILE up -d --build"
"${COMPOSE[@]}" -f "$COMPOSE_FILE" up -d --build

PORT=$(sed -n 's/^ALBION_PORT=//p' .env | tail -n1)
echo
echo "Готово. Веб-интерфейс: http://localhost:${PORT:-5005}"
echo "Логи: ${COMPOSE[*]} -f $COMPOSE_FILE logs -f"
