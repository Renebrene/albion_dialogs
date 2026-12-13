# Развёртывание в Docker

Кратко: `cp .env.example .env` и `docker compose up -d --build` (GPU) или
`docker compose -f docker-compose.cpu.yml up -d --build` (CPU).
Всё одной командой: `scripts/docker_deploy.sh`.

## Что входит в комплект

| Файл | Назначение |
|---|---|
| `Dockerfile` | Образ приложения; базовый образ и индекс PyTorch задаются аргументами сборки |
| `docker-compose.yml` | GPU-запуск (NVIDIA), порт 5005, тома `./data` и `./models` |
| `docker-compose.cpu.yml` | CPU-запуск: лёгкий `python:3.12-slim` и CPU-сборка torch |
| `.env.example` | Шаблон переменных окружения (порт, часовой пояс, необязательные токены) |
| `.dockerignore` | Не пускает в образ секреты, данные, модели и тяжёлые окружения |
| `scripts/docker_deploy.sh` | Автовыбор GPU/CPU, создание `.env` и каталогов, сборка и запуск |

## Требования

- Linux (x86_64) или Windows/macOS с Docker Desktop и WSL2;
- Docker Engine 24+ и Docker Compose v2;
- минимум 8 ГБ ОЗУ (рекомендуется 16 ГБ), 20+ ГБ свободного диска под образ и модели;
- доступ в интернет при сборке (pip) и первом запуске (загрузка моделей Whisper);
- для GPU: драйвер NVIDIA 550+ и `nvidia-container-toolkit`.

Проверка GPU:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu24.04 nvidia-smi
```

Если вторая команда не показывает видеокарту, сначала настройте
`nvidia-container-toolkit` — иначе используйте CPU-вариант.

## Быстрый старт

```bash
git clone https://github.com/Renebrene/albion_dialogs.git
cd albion_dialogs

cp .env.example .env        # порт 5005, TZ Europe/Moscow
mkdir -p data models

docker compose up -d --build            # GPU
# или
docker compose -f docker-compose.cpu.yml up -d --build   # CPU
```

Откройте `http://localhost:5005` (или `http://<IP-сервера>:5005` с другой машины).
Первый старт дольше обычного: контейнеру нужно загрузить модели.

Тот же результат одной командой:

```bash
scripts/docker_deploy.sh
```

## Варианты запуска

### GPU (по умолчанию)

`docker-compose.yml` запрашивает все видеокарты через
`deploy.resources.reservations.devices`. Внутри — CUDA 12.4 runtime, cuDNN 9 и
torch cu124.

### CPU

`docker-compose.cpu.yml` отличается только базовым образом (`python:3.12-slim`),
CPU-сборкой torch и отсутствием запроса GPU. Образ заметно меньше.

После первого запуска на машине без CUDA откройте `/settings` и выберите
**Устройство = CPU**, если там осталось `cuda` (например, после переноса
каталога `data` с GPU-машины).

## Переменные `.env`

| Переменная | По умолчанию | Описание |
|---|---|---|
| `ALBION_PORT` | `5005` | Внешний порт веб-интерфейса (внутри контейнера всегда 5005) |
| `TZ` | `Europe/Moscow` | Часовой пояс логов и времени |
| `ALBION_DEVICE` | — | `cpu`/`cuda` для новых установок; `docker-compose.cpu.yml` выставляет `cpu` |
| `OLLAMA_HOST` | — | Адрес Ollama, например `http://host.docker.internal:11434` |
| `HF_TOKEN` | — | Токен Hugging Face для pyannote (можно сохранить и в интерфейсе) |
| `ALBION_DISK_TOKEN` | — | Токен медиахранилища «Альбион Диск» |
| `ALBION_BASE_URL` | — | Адрес «Альбион Диска», например `http://host.docker.internal:5000` |
| `TORCH_INDEX_URL` | cu124 | Индекс PyTorch при сборке: `.../whl/cu124` или `.../whl/cpu` |
| `INSTALL_OPTIONAL_DIARIZATION` | `false` | `true` — добавить в образ pyannote.audio |
| `BASE_IMAGE` | CUDA-образ | Переопределение базового образа |

Файл `.env` не коммитится. Токены также можно сохранить в веб-интерфейсе
(«Настройки»): они лягут в `data/secrets.json` с правами 0600.

## Тома и данные

| Каталог хоста | В контейнере | Что внутри |
|---|---|---|
| `./data` | `/app/data` | SQLite-база, `settings.json`, `secrets.json`, загруженные FLAC-мастера, result MP3, inbox, temp |
| `./models` | `/app/models` | Кэш Whisper, Hugging Face и моделей диаризации (может занимать десятки ГБ) |

Каталоги создаются автоматически, но их можно подготовить заранее:

```bash
mkdir -p data models
# Если контейнер создал файлы от root:
sudo chown -R "$(id -u):$(id -g)" data models
```

Резервная копия данных (база, настройки, секреты):

```bash
docker compose stop
tar czf "albion-data-$(date +%F).tar.gz" data
docker compose start
```

Восстановление: распаковать архив поверх `./data` при остановленном контейнере.

## Обновление

```bash
git pull
docker compose up -d --build
docker image prune -f
```

Данные в `./data` и модели в `./models` сохраняются между пересборками.

## Логи и состояние

```bash
docker compose ps
docker compose logs -f --tail=200
curl -s http://localhost:5005/api/health
```

Healthcheck обращается к `/api/health` каждые 30 секунд; на первый запуск даётся
90 секунд.

## Опциональные тяжёлые движки

- **pyannote**: `INSTALL_OPTIONAL_DIARIZATION=true` при сборке (нужен HF-токен и
  принятые условия gated-моделей).
- **Nemotron** и **DeepFilterNet** в образ не входят: это отдельные окружения с
  конфликтующими зависимостями. Если они нужны в контейнере, соберите их внутри и
  зафиксируйте свой образ или добавьте шаги в `Dockerfile`.

## Частые проблемы

| Симптом | Решение |
|---|---|
| `port is already allocated` | Занят 5005: поменяйте `ALBION_PORT` в `.env` |
| GPU не виден (`cuda_available: false`) | Установите nvidia-container-toolkit, проверьте `docker run --rm --gpus all ... nvidia-smi` |
| `Permission denied` в `data/` | `sudo chown -R "$(id -u):$(id -g)" data models` |
| Контейнер `unhealthy` на первом запуске | Загрузка моделей идёт дольше: смотрите `docker compose logs -f` |
| Модель Whisper не скачивается | Нет интернета или мало места; `./models` должен быть доступен на запись |
| На CPU неудачно стартует CUDA | В `/settings` выберите устройство CPU |
| pyannote: `403` | Примите условия моделей на Hugging Face и задайте `HF_TOKEN` |
| Диск переполнен | Сроки хранения настраиваются в `/settings`; старые артефакты чистит retention worker, можно нажать «Очистить истёкшее сейчас» |

## Безопасность

- Не открывайте порт 5005 напрямую в интернет без аутентификации: в приложении
  нет собственной системы логинов. Используйте reverse proxy с TLS и Basic Auth
  или VPN.
- Токены хранятся только на сервере (`data/secrets.json`, 0600) и никогда не
  возвращаются в браузер. Не коммитьте `.env` и `data/`.
