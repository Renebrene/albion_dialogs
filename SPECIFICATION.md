# АЛЬБИОН: Расшифровка диалогов — спецификация и системные требования

## 1. Назначение

Веб-приложение для расшифровки длинных аудио/видео записей (русский/мультиязычный) с:
- распознаванием речи (ASR);
- диаризацией (разделением по спикерам: `Спикер 1`, `Спикер 2`, ...);
- сохранением заданий и результатов;
- экспортом результата в `TXT`, `DOCX`, `PDF`.

Проект ориентирован на локальный запуск (on-premise), без обязательной облачной обработки аудио.

## 2. Состав проекта

- `app.py` — Flask backend, API, очередь/задачи, хранение, экспорт.
- `templates/index.html` — веб-интерфейс (русский).
- `transcribe_worker.py` — отдельный процесс распознавания (нужен для жёсткой остановки).
- `speaker_diarization.py` — диаризация и сопоставление сегментов ASR со спикерами.
- `nemotron_diarization_worker.py` — worker для NVIDIA Nemotron (запускается в отдельном NeMo venv).
- `denoise_audio.py` — опциональное шумоподавление перед ASR/диаризацией.
- `models/diarization/` — локальные модели sherpa-onnx (скачиваются/кладутся локально).
- `models/nemotron_diarization/` — модель Nemotron `.nemo` (опционально).
- `data/` — runtime-данные (БД, загрузки, настройки, результаты, временные файлы).
- `tests/` — тесты (Playwright-сценарий для проверки HF/pyannote).

## 3. Основные функции

### 3.1 Загрузка и задачи
- Загрузка одного или нескольких файлов (`multipart/form-data`).
- Создание отдельного задания на файл.
- Очередь/список заданий с состояниями: `idle`, `running`, `paused`, `stopped`, `completed`, `failed`.
- Старт/пауза/стоп, перезапуск с настройками.
- При паузе/остановке сохраняется уже полученный частичный текст.
- Жёсткая остановка выполняется через отдельный процесс (`transcribe_worker.py`).

### 3.2 Распознавание (ASR)
- Движок: `faster-whisper` (CTranslate2).
- Поддерживаемые модели: `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`.
- Параметры: язык, устройство (`cpu/cuda`), `compute_type` (`int8/float16/float32`), VAD.
- Поддержка аудио/видео форматов через ffmpeg/ffprobe (mp3, wav, m4a, mp4, mkv и др.).
- Потоковая выдача сегментов (SSE) для UI.

### 3.3 Диаризация (спикеры)
- Выход: текст, сгруппированный по репликам `Спикер N: ...`.
- Движки:
  - `nemotron` — NVIDIA Nemotron-3-Diarization (Sortformer, `.nemo`, до 8 спикеров, автоопределение).
  - `sherpa` — sherpa-onnx + segmentation/embedding модели (локально, без токена).
  - `pyannote` — `pyannote/speaker-diarization-3.1` (требует HF token и доступ/условия модели).
- `num_speakers` и `diarization_threshold` используются для sherpa/pyannote; Nemotron определяет спикеров автоматически.
- При недоступности Nemotron выполняется fallback на sherpa.

### 3.4 Шумоподавление (опционально)
- Применяется до ASR и до диаризации, на временной копии 16 kHz mono WAV.
- Варианты:
  - `off` — выключено.
  - `spectral` — NumPy/Wiener+VAD-подобная спектральная очистка (порт из `workspace/audio_cleanup/scripts/denoise.py`), работает без ML-зависимостей.
  - `deepfilter` — DeepFilterNet (`deepFilter`/`df.enhance`), требует отдельного окружения/установки.
- Оригинальный файл не изменяется.

### 3.5 Хранение и экспорт
- SQLite БД: `data/transcriptions.db`.
- Загруженные файлы: `data/uploads/`.
- Настройки UI: `data/settings.json`.
- Секреты (HF token): `data/secrets.json` (локально, не коммитить).
- Экспорт: TXT / DOCX / PDF.

## 4. API (основные эндпоинты)

- `GET /` — UI.
- `GET /api/health` — состояние сервера.
- `GET /api/models` — доступные модели/движки/устройства.
- `GET/POST /api/settings` — настройки по умолчанию.
- `POST /api/settings/hf-token` / `clear` / `status` — HF token.
- `POST /api/uploads` — загрузка файлов и создание заданий.
- `GET /api/jobs` — список заданий.
- `GET /api/jobs/<id>` — детали задания.
- `POST /api/jobs/<id>/start` — запуск.
- `POST /api/jobs/<id>/pause` — пауза.
- `POST /api/jobs/<id>/stop` — остановка.
- `POST /api/jobs/<id>/rerun` — перезапуск (синхронный).
- `POST /api/jobs/<id>/rerun_stream` — перезапуск со SSE.
- `POST /api/jobs/<id>/settings` — сохранить настройки задания.
- `POST/DELETE /api/jobs/delete` — удаление.
- `GET /api/jobs/<id>/file` — исходный файл.
- `GET /api/jobs/<id>/export?format=txt|docx|pdf` — экспорт.
- `GET /api/transcriptions` — архив результатов.

## 5. Системные требования

### 5.1 Минимальные (CPU)
- ОС: Linux x86_64 (проверялось на Linux; macOS возможен при наличии ffmpeg/python deps).
- Python: 3.10+ (рекомендуется 3.12).
- RAM: 8 GB минимум (лучше 16+ GB для large-моделей).
- Диск: 10+ GB свободно (модели Whisper/диаризации/временные WAV).
- ffmpeg + ffprobe в `PATH`.

### 5.2 Рекомендуемые (GPU, для больших файлов)
- NVIDIA GPU с 8–12 GB VRAM (проверено на RTX 3060 12 GB).
- Драйвер NVIDIA + CUDA runtime, совместимый с установленным `torch`/`ctranslate2`.
- RAM: 16–32 GB.
- SSD для временных файлов и моделей.

### 5.3 Требования для Nemotron
- Отдельный Python venv с `nemo_toolkit[asr]` (NeMo) и зависимостями.
- Python 3.10–3.12 (для текущего venv проекта использовался 3.12/3.11 в окружении; рабочий venv — `./nemo-speech-venv`).
- Файл модели: `models/nemotron_diarization/Nemotron-3-Diarization.nemo`.
- Доступ к локальному Python venv: `./nemo-speech-venv/bin/python` или `ALBION_NEMOTRON_PYTHON`.

### 5.4 Требования для DeepFilterNet
- Отдельный venv (рекомендуется): `./.venv-deepfilter`.
- Python 3.11 рекомендуется для готовых `deepfilterlib` wheels (cp311). 
- Установленный `deepfilternet` (CLI `deepFilter` или `python -m df.enhance`).
- Для CPU достаточно; GPU не обязателен.

### 5.5 Требования для Pyannote
- `pyannote.audio` + зависимости (torch/torchaudio и т.д.).
- Hugging Face token (`HF_TOKEN` / сохранённый токен в настройках).
- Принятые условия доступа к gated-модели на Hugging Face.

## 6. Python-зависимости

Базовые (см. `requirements.txt`):
- `flask>=3.0.0`
- `faster-whisper>=1.0.0`
- `torch>=2.0.0`
- `python-docx>=1.1.0`
- `reportlab>=4.0.0`
- `werkzeug>=3.0.0`
- `ollama>=0.3.0` (опционально)

Дополнительно используются системные/внешние компоненты:
- `ffmpeg`, `ffprobe`
- `sherpa-onnx` (для sherpa-диаризации)
- `pyannote.audio` (опционально)
- NeMo (опционально, отдельный venv)
- DeepFilterNet (опционально, отдельный venv)

## 7. Развертывание

### 7.1 Базовый запуск
```bash
cd /path/to/albion_dialogs
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
```
UI: `http://localhost:5005`

### 7.2 Переменные/пути (основные)
- `ALBION_DIARIZATION_ENGINE` — `nemotron|sherpa|pyannote`.
- `ALBION_NUM_SPEAKERS` — число спикеров (`-1` авто).
- `ALBION_DIARIZATION_THRESHOLD` — порог кластеризации (sherpa).
- `ALBION_NEMOTRON_PYTHON` — путь к python в NeMo venv.
- `ALBION_NEMOTRON_MODEL` — путь к `.nemo` модели.
- `ALBION_DEEPFILTER_BIN` / `ALBION_DEEPFILTER_PYTHON` — путь к DeepFilterNet CLI/python (если используется внешний venv).

### 7.3 Рекомендованная production-схема
- Запуск под `systemd`.
- Reverse proxy (nginx) при внешнем доступе.
- Ограничение доступа к UI (локальная сеть/VPN/аутентификация на прокси).
- Отдельный том для `data/` и `models/`.

## 8. Ограничения и замечания

- Качество диаризации зависит от качества записи, перекрытия речи, шума и числа спикеров.
- Nemotron автоматически определяет спикеров (параметр числа спикеров в UI для него не применяется).
- `large-v3` на длинных шумных записях может деградировать по пунктуации; `large-v3-turbo` обычно стабильнее по скорости/читаемости.
- Шумоподавление может улучшать или ухудшать результат в зависимости от записи (поэтому опция выключаемая).
- HF token — секрет: хранить только локально (`data/secrets.json`), не логировать и не коммитить.

## 9. Проверка после развертывания

1. `GET /api/health` возвращает `status=ok`.
2. `GET /api/models` показывает доступные движки/модели.
3. Загрузка короткого файла -> старт -> получение сегментов -> статус `completed`.
4. Экспорт TXT/DOCX/PDF.
5. Перезапуск сервера: задания/результаты сохраняются в SQLite.
