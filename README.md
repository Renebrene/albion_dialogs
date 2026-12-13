# АЛЬБИОН: Расшифровка диалогов

**Audio transcription web application** — распознавание речи с помощью Whisper и Ollama.

Russian UI. Persistent server-side job history. Pause / stop / restart. Settings per job. Export to TXT / DOCX / PDF. Multiple audio & video formats. Frontend + backend separated. CPU reliable; CUDA supported (auto-detects CUDA 12 cuBLAS, e.g. bundled with Ollama).

## Run

```bash
cd albion_dialogs
python3 app.py
```

Web interface: **http://localhost:5005** (also accessible on local network IP, port 5005)

Dependencies (typical): `flask`, `faster-whisper`, `torch`, `python-docx`, `reportlab`, `ollama`, `ffmpeg`. Speech-to-text engine `faster-whisper`, audio decoding `ffmpeg`, optional Ollama server.

### Docker (GPU или CPU)

```bash
cp .env.example .env
docker compose up -d --build                            # GPU
docker compose -f docker-compose.cpu.yml up -d --build  # CPU
# или одной командой (сам выберет GPU/CPU): scripts/docker_deploy.sh
```

- `Dockerfile` собирает образ на CUDA 12.4 + cuDNN 9 (GPU) или `python:3.12-slim` (CPU), Python 3.12, ffmpeg.
- `./data` монтируется для базы, настроек и аудио; `./models` — кэш Whisper/диаризации/Hugging Face.
- Порт снаружи задаётся `ALBION_PORT` в `.env` (внутри всегда 5005).
- Токены и часовой пояс — тоже в `.env`; секреты в образ не попадают (`.dockerignore`).
- Опциональные Nemotron и DeepFilterNet в образ не входят.
- Полная инструкция, резервное копирование и частые проблемы: **[DEPLOY.md](DEPLOY.md)**.


## Features

### Transcription
- **Models**: faster-whisper `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`
- **Defaults**: `large-v3-turbo`, Russian language, `cuda` / `int8`, VAD on, Nemotron diarization, results streamed in parts (SSE)
- **Ollama**: local models list + two-stage pipeline (Whisper → Ollama cleanup/format); transcription + content understanding
- **Settings**: language (auto/ru/en/es/de/fr), device CPU/CUDA, compute type int8/float16/float32, VAD, **comment for model**, job name
- **Supported formats**: any audio/video container ffmpeg can decode (wav, mp3, m4a, flac, ogg/opus, wma, mp4, mov, mkv, webm, …)

### Jobs list (persistent)
Server stores state in `data/albion_dialogs.db` (SQLite); uploaded files in `data/uploads/`. Survives page reloads and browser sessions. Restore settings across reloads.

**Per job**:
- name (custom name or original filename)
- start / restart, pause, stop
- **status dot**: red=error, orange blinking=in progress, orange solid=paused, green=done, gray=stopped/ready
- **settings popup**: name, comment for model, engine, model, language, device, compute type, VAD; **save** or **save + restart**
- **download**: TXT / DOCX / PDF
- **preview**: under list for selected job
- original uploaded file download
- **restart**: re-run saved original file; re-do with changed settings + comments

### Pause / stop
- per-job + active controls
- `POST /api/transcribe_control` `{job_id, action}` — `pause` | `resume` | `stop` | `status`
- faster-whisper segments check pause/stop between chunks; partial transcription kept; `stopped` flag returned

### API
- `GET /`
- `GET /api/health`
- `GET /api/models`
- `POST /api/transcribe` (multipart: file, model, language, device, compute_type, vad_filter, comments, job_name, job_id, use_ollama, ollama_model)
- `POST /api/transcribe_stream` (SSE segment/done/error; `stopped`, `job_id`)
- `POST /api/transcribe_control`
- `POST /api/export` (JSON text → txt/docx/pdf; comments prepended)
- `GET /api/jobs?limit=N`
- `GET /api/jobs/<id>`
- `GET /api/jobs/<id>/file`
- `GET /api/jobs/<id>/export?format=txt|docx|pdf`
- `POST /api/jobs/<id>/settings`
- `POST /api/jobs/<id>/rerun`

## Recommended models

### Whisper
- `large-v3` (int8 or float32; best accuracy incl. Russian; ~3GB VRAM int8)
- `large-v3-turbo` (int8 ~1.6GB VRAM; 3-4x faster; slight quality tradeoff)
- `medium` — good compromise for Russian
- GTX 3060 12GB recommended

### Ollama
- `qwen3-vl:8b` — multimodal cleanup + formatting
- `yandexgpt5-lite:8b` — Russian-focused
- `lfm3-omni`, `lfm3-audio`, `mannix/whisper`, `nemotron3` — where supported by Ollama version

## Notes
- Comments for a job are saved per job in settings and passed to Whisper `initial_prompt`, Ollama context, on restart.
- **Privacy**: files stay on your computer; nothing leaves your machine unless you choose remote Ollama models.
- **CUDA**: app tries to locate `libcublas.so.12`, `libcublasLt.so.12`, `libcudart.so.12` (incl. `/usr/local/lib/ollama/cuda_v12`) and preload them; falls back to CPU when CUDA can't init.
- **Project layout**: `app.py` backend, `templates/index.html` frontend, `static/`, `data/`, `README.md`.


## Speaker diarization
- **Per-speaker output**: completed/stopped result is rendered as `Спикер 1: ...`, `Спикер 2: ...`, contiguous blocks.
- Uses **sherpa-onnx** diarization (no Hugging Face token); models are downloaded on first use into `models/diarization/`.
- Diarization models are NOT committed; `models/` is gitignored. Falls back to raw transcription if diarization can't run.
- Real-time streaming shows raw segments; final `done` result replaces it with speaker-separated transcript.

## Storage, conversion and retention

- Any audio/video file is accepted (validated by content, not extension); hard limit `max_upload_mb` (default 1024 MB).
- Video containers are never stored: the best audio track is extracted with ffmpeg and converted to a FLAC master (16 kHz mono) in `data/storage/source/`.
- Downloadable processed audio is always MP3 320 kbps stereo; source download returns the FLAC master.
- Artifacts are tracked in the `artifacts` table with TTL: source 7 days, result MP3 3 days, transcripts 180 days (all configurable in `/settings`).
- Retention runs hourly and can be triggered from `/settings` («Очистить истёкшее сейчас»). Expired source removes the job from the list but keeps the transcript.
- Optional Albion Disk backend (`storage_backend=albion`): FLAC/MP3 are uploaded in the background via integration API v1, downloaded through the server when local files are gone, and deleted remotely when TTL expires.

## Jobs + persistence details
- **Multiple uploads** at once; uploaded jobs are added to list; **no auto-start** - transcription starts only when per-job start is pressed.
- Per-job name (default = original filename, editable); uploaded file name, upload date+time, size (MB), duration (m:ss).
- **Pause/start** combined toggle + separate **stop**; per-job pause + stop + restart + re-do with changed settings + comment.
- **Pause + stop**: partial transcription is output and saved; `stopped` flag; status `stopped`.
- **Hard stop**: transcription runs in a separate worker process; `stop` kills the worker immediately (`terminate`, then `kill` fallback), closes output, frees model/GPU resources, returns + persists partial transcription; `stopped`, `transcription archive`, `result`, `renderJobs` update.
- Pause halts worker scheduling between chunks/segments; resume continues; stop wakes paused processing and terminates it.
- **Delete selected**: removes job + original file; transcription remains in persistent archive.
- **Old transcriptions** (footer right): full transcription archive, incl. jobs whose original file was removed.
- **Footer**: model, system load (CPU/RAM/GPU), status; **right**: old transcriptions + app defaults.
- **App defaults** (footer settings): model type, model, language (`ru`), device (`cuda`), compute type (`float32`), VAD, streaming where supported, comment, name. Saved server-side `data/settings.json`.
- **CUDA OOM recovery**: retry `cuda float32` → `cuda int8` → `cpu float32`, release Ollama GPU memory on OOM; last-resort CPU retry for streaming.
- **CUDA 12** runtime libraries (incl. Ollama `cuda_v12`) are preloaded when available; otherwise CPU fallback.


### Per-job speaker diarization controls
- **num_speakers**: `-1`/empty = auto; positive integer = fixed speaker count;
- **diarization_threshold**: clustering sensitivity (default `0.5`); test `0.3` / `0.5` / `0.7`;
- env defaults: `ALBION_NUM_SPEAKERS`, `ALBION_DIARIZATION_THRESHOLD`, `ALBION_DIARIZATION_MIN_ON`, `ALBION_DIARIZATION_MIN_OFF`;
- diarization cache is keyed by clustering params.

### Tested on `00 (1)`
- ~17 min mono/denoised `00 (1)`;
- tested `tiny`, `large-v3-turbo`, `large-v3`, `num_speakers=2/3/4`, `num_speakers=-1`, `threshold=0.3/0.5/0.7`, VAD, Russian, CPU + CUDA int8;
- `large-v3-turbo` + CUDA int8 + VAD is recommended for speed;
- `large-v3` + CUDA int8 is recommended when accuracy > speed; CPU reliable fallback;
- speaker separated output generated; on difficult dialogue attribution varies with clustering; explicit `num_speakers` helps if count is known.


### Stronger no-token diarization embedding (optional)
```bash
mkdir -p models/diarization
curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_large_sv_zh-cn_3dspeaker_16k.onnx \
  -o models/diarization/3dspeaker_eres2net_large_16k.onnx
ALBION_DIARIZATION_EMBEDDING_MODEL="$PWD/models/diarization/3dspeaker_eres2net_large_16k.onnx" python3 app.py
```
- `ALBION_DIARIZATION_EMBEDDING_MODEL` can point to any sherpa-onnx speaker embedding `.onnx`.
- `3dspeaker_eres2net_large_16k.onnx` downloaded + smoke-tested; produces larger speaker blocks on sample; **accuracy not guaranteed**, language/domain matching matters.
- `nemo_en_titanet_large.onnx`, Wespeaker ResNet, CAM++ etc. from sherpa-onnx `speaker-recongition-models` can also be tested.
- **Stronger `pyannote/speaker-diarization-3.1`, WhisperX + pyannote, NeMo**: install separately; `pyannote/speaker-diarization-3.1` requires HF token + accepting model conditions; no token provided.

### `pyannote/speaker-diarization-3.1` + HF token
- `pip install pyannote.audio` (also in `requirements.txt`); package `pyannote.audio` **4.2.0** installed + verified import.
- **App settings (footer → Настройки):** `Hugging Face token`, type `hf_...`, press separate **“Сохранить HF token”**. Clear with **“Удалить token”**.
- Token is **server-side only**, stored runtime `data/secrets.json`, permissions `600`, **not** returned to browser, **not** written to `settings.json`, **not** printed, **not** committed. `.gitignore` excludes `.env`, `data/`, `secrets.json`.
- Env alternatives `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HUGGINGFACE_HUB_TOKEN`.
- Get token `https://huggingface.co/settings/tokens` (Read); accept `https://huggingface.co/pyannote/speaker-diarization-3.1` + linked component conditions.
- API `POST /api/settings/hf-token` `{token}`; `POST /api/settings/hf-token/clear`; `GET /api/settings/hf-token/status`; GET `/api/settings` only `hf_token_set`, `hf_token_source`, no secret.
- Select **diarization engine = `pyannote/speaker-diarization-3.1`**; or `ALBION_DIARIZATION_ENGINE=pyannote`.
- Requires `HF_TOKEN` + accepted model terms. `num_speakers` = `num_clusters`; `num_speakers=-1` auto. `diarization_threshold` is sherpa-only.
- diarization runs CPU by default; `ALBION_DIARIZATION_DEVICE=cuda` optional (watch GPU memory).

### Playwright test `pyannote/speaker-diarization-3.1`
```bash
cd albion_dialogs
npm install playwright
npx playwright install chromium
```

**Step 1 — first run, no token yet:**
```bash
node tests/test_pyannote_playwright.js
```
Playwright opens HF `pyannote/speaker-diarization-3.1`; screenshot `/tmp/pyannote_speaker_diarization_3_1.png`. Persistent browser profile `~/.cache/albion-dialogs-hf-chromium`.  
**You** log in + accept `pyannote/speaker-diarization-3.1` + linked component terms; create **Read** token `https://huggingface.co/settings/tokens`. Do not paste token into chat/logs/commits.

**Step 2 — real-audio test:**
```bash
export HF_TOKEN=hf_...
export ALBION_TEST_AUDIO=/path/to/real_speech.wav   # one- or multi-speaker real audio
export ALBION_DIARIZATION_DEVICE=cpu                 # or cuda if VRAM allows
# export ALBION_ACCEPT_MODEL_TERMS=1                # optional: Playwright tries to click agree/accept
node tests/test_pyannote_playwright.js
```
or `PLAYWRIGHT_HEADLESS=1` for headless; default opens browser for login + terms. 

Output prints real diarization `start/end/speaker`. Failure states distinguish `HF_TOKEN not provided`, HF login/conditions/token, download, CUDA vs CPU.

**Inside app:** paste token in footer **Настройки → Hugging Face token → Сохранить HF token**; select diarization **`pyannote/speaker-diarization-3.1`**; choose `num_speakers`; run transcription. 

### NVIDIA Nemotron-3-Diarization backend (optional)
Uses tested **ungated** `nvidia/Nemotron-3-Diarization` + `Nemotron-3-Diarization.nemo`, `SortformerEncLabelModel`, up to 8 speakers, streaming/offline; renders `Спикер 1`, `Спикер 2`, ...

**Default backend in this app:** `diarization_engine = nemotron`, `model = large-v3-turbo` (best long-form Russian results in tests on 17- and 48-minute dialogues).

```bash
# separate venv (main Faster-Whisper env untouched)
uv venv nemo-speech-venv --python 3.12
uv pip install --python nemo-speech-venv/bin/python Cython packaging
uv pip install --python nemo-speech-venv/bin/python '/path/to/NVIDIA-NeMo/Speech[asr]'

mkdir -p models/nemotron_diarization
python3 - <<'PYEOF'
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='nvidia/Nemotron-3-Diarization',
    filename='Nemotron-3-Diarization.nemo',
    local_dir='models/nemotron_diarization',
)
PYEOF
```

The app auto-detects `./nemo-speech-venv/bin/python`; env overrides:
```bash
export ALBION_NEMOTRON_PYTHON="$PWD/nemo-speech-venv/bin/python"
export ALBION_NEMOTRON_MODEL="$PWD/models/nemotron_diarization/Nemotron-3-Diarization.nemo"
export ALBION_NEMOTRON_TIMEOUT=3600
```
Select **diarization engine = `NVIDIA Nemotron-3`** in **Настройки по умолчанию** or in per-job **Настройки**. Availability is reported by `/api/models`.
If the Nemotron runtime is missing, the app logs a warning and falls back to **sherpa-onnx** automatically.

**Which repo?** NVIDIA **NeMo-Speech.cpp** lightweight runtime (`nemo-speech diarize`, `nemo-speech transcribe --diarize`) or **NVIDIA NeMo Speech** (`nemo-toolkit[asr]`, `SortformerEncLabelModel`); **not** wrong legacy `nemo-toolkit[asr]` runtime lacking `rope`. 
**Tested** `nemo-speech-venv`, Python 3.12, NeMo Speech + `.nemo`, `SortformerEncLabelModel` on full `часть1` (17 min: 4 speakers, 45 s) and `часть2` (48 min: 4 speakers, 136 s). `num_speakers` is ignored for `nemotron` — it detects speakers automatically (up to 8).

### Шумоподавление (опционально, перед ASR/диаризацией)

В настройках по умолчанию и в настройках задания есть выбор `noise_reduction`:

- `off` — без очистки (по умолчанию).
- `spectral` — NumPy-only спектральный NR, портированный из `workspace/audio_cleanup/scripts/denoise.py` (Wiener + подавление шороха/контактных ударов). Работает сразу, без доп. моделей.
- `deepfilter` — DeepFilterNet (`pip install deepfilternet`). Нужна установка; модель скачивается при первом запуске.

Очистка применяется к временной 16 kHz mono WAV-копии; оригинал не меняется. Для чистых записей оставляйте `off`.
