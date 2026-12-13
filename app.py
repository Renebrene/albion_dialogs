#!/usr/bin/env python3
"""АЛЬБИОН: Расшифровка диалогов - Flask-based audio transcription web application.

Features:
- Multiple Whisper model selection (tiny, base, small, medium, large-v3, large-v3-turbo)
- Ollama model integration for multimodal transcription
- Audio/video format support via ffmpeg
- Text export to TXT, DOCX, PDF
- VAD (voice activity detection) for noise reduction
- Comments field for pre-processing notes
- Device selection (CPU/CUDA)
"""

import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any

import torch


def setup_cuda_libraries() -> None:
    """Make CUDA 12 runtime libraries discoverable + preload them.
    
    CTranslate2 needs libcublas/libcublasLt/libcudart for CUDA. If they aren't
    on the system loader path, try known bundled locations (e.g. Ollama's
    cuda_v12) and preload with ctypes.
    """
    try:
        import ctypes
    except Exception:
        return
    
    lib_dirs = [
        os.environ.get("CUDA_LIBRARY_PATH", ""),
        "/usr/local/lib/ollama/cuda_v12",
        "/usr/local/lib/ollama/cuda_v11",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/lib",
        os.path.expanduser("~/.local/lib/python3.12/site-packages/nvidia/cublas/lib"),
        os.path.expanduser("~/.local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"),
    ]
    
    wanted_libs = ["libcublasLt.so.12", "libcublas.so.12", "libcudart.so.12"]
    
    for directory in lib_dirs:
        if not directory or not os.path.isdir(directory):
            continue
        # Help loader find dependencies
        os.environ["LD_LIBRARY_PATH"] = directory + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        
        loaded_any = False
        for lib_name in wanted_libs:
            lib_path = os.path.join(directory, lib_name)
            if not os.path.exists(lib_path):
                continue
            try:
                ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                loaded_any = True
            except OSError:
                pass
        if loaded_any:
            break


setup_cuda_libraries()

import faster_whisper
import ctranslate2
from flask import (
    Flask,
    render_template,
    request,
    send_file,
    jsonify,
    abort,
    Response,
    stream_with_context,
)
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

# Optional Ollama integration
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

# Optional docx export
try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# Optional PDF export (we'll use weasyprint or reportlab, or just generate simple PDF)
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas as pdfcanvas
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# Configuration
APP_PORT = int(os.environ.get("ALBION_PORT", "5005"))  # Low-traffic port
APP_HOST = os.environ.get("ALBION_HOST", "0.0.0.0")
MAX_CONTENT_LENGTH = 5 * 1024 * 1024 * 1024  # 5 GB max upload (large audio/video)

# Allowed extensions
ALLOWED_EXTENSIONS = {
    "wav", "mp3", "m4a", "flac", "ogg", "wma", "avi", "mp4", "mov", "mkv",
    "webm", "flv", "wmv", "3gp"
}

# Whisper model sizes available
WHISPER_MODELS = [
    "tiny",
    "base", 
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
]

# Ollama models available (will be fetched at runtime)
ollama_models: list = []

# Active transcription jobs registry (job_id -> {state, stop, created})
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

# GPU concurrency guard: one Whisper worker at a time (prevents VRAM OOM from
# parallel large-model jobs); extra jobs wait in SSE status "queue".
_GPU_SEMAPHORE = threading.Semaphore(1)
_SYSTEM_CACHE: Dict[str, Any] = {"at": 0.0, "data": None}


def _sweep_temp_dir(max_age_sec: int = 3600) -> None:
    """Remove stale export temp files (older than max_age_sec)."""
    try:
        now = time.time()
        for p in TEMP_DIR.glob("*"):
            try:
                if p.is_file() and now - p.stat().st_mtime > max_age_sec:
                    p.unlink()
            except Exception:
                pass
    except Exception:
        pass


# ---------- Persistent model pool (preload / Start auto-load) ----------
_MODEL_POOL: Dict[str, Any] = {
    "process": None, "ctx": None, "cmd_q": None, "result_q": None,
    "loaded_key": None, "loading": False, "active_job_id": None,
    "lock": threading.Lock(), "job_queues": {}, "load_event": None,
    "load_error": None, "dispatcher": None,
}
_PRELOAD_TIMER: Dict[str, Any] = {"timer": None, "expires_at": None}
UNLOAD_DELAY_SEC = 300


def _pool_is_running() -> bool:
    p = _MODEL_POOL.get("process")
    return bool(p is not None and p.is_alive())


def _pool_dispatcher():
    result_q = _MODEL_POOL.get("result_q")
    while result_q is not None:
        try:
            msg = result_q.get(timeout=1)
        except Exception:
            if not _pool_is_running():
                return
            continue
        if not msg:
            continue
        if msg[0] == "loaded":
            _MODEL_POOL["loaded_key"] = msg[1] if len(msg) < 3 or msg[2] is None else None
            _MODEL_POOL["load_error"] = msg[2] if len(msg) > 2 else None
            ev = _MODEL_POOL.get("load_event")
            if ev is not None:
                ev.set()
            continue
        if len(msg) >= 2:
            with _MODEL_POOL["lock"]:
                q = _MODEL_POOL["job_queues"].get(msg[1])
            if q is not None:
                try:
                    q.put(msg)
                except Exception:
                    pass


def _ensure_model_pool() -> bool:
    with _MODEL_POOL["lock"]:
        if _pool_is_running():
            return True
        try:
            import multiprocessing as _mp
            try:
                ctx = _mp.get_context("forkserver")
            except ValueError:
                ctx = _mp.get_context("spawn")
            from transcribe_worker import persistent_worker_main
            cmd_q = ctx.Queue()
            result_q = ctx.Queue()
            proc = ctx.Process(target=persistent_worker_main, args=(cmd_q, result_q), daemon=True)
            proc.start()
            _MODEL_POOL.update({
                "process": proc, "ctx": ctx, "cmd_q": cmd_q, "result_q": result_q,
                "loaded_key": None, "active_job_id": None,
            })
            t = threading.Thread(target=_pool_dispatcher, daemon=True)
            _MODEL_POOL["dispatcher"] = t
            t.start()
            return True
        except Exception as e:
            app.logger.warning(f"Model pool start failed: {e}")
            return False


def _cancel_unload_timer():
    t = _PRELOAD_TIMER.get("timer")
    if t is not None:
        try:
            t.cancel()
        except Exception:
            pass
    _PRELOAD_TIMER["timer"] = None
    _PRELOAD_TIMER["expires_at"] = None


def _unload_models_now():
    _cancel_unload_timer()
    proc = _MODEL_POOL.get("process")
    cmd_q = _MODEL_POOL.get("cmd_q")
    if proc is not None and proc.is_alive():
        try:
            if cmd_q is not None:
                cmd_q.put(("shutdown",))
        except Exception:
            pass
        try:
            proc.join(timeout=5)
        except Exception:
            pass
        if proc.is_alive():
            try:
                _terminate_process(proc)
            except Exception:
                pass
    with _MODEL_POOL["lock"]:
        _MODEL_POOL["process"] = None
        _MODEL_POOL["cmd_q"] = None
        _MODEL_POOL["result_q"] = None
        _MODEL_POOL["loaded_key"] = None
        _MODEL_POOL["loading"] = False
        _MODEL_POOL["active_job_id"] = None
        _MODEL_POOL["job_queues"] = {}


def _schedule_unload(delay_sec: int = UNLOAD_DELAY_SEC):
    _cancel_unload_timer()
    timer = threading.Timer(delay_sec, _unload_models_now)
    timer.daemon = True
    timer.start()
    _PRELOAD_TIMER["timer"] = timer
    _PRELOAD_TIMER["expires_at"] = time.time() + delay_sec


def _preload_status() -> Dict[str, Any]:
    loaded = bool(_pool_is_running() and _MODEL_POOL.get("loaded_key"))
    return {
        "loaded": loaded,
        "loading": bool(_MODEL_POOL.get("loading")),
        "running": _pool_is_running(),
        "model_key": list(_MODEL_POOL["loaded_key"]) if _MODEL_POOL.get("loaded_key") else None,
        "active_job_id": _MODEL_POOL.get("active_job_id"),
        "scheduled_unload_at": _PRELOAD_TIMER.get("expires_at"),
        "error": _MODEL_POOL.get("load_error"),
    }

# Initialize Flask app
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

# Ensure temp directory exists.
# NOTE: deterministic path (not mkdtemp) - spawn worker children re-import this
# module per job; mkdtemp leaked an empty directory on every import.
TEMP_DIR = Path(os.environ.get("ALBION_TEMP_DIR", str(Path(tempfile.gettempdir()) / "albion_dialogs_tmp")))
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Persistent server-side job storage ----------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "albion_dialogs.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
INBOX_DIR = UPLOADS_DIR / "inbox"
INBOX_DIR.mkdir(parents=True, exist_ok=True)
SOURCE_DIR = DATA_DIR / "storage" / "source"
SOURCE_DIR.mkdir(parents=True, exist_ok=True)

# Processed-audio results (MP3 320 kbps stereo), one per job
RESULT_AUDIO_DIR = DATA_DIR / "result_audio"
RESULT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def _result_mp3_path(job_id: str) -> Path:
    return RESULT_AUDIO_DIR / f"{job_id}.mp3"


def _ensure_result_mp3(job_id: str, src_path: str) -> Path:
    """Render/store the downloadable result MP3 (320 kbps stereo) for a job."""
    from denoise_audio import to_mp3_320_stereo
    dst = _result_mp3_path(job_id)
    to_mp3_320_stereo(src_path, str(dst))
    try:
        _ttl_days = int(get_app_defaults().get("result_ttl_days", 3))
    except Exception:
        _ttl_days = 3
    _expires = time.time() + (_ttl_days * 86400 if _ttl_days > 0 else 3600)
    try:
        _size = dst.stat().st_size if dst.exists() else 0
    except Exception:
        _size = 0
    _register_artifact(
        job_id, "result_mp3", str(dst), "mp3",
        size_bytes=_size, sample_rate=44100, channels=2, bitrate=320000,
        expires_at=_expires, replace_kind=True,
    )
    try:
        with _db_connect() as _conn:
            _artifact_row = _conn.execute(
                "SELECT id FROM artifacts WHERE job_id = ? AND kind = 'result_mp3' AND deleted_at IS NULL"
                " ORDER BY created_at DESC LIMIT 1", (job_id,)
            ).fetchone()
    except Exception:
        _artifact_row = None
    if _artifact_row:
        _job = get_job_record(job_id) or {}
        _disp = (_job.get("name") or _job.get("filename") or job_id).strip()
        _disp = f"{Path(_disp).stem}.mp3"
        _enqueue_albion_upload(_artifact_row["id"], str(dst), _disp, _ttl_days)
    return dst


def _apply_loudness_if_enabled(src_path: str, enabled: bool, work_dir: str):
    """Return (path_to_use, temp_path_or_None) after optional loudnorm step."""
    if not enabled:
        return src_path, None
    from denoise_audio import normalize_loudness
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    dst = str(work / f"{Path(src_path).stem}.loudnorm.wav")
    normalize_loudness(src_path, dst)
    return dst, dst


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _register_artifact(job_id: str, kind: str, storage_path: str, fmt: str,
                       size_bytes: int = 0, sha256: str = "", display_name: str = "",
                       sample_rate: Optional[int] = None, channels: Optional[int] = None,
                       bitrate: Optional[int] = None, expires_at: Optional[float] = None,
                       replace_kind: bool = False, artifact_id: Optional[str] = None) -> str:
    """Insert an artifact row; optionally replaces previous live rows of same kind."""
    artifact_id = artifact_id or str(uuid.uuid4())
    try:
        with _db_connect() as conn:
            if replace_kind:
                conn.execute(
                    "DELETE FROM artifacts WHERE job_id = ? AND kind = ?",
                    (job_id, kind),
                )
            conn.execute(
                """INSERT INTO artifacts (
                    id, job_id, kind, format, sample_rate, channels, bitrate,
                    size_bytes, sha256, storage, storage_path, display_name,
                    created_at, expires_at, deleted_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (artifact_id, job_id, kind, fmt, sample_rate, channels, bitrate,
                 int(size_bytes or 0), sha256 or "", "local", storage_path,
                 display_name or "", time.time(), expires_at, None),
            )
            conn.commit()
    except Exception as e:
        app.logger.warning(f"Artifact registration failed: {e}")
    return artifact_id


def _ingest_to_source_flac(src_path: str, display_name: str = ""):
    """Probe media, extract best audio track, convert to FLAC 16k mono master.

    Returns (artifact_id_without_registration_path, flac_path, duration, sha256, size).
    Raises ValueError with user-facing message when no audio stream / invalid media.
    Caller registers the artifact row after job creation and deletes the inbox file.
    """
    import subprocess
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_streams", "-of", "json", src_path],
        capture_output=True, text=True, timeout=60,
    )
    if probe.returncode != 0:
        raise ValueError("Invalid audio/video file")
    try:
        streams = (json.loads(probe.stdout or "{}") or {}).get("streams") or []
    except Exception:
        streams = []
    if not any(s.get("codec_type") == "audio" for s in streams):
        raise ValueError("Файл не содержит аудиодорожки")
    artifact_id = str(uuid.uuid4())
    dst = SOURCE_DIR / f"{artifact_id}.flac"
    conv = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src_path,
         "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "flac", str(dst)],
        capture_output=True, text=True, timeout=7200,
    )
    if conv.returncode != 0 or not dst.exists():
        raise ValueError("Не удалось извлечь/конвертировать аудио: " + (conv.stderr or "")[-300:])
    duration = get_media_duration(str(dst))
    size = dst.stat().st_size if dst.exists() else 0
    sha = _sha256_file(str(dst)) if size else ""
    return artifact_id, str(dst), duration, sha, size


def _max_upload_bytes() -> int:
    try:
        mb = int(get_app_defaults().get("max_upload_mb", 1024))
    except Exception:
        mb = 1024
    return max(16, mb) * 1024 * 1024


def _check_upload_size(path: Path) -> int:
    """Return file size; raise ValueError when it exceeds the configured limit."""
    size = path.stat().st_size if path.exists() else 0
    limit = _max_upload_bytes()
    if size > limit:
        path.unlink(missing_ok=True)
        raise ValueError(
            f"Файл слишком большой: {size / 1048576:.1f} МБ (лимит {limit // 1048576} МБ)"
        )
    if size == 0:
        path.unlink(missing_ok=True)
        raise ValueError("Пустой файл")
    return size


def _store_upload_as_source(job_id: str, inbox_path: Path, original_filename: str):
    """Convert an inbox upload into the FLAC source master and register it.

    Returns (flac_path, duration, original_size). The inbox file is removed.
    """
    original_size = inbox_path.stat().st_size if inbox_path.exists() else 0
    artifact_id, flac_path, duration, sha, flac_size = _ingest_to_source_flac(
        str(inbox_path), original_filename
    )
    try:
        inbox_path.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        ttl_days = int(get_app_defaults().get("source_ttl_days", 7))
    except Exception:
        ttl_days = 7
    _register_artifact(
        job_id, "source", flac_path, "flac",
        size_bytes=flac_size, sha256=sha, display_name=original_filename,
        sample_rate=16000, channels=1,
        expires_at=time.time() + max(1, ttl_days) * 86400,
        replace_kind=True,
        artifact_id=artifact_id,
    )
    _enqueue_albion_upload(artifact_id, flac_path, original_filename, ttl_days)
    return flac_path, duration, original_size


def _purge_job_artifacts(job_id: str) -> None:
    """Delete local files and mark artifact rows of a removed job."""
    try:
        with _db_connect() as conn:
            rows = conn.execute(
                "SELECT id, storage, storage_path, remote_id FROM artifacts WHERE job_id = ? AND deleted_at IS NULL",
                (job_id,),
            ).fetchall()
            for row in rows:
                if (row["storage"] or "local") == "local" and row["storage_path"]:
                    try:
                        Path(row["storage_path"]).unlink(missing_ok=True)
                    except OSError:
                        pass
                if row["remote_id"]:
                    _albion_delete(row["remote_id"])
            conn.execute(
                "UPDATE artifacts SET deleted_at = ? WHERE job_id = ? AND deleted_at IS NULL",
                (time.time(), job_id),
            )
            conn.commit()
    except Exception as e:
        app.logger.warning(f"Artifact purge failed for {job_id}: {e}")


def cleanup_expired_storage() -> dict:
    """Retention worker: remove expired inbox files, artifacts and transcripts."""
    now = time.time()
    stats = {"inbox": 0, "artifacts": 0, "transcripts": 0, "jobs": 0}

    # 1. Abandoned inbox uploads (failed conversion) live at most 1 day
    try:
        for path in INBOX_DIR.glob("*.inbox"):
            try:
                if now - path.stat().st_mtime > 86400:
                    path.unlink(missing_ok=True)
                    stats["inbox"] += 1
            except OSError:
                pass
    except Exception:
        pass

    # 2. Expired artifacts (source / result MP3 / working)
    expired = []
    try:
        with _db_connect() as conn:
            expired = conn.execute(
                "SELECT * FROM artifacts WHERE deleted_at IS NULL AND expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            ).fetchall()
    except Exception as e:
        app.logger.warning(f"Retention artifact scan failed: {e}")

    for row in expired:
        try:
            if (row["storage"] or "local") == "local" and row["storage_path"]:
                Path(row["storage_path"]).unlink(missing_ok=True)
            if row["remote_id"]:
                _albion_delete(row["remote_id"])
            with _db_connect() as conn:
                conn.execute("UPDATE artifacts SET deleted_at = ? WHERE id = ?", (now, row["id"]))
                conn.commit()
            stats["artifacts"] += 1
        except Exception as e:
            app.logger.warning(f"Retention artifact delete failed: {e}")
        if row["kind"] == "source":
            # Source expired: the job disappears from the main list, transcript stays
            job_id = row["job_id"]
            try:
                _job = get_job_record(job_id)
                if _job and (_job.get("result") or "").strip():
                    archive_transcription(job_id, source_deleted=True, file_deleted=True)
            except Exception:
                pass
            _purge_job_artifacts(job_id)
            try:
                _result_mp3_path(job_id).unlink(missing_ok=True)
            except OSError:
                pass
            try:
                with _db_connect() as conn:
                    conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                    conn.execute(
                        "UPDATE transcriptions SET file_deleted = 1, source_deleted = 1 WHERE id = ?",
                        (job_id,),
                    )
                    conn.commit()
                stats["jobs"] += 1
            except Exception as e:
                app.logger.warning(f"Retention job cleanup failed: {e}")

    # 3. Expired transcripts (text)
    try:
        with _db_connect() as conn:
            cur = conn.execute(
                "DELETE FROM transcriptions WHERE expires_at IS NOT NULL AND expires_at < ?",
                (now,),
            )
            conn.commit()
            stats["transcripts"] = cur.rowcount or 0
    except Exception as e:
        app.logger.warning(f"Retention transcript cleanup failed: {e}")

    return stats


def _start_retention_worker(interval: float = 3600.0) -> None:
    """Start hourly retention cleanup in a daemon thread (main process only)."""
    import threading

    def loop():
        while True:
            try:
                stats = cleanup_expired_storage()
                if any(stats.values()):
                    app.logger.info(f"Retention sweep: {stats}")
            except Exception as e:
                app.logger.warning(f"Retention sweep failed: {e}")
            time.sleep(interval)

    threading.Thread(target=loop, name="albion-retention", daemon=True).start()


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.lower() in ("1", "true", "yes", "on")
    return bool(value)


def _db_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create jobs table if it doesn't exist."""
    with _db_connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL DEFAULT '',
                stored_path TEXT NOT NULL DEFAULT '',
                size INTEGER NOT NULL DEFAULT 0,
                duration REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'uploaded',
                created_at REAL NOT NULL DEFAULT 0,
                started_at REAL,
                finished_at REAL,
                error TEXT NOT NULL DEFAULT '',
                result TEXT NOT NULL DEFAULT '',
                comments TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT 'auto',
                device TEXT NOT NULL DEFAULT 'cpu',
                compute_type TEXT NOT NULL DEFAULT 'int8',
                vad_filter INTEGER NOT NULL DEFAULT 1,
                whisper_model TEXT NOT NULL DEFAULT 'large-v3-turbo',
                ollama_model TEXT NOT NULL DEFAULT '',
                use_ollama INTEGER NOT NULL DEFAULT 0,
                stopped INTEGER NOT NULL DEFAULT 0,
                settings TEXT NOT NULL DEFAULT '{}'
            )
        """)
        # Migration: add columns to existing tables
        existing_cols = [row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()]
        if "name" not in existing_cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN name TEXT NOT NULL DEFAULT ''")
        if "duration" not in existing_cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN duration REAL NOT NULL DEFAULT 0")
        
        # Persistent transcription archive (independent of current jobs list)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transcriptions (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL DEFAULT '',
                name TEXT NOT NULL DEFAULT '',
                filename TEXT NOT NULL DEFAULT '',
                result TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                language TEXT NOT NULL DEFAULT 'auto',
                created_at REAL NOT NULL DEFAULT 0,
                finished_at REAL,
                file_deleted INTEGER NOT NULL DEFAULT 0,
                source_deleted INTEGER NOT NULL DEFAULT 0,
                settings TEXT NOT NULL DEFAULT '{}',
                expires_at REAL
            )
        """)
        tr_cols = [row[1] for row in conn.execute("PRAGMA table_info(transcriptions)").fetchall()]
        if "expires_at" not in tr_cols:
            conn.execute("ALTER TABLE transcriptions ADD COLUMN expires_at REAL")

        # File artifacts: source audio / result MP3 with per-artifact TTL
        conn.execute("""
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL DEFAULT '',
                kind TEXT NOT NULL DEFAULT '',
                format TEXT NOT NULL DEFAULT '',
                sample_rate INTEGER,
                channels INTEGER,
                bitrate INTEGER,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                sha256 TEXT NOT NULL DEFAULT '',
                storage TEXT NOT NULL DEFAULT 'local',
                storage_path TEXT NOT NULL DEFAULT '',
                display_name TEXT NOT NULL DEFAULT '',
                created_at REAL,
                expires_at REAL,
                deleted_at REAL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_artifacts_job ON artifacts(job_id)")
        art_cols = [row[1] for row in conn.execute("PRAGMA table_info(artifacts)").fetchall()]
        for _col, _decl in (
            ("sync_status", "TEXT NOT NULL DEFAULT 'local'"),
            ("remote_id", "TEXT NOT NULL DEFAULT ''"),
            ("remote_url", "TEXT NOT NULL DEFAULT ''"),
        ):
            if _col not in art_cols:
                conn.execute(f"ALTER TABLE artifacts ADD COLUMN {_col} {_decl}")
        conn.commit()

        # Legacy backfill: existing jobs get a source artifact (expires_at NULL = keep)
        try:
            legacy_jobs = conn.execute("""
                SELECT j.id, j.stored_path, j.filename, j.size FROM jobs j
                WHERE j.stored_path != ''
                  AND NOT EXISTS (SELECT 1 FROM artifacts a WHERE a.job_id = j.id AND a.kind = 'source')
            """).fetchall()
            for row in legacy_jobs:
                _fmt = Path(row["stored_path"]).suffix.lstrip(".").lower()
                conn.execute(
                    """INSERT INTO artifacts (
                        id, job_id, kind, format, size_bytes, storage, storage_path,
                        display_name, created_at, expires_at, deleted_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (str(uuid.uuid4()), row["id"], "source", _fmt, int(row["size"] or 0),
                     "local", row["stored_path"], row["filename"] or "", time.time(), None, None),
                )
            conn.commit()
        except Exception:
            pass


JOB_FIELDS = {
    "id", "name", "filename", "stored_path", "size", "duration", "status",
    "created_at", "started_at", "finished_at",
    "error", "result", "comments",
    "language", "device", "compute_type", "vad_filter",
    "whisper_model", "ollama_model", "use_ollama",
    "stopped", "settings",
}


def create_job_record(
    job_id: str,
    filename: str,
    stored_path: str,
    size: int = 0,
    duration: float = 0,
    name: str = "",
    comments: str = "",
    language: str = "auto",
    device: str = "cpu",
    compute_type: str = "int8",
    vad_filter: bool = True,
    whisper_model: str = "large-v3-turbo",
    ollama_model: str = "",
    use_ollama: bool = False,
    status: str = "running",
    settings: Optional[Dict[str, Any]] = None,
) -> None:
    """Insert a new persistent job record."""
    now = time.time()
    job_name = (name or "").strip() or filename
    with _db_connect() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO jobs (
                id, name, filename, stored_path, size, duration, status, created_at, started_at,
                finished_at, error, result, comments, language, device,
                compute_type, vad_filter, whisper_model, ollama_model,
                use_ollama, stopped, settings
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            job_id, job_name, filename, stored_path, size, duration or 0, status or "running", now,
            now if status == "running" else None,
            None, "", "", comments or "", language or "auto", device or "cpu",
            compute_type or "int8", 1 if vad_filter else 0,
            whisper_model or "large-v3-turbo", ollama_model or "",
            1 if use_ollama else 0, 0,
            json.dumps(settings or {}, ensure_ascii=False),
        ))
        conn.commit()


def update_job(job_id: str, **fields: Any) -> None:
    """Update persistent job fields. Only known columns are accepted."""
    safe_fields = {}
    for key, value in fields.items():
        if key in JOB_FIELDS and key != "id":
            if key == "settings" and not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False)
            if key in ("vad_filter", "use_ollama", "stopped"):
                value = 1 if value else 0
            safe_fields[key] = value
    
    if not safe_fields:
        return
    
    assignments = ", ".join(f"{k} = ?" for k in safe_fields.keys())
    params = list(safe_fields.values()) + [job_id]
    with _db_connect() as conn:
        conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", params)
        conn.commit()


def get_job_record(job_id: str) -> Optional[Dict[str, Any]]:
    """Return a persistent job record or None."""
    with _db_connect() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        return None
    return dict(row)


def list_job_records(limit: int = 100) -> list:
    """Return recent persistent job records (newest first)."""
    safe_limit = max(1, min(int(limit or 100), 500))
    with _db_connect() as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def archive_transcription(job_id: str, source_deleted: bool = False, file_deleted: bool = False) -> None:
    """Copy/save transcription record into persistent transcription archive."""
    job = get_job_record(job_id)
    if job is None:
        return
    
    stored_path = job.get("stored_path") or ""
    is_file_deleted = bool(file_deleted) or (not stored_path) or (not Path(stored_path).exists())
    is_source_deleted = bool(source_deleted)
    
    model_name = (job.get("ollama_model") if job.get("use_ollama") else job.get("whisper_model")) or ""
    settings = job.get("settings") or "{}"
    try:
        _ttl_days = int(get_app_defaults().get("transcript_ttl_days", 180))
    except Exception:
        _ttl_days = 180
    _expires_at = time.time() + max(30, _ttl_days) * 86400
    
    with _db_connect() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO transcriptions (
                id, job_id, name, filename, result, status, model, language,
                created_at, finished_at, file_deleted, source_deleted, settings, expires_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            job_id,
            job_id,
            job.get("name") or job.get("filename") or "",
            job.get("filename") or "",
            job.get("result") or "",
            job.get("status") or "",
            model_name,
            job.get("language") or "auto",
            job.get("created_at") or time.time(),
            job.get("finished_at") or time.time(),
            1 if is_file_deleted else 0,
            1 if is_source_deleted else 0,
            settings if isinstance(settings, str) else json.dumps(settings, ensure_ascii=False),
            _expires_at,
        ))
        conn.commit()


def list_transcription_records(limit: int = 500) -> list:
    """Return persistent transcription archive (all, incl. deleted original files)."""
    safe_limit = max(1, min(int(limit or 500), 1000))
    with _db_connect() as conn:
        rows = conn.execute(
            "SELECT * FROM transcriptions ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def _is_worker_child_process() -> bool:
    """True when this module is re-imported inside a multiprocessing spawn child.

    Spawn children import __mp_main__ (this file) to unpickle the target;
    top-level startup side effects must not run again there - in particular
    recover_stale_jobs() would mark currently running jobs as stopped.
    """
    try:
        import multiprocessing as _mp
        return _mp.current_process().name != "MainProcess"
    except Exception:
        return False


# Initialize database on startup (main server process only, not spawn workers)
if not _is_worker_child_process():
    init_db()


def recover_stale_jobs() -> None:
    """Mark jobs left active by a previous server shutdown as stopped.
    
    Original files + partial results are preserved. Status `stopped`
    (not `running`) keeps restart possible; paused/stopping are not resumed
    automatically across server restarts.
    """
    try:
        with _db_connect() as conn:
            conn.execute("""
                UPDATE jobs
                SET status = 'stopped',
                    error = COALESCE(NULLIF(error, ''), 'Server restarted before completion'),
                    finished_at = COALESCE(finished_at, ?)
                WHERE status IN ('running', 'paused', 'stopping')
            """, (time.time(),))
            conn.commit()
    except Exception:
        pass


# Recovery runs only in the main server process (see _is_worker_child_process)
if not _is_worker_child_process():
    recover_stale_jobs()


# ---------- Application defaults (server-persisted) ----------
SETTINGS_PATH = DATA_DIR / "settings.json"
SECRETS_PATH = DATA_DIR / "secrets.json"   # runtime secrets; NOT committed; never returned to clients

DEFAULT_SETTINGS: Dict[str, Any] = {
    "model_type": "whisper",   # "whisper" | "ollama"
    "model": "large-v3-turbo",  # Whisper model (turbo = best long-form Russian result)
    "ollama_model": "",
    "language": "ru",
    "device": os.environ.get("ALBION_DEVICE", "cuda"),
    "compute_type": "int8",
    "vad_filter": True,
    "comments": "",            # optional default comment for model
    "name": "",                # optional default job name
    "diarization_engine": "nemotron",   # "nemotron" | "sherpa" | "pyannote"
    "num_speakers": -1,            # -1 auto; positive int = fixed speaker count
    "diarization_threshold": 0.5,  # clustering sensitivity (sherpa)
    "noise_reduction": "off",  # "off" | "deepfilter" | "spectral"
    "loudness": False,         # "Громче": loudnorm -16 LUFS / TP -1.5 dB (per-job checkbox)
    "storage_backend": "local",  # "local" | "albion" (медиахранилище АЛЬБИОН)
    "albion_base_url": "",       # адрес медиахранилища (albion-files), без завершающего /
    "max_upload_mb": 1024,       # лимит размера одного загружаемого файла, МБ
    "source_ttl_days": 7,        # срок хранения оригиналов (source audio)
    "result_ttl_days": 3,        # срок хранения обработанных MP3 (0 = час грейса)
    "transcript_ttl_days": 180,  # срок хранения текстовых расшифровок
}


def _normalize_noise_reduction(value: Any) -> str:
    """Map UI aliases to a canonical noise-reduction backend id."""
    v = (str(value or "")).lower().strip()
    if v in ("deepfilter", "deepfilternet", "df", "deep-filter", "deep_filter"):
        return "deepfilter"
    if v in ("spectral", "audio_cleanup", "spectral_nr", "nr", "denoise"):
        return "spectral"
    return "off"


def _normalize_diarization_engine(value: Any) -> str:
    """Map UI/env aliases to a canonical diarization engine id."""
    v = (str(value or "")).lower()
    if v in ("off", "none", "no", "disabled"):
        return "off"
    if v in ("nemotron", "nemotron-3", "nvidia", "nvidia-nemotron-3",
             "nvidia-nemotron-3-diarization", "nvidia/nemotron-3-diarization",
             "nemotron-3-diarization"):
        return "nemotron"
    if v in ("pyannote", "pyannote/speaker-diarization-3.1", "pyannote-3.1", "pyannote_3.1"):
        return "pyannote"
    return "sherpa"


# ---------- Strict settings validation (QA P1-2) ----------
ALLOWED_DEVICES = {"cuda", "cpu"}
ALLOWED_COMPUTE_TYPES = {"int8", "float16", "float32"}
MAX_NUM_SPEAKERS = 32
DIARIZATION_THRESHOLD_MIN = 0.1
DIARIZATION_THRESHOLD_MAX = 2.0


def _strict_diarization_engine(value: Any) -> Optional[str]:
    """Canonical diarization engine or None when the value is unknown."""
    v = (str(value or "")).lower().strip()
    if not v:
        return None
    if v in ("off", "none", "no", "disabled"):
        return "off"
    if v == "sherpa":
        return "sherpa"
    normalized = _normalize_diarization_engine(v)
    # _normalize falls back to "sherpa" for anything unknown - detect that case
    known = (
        "nemotron", "nemotron-3", "nvidia", "nvidia-nemotron-3",
        "nvidia-nemotron-3-diarization", "nvidia/nemotron-3-diarization",
        "nemotron-3-diarization", "pyannote", "pyannote/speaker-diarization-3.1",
        "pyannote-3.1", "pyannote_3.1",
    )
    return normalized if v in known else None


def _strict_noise_reduction(value: Any) -> Optional[str]:
    """Canonical noise-reduction backend or None when the value is unknown."""
    v = (str(value or "")).lower().strip()
    if v in ("", "off", "none", "false", "0"):
        return "off"
    canonical = _normalize_noise_reduction(v)
    return canonical if canonical != "off" else None


def _validate_whisper_model(value: Any) -> str:
    v = str(value or "").strip()
    if v and v not in WHISPER_MODELS:
        raise ValueError(f"Invalid whisper model: {value!r} (expected one of {WHISPER_MODELS})")
    return v


def _validate_choice(field: str, value: Any, allowed) -> str:
    v = str(value or "").strip().lower()
    if v not in allowed:
        raise ValueError(f"Invalid {field}: {value!r} (expected one of {sorted(allowed)})")
    return v


def _validate_language(value: Any) -> str:
    v = str(value or "").strip()
    if v in ("", "auto", "auto-detect", "auto-detected"):
        return "auto"
    if not re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z]{2,4})?", v):
        raise ValueError(f"Invalid language: {value!r} (expected 'auto' or ISO code like 'ru')")
    return v


def _validate_num_speakers(value: Any) -> int:
    if value in (None, "", "auto", "auto-detect"):
        return -1
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        try:
            parsed = int(float(value))
        except (TypeError, ValueError):
            raise ValueError(f"Invalid num_speakers: {value!r} (expected positive integer or 'auto')")
    if parsed <= 0:
        return -1
    if parsed > MAX_NUM_SPEAKERS:
        raise ValueError(f"Invalid num_speakers: {value!r} (max {MAX_NUM_SPEAKERS})")
    return parsed


def _validate_diarization_threshold(value: Any) -> float:
    try:
        t = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid diarization_threshold: {value!r} (expected number)")
    if not (DIARIZATION_THRESHOLD_MIN <= t <= DIARIZATION_THRESHOLD_MAX):
        raise ValueError(
            f"Invalid diarization_threshold: {value!r} "
            f"(expected between {DIARIZATION_THRESHOLD_MIN} and {DIARIZATION_THRESHOLD_MAX})"
        )
    return t


def _read_runtime_secrets() -> Dict[str, Any]:
    """Read server-side runtime secrets (not returned to clients / not committed)."""
    try:
        if SECRETS_PATH.exists():
            with open(SECRETS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _write_runtime_secrets(secrets: Dict[str, Any]) -> None:
    """Write server-side runtime secrets; permissions 600 when possible."""
    SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = SECRETS_PATH.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(secrets, f, ensure_ascii=False)
    try:
        os.chmod(tmp_path, 0o600)
    except Exception:
        pass
    os.replace(tmp_path, SECRETS_PATH)
    try:
        os.chmod(SECRETS_PATH, 0o600)
    except Exception:
        pass


def get_hf_token() -> str:
    """Return HF token from env or server-side saved secret; never expose to clients."""
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or str(_read_runtime_secrets().get("HF_TOKEN") or _read_runtime_secrets().get("hf_token") or "")
    ).strip()


def get_hf_token_source() -> str:
    """Return source label only (never token value)."""
    if os.environ.get("HF_TOKEN"):
        return "HF_TOKEN env"
    if os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return "HUGGING_FACE_HUB_TOKEN env"
    if os.environ.get("HUGGINGFACE_HUB_TOKEN"):
        return "HUGGINGFACE_HUB_TOKEN env"
    saved = _read_runtime_secrets()
    if saved.get("HF_TOKEN") or saved.get("hf_token"):
        return "saved"
    return ""


def set_hf_token(token: str) -> None:
    """Set HF token in process env + server-side secrets. No token output."""
    token = (token or "").strip()
    if not token:
        raise ValueError("Token is empty")
    
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    os.environ["HUGGINGFACE_HUB_TOKEN"] = token
    
    secrets = _read_runtime_secrets()
    secrets["HF_TOKEN"] = token
    secrets.pop("hf_token", None)
    _write_runtime_secrets(secrets)


def clear_hf_token() -> None:
    """Remove saved token from process env + server-side secrets.
    
    Note: if HF_TOKEN was set externally before app start, it cannot be
    unset from that outer environment, but this app removes its saved value
    and clears its in-process environment variables.
    """
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    os.environ.pop("HUGGINGFACE_HUB_TOKEN", None)
    secrets = _read_runtime_secrets()
    secrets.pop("HF_TOKEN", None)
    secrets.pop("hf_token", None)
    _write_runtime_secrets(secrets)


def get_albion_token() -> str:
    """Albion media-storage API token (env or saved secret); never exposed."""
    return (
        os.environ.get("ALBION_DISK_TOKEN")
        or str(_read_runtime_secrets().get("ALBION_DISK_TOKEN") or "")
    ).strip()


def get_albion_token_source() -> str:
    if os.environ.get("ALBION_DISK_TOKEN"):
        return "ALBION_DISK_TOKEN env"
    if _read_runtime_secrets().get("ALBION_DISK_TOKEN"):
        return "saved"
    return ""


def set_albion_token(token: str) -> None:
    token = (token or "").strip()
    if not token:
        raise ValueError("Token is empty")
    os.environ["ALBION_DISK_TOKEN"] = token
    secrets = _read_runtime_secrets()
    secrets["ALBION_DISK_TOKEN"] = token
    _write_runtime_secrets(secrets)


def clear_albion_token() -> None:
    os.environ.pop("ALBION_DISK_TOKEN", None)
    secrets = _read_runtime_secrets()
    secrets.pop("ALBION_DISK_TOKEN", None)
    _write_runtime_secrets(secrets)


def get_albion_base_url() -> str:
    """Effective Albion base URL: saved setting or ALBION_BASE_URL env."""
    saved = str(get_app_defaults().get("albion_base_url") or "").strip().rstrip("/")
    return saved or str(os.environ.get("ALBION_BASE_URL") or "").strip().rstrip("/")


# ---------- Albion Disk storage backend (integration API v1) ----------
_ALBION_UPLOAD_QUEUE = None
_ALBION_WORKER_LOCK = threading.Lock()


def _albion_config():
    """Return (base, token) when albion storage is enabled and configured."""
    try:
        if str(get_app_defaults().get("storage_backend") or "local") != "albion":
            return None
    except Exception:
        return None
    base = get_albion_base_url()
    token = get_albion_token()
    if not base or not token:
        return None
    return base, token


def _albion_upload(path: str, display_name: str, ttl_days: int = 90):
    """Upload one file to Albion Disk; return response dict or raise."""
    import requests
    cfg = _albion_config()
    if not cfg:
        raise RuntimeError("Альбион Диск не настроен")
    base, token = cfg
    p = Path(path)
    if not p.exists():
        raise RuntimeError("Файл не найден")
    with open(p, "rb") as fh:
        resp = requests.post(
            base + "/api/v1/integration/upload",
            headers={"X-API-Key": token},
            files={"file": (p.name, fh, "application/octet-stream")},
            data={"display_name": (display_name or p.name)[:255], "ttl_days": str(max(1, int(ttl_days)))},
            timeout=600,
        )
    if resp.status_code >= 400:
        detail = ""
        try:
            detail = (resp.json() or {}).get("error") or ""
        except Exception:
            detail = (resp.text or "")[:200]
        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
    return resp.json() or {}


def _albion_delete(remote_id: str) -> bool:
    import requests
    cfg = _albion_config()
    if not cfg or not remote_id:
        return False
    base, token = cfg
    try:
        resp = requests.delete(
            base + f"/api/v1/integration/files/{remote_id}",
            headers={"X-API-Key": token}, timeout=30,
        )
        return resp.status_code < 400
    except Exception:
        return False


def _albion_download_response(remote_id: str, download_name: str, mimetype: str):
    """Stream a remote file from Albion through the server (token stays server-side)."""
    import requests
    cfg = _albion_config()
    if not cfg:
        abort(404, "Remote storage is not configured")
    base, token = cfg
    try:
        resp = requests.get(
            base + f"/api/v1/integration/files/{remote_id}/download",
            headers={"X-API-Key": token}, stream=True, timeout=60,
        )
    except Exception as e:
        abort(502, f"Хранилище недоступно: {e}")
    if resp.status_code >= 400:
        abort(404, "Файл не найден в хранилище")

    def generate():
        try:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    yield chunk
        finally:
            resp.close()

    from urllib.parse import quote
    ascii_name = secure_filename(download_name) or "audio"
    if not Path(ascii_name).suffix:
        ascii_name += Path(download_name).suffix or ""
    disposition = (
        f'attachment; filename="{ascii_name}"; '
        f"filename*=UTF-8''{quote(download_name, safe='')}"
    )
    return Response(
        stream_with_context(generate()),
        mimetype=mimetype,
        headers={"Content-Disposition": disposition},
    )


def _update_artifact_sync(artifact_id: str, status: str, remote_id: str = "", remote_url: str = "") -> None:
    try:
        with _db_connect() as conn:
            conn.execute(
                "UPDATE artifacts SET sync_status = ?, remote_id = ?, remote_url = ? WHERE id = ?",
                (status, remote_id or "", remote_url or "", artifact_id),
            )
            conn.commit()
    except Exception as e:
        app.logger.warning(f"Artifact sync update failed: {e}")


def _albion_worker_loop(q) -> None:
    while True:
        item = q.get()
        try:
            artifact_id, path, display_name, ttl_days = item
            if not _albion_config():
                _update_artifact_sync(artifact_id, "local")
                continue
            data = _albion_upload(path, display_name, ttl_days)
            _update_artifact_sync(
                artifact_id, "uploaded",
                str(data.get("file_id") or ""), str(data.get("url") or ""),
            )
            app.logger.info(f"Uploaded artifact {artifact_id} to Albion Disk")
        except Exception as e:
            app.logger.warning(f"Albion upload failed: {e}")
            _update_artifact_sync(item[0], "failed")
        finally:
            q.task_done()


def _enqueue_albion_upload(artifact_id: str, path: str, display_name: str, ttl_days: int) -> None:
    """Queue artifact upload when Albion storage is selected."""
    global _ALBION_UPLOAD_QUEUE
    if not _albion_config():
        return
    import queue as queue_mod
    with _ALBION_WORKER_LOCK:
        if _ALBION_UPLOAD_QUEUE is None:
            _ALBION_UPLOAD_QUEUE = queue_mod.Queue()
            threading.Thread(
                target=_albion_worker_loop, args=(_ALBION_UPLOAD_QUEUE,),
                name="albion-uploader", daemon=True,
            ).start()
        _ALBION_UPLOAD_QUEUE.put((artifact_id, str(path), display_name or "", max(1, int(ttl_days))))


def _artifact_remote_id(job_id: str, kind: str) -> str:
    try:
        with _db_connect() as conn:
            row = conn.execute(
                "SELECT remote_id FROM artifacts WHERE job_id = ? AND kind = ?"
                " AND deleted_at IS NULL AND remote_id != '' ORDER BY created_at DESC LIMIT 1",
                (job_id, kind),
            ).fetchone()
        return (row["remote_id"] if row else "") or ""
    except Exception:
        return ""


def _restore_saved_hf_token_to_env() -> None:
    """Load server-side saved token into process env on startup."""
    if get_hf_token():
        token = get_hf_token()
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)
        os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)


def get_app_defaults() -> Dict[str, Any]:
    """Read app-wide transcription defaults from disk."""
    defaults = dict(DEFAULT_SETTINGS)
    try:
        if SETTINGS_PATH.exists():
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                defaults.update(saved)
    except Exception:
        pass
    return defaults


def save_app_defaults(overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Persist app-wide transcription defaults."""
    current = get_app_defaults()
    
    if "model_type" in overrides:
        v = overrides["model_type"]
        if v in ("whisper", "ollama"):
            current["model_type"] = v
        elif isinstance(v, bool):
            current["model_type"] = "ollama" if v else "whisper"
        else:
            raise ValueError(f"Invalid model_type: {v!r} (expected 'whisper' or 'ollama')")
    if "use_ollama" in overrides:
        v = overrides["use_ollama"]
        if isinstance(v, str): v = v.lower() in ("1","true","yes","on")
        current["model_type"] = "ollama" if v else "whisper"
    if "model" in overrides:
        current["model"] = _validate_whisper_model(overrides["model"]) or "large-v3-turbo"
    if "whisper_model" in overrides:
        current["model"] = _validate_whisper_model(overrides["whisper_model"]) or "large-v3-turbo"
    if "ollama_model" in overrides:
        current["ollama_model"] = overrides["ollama_model"] or ""
    if "language" in overrides:
        current["language"] = _validate_language(overrides["language"])
    if "device" in overrides:
        v = str(overrides["device"] or "").strip()
        current["device"] = _validate_choice("device", v, ALLOWED_DEVICES) if v else "cpu"
    if "compute_type" in overrides:
        v = str(overrides["compute_type"] or "").strip()
        current["compute_type"] = _validate_choice("compute_type", v, ALLOWED_COMPUTE_TYPES) if v else "int8"
    if "vad_filter" in overrides:
        v = overrides["vad_filter"]
        if isinstance(v, str): v = v.lower() in ("1","true","yes","on")
        current["vad_filter"] = bool(v)
    if "diarization_engine" in overrides:
        eng = _strict_diarization_engine(overrides["diarization_engine"])
        if eng is None:
            raise ValueError(f"Invalid diarization_engine: {overrides['diarization_engine']!r} (expected 'nemotron', 'sherpa' or 'pyannote')")
        current["diarization_engine"] = eng
    if "num_speakers" in overrides:
        current["num_speakers"] = _validate_num_speakers(overrides["num_speakers"])
    if "diarization_threshold" in overrides:
        raw_thr = overrides["diarization_threshold"]
        current["diarization_threshold"] = _validate_diarization_threshold(0.5 if raw_thr in (None, "") else raw_thr)
    if "noise_reduction" in overrides:
        nr = _strict_noise_reduction(overrides["noise_reduction"])
        if nr is None:
            raise ValueError(f"Invalid noise_reduction: {overrides['noise_reduction']!r} (expected 'off', 'spectral' or 'deepfilter')")
        current["noise_reduction"] = nr
    if "storage_backend" in overrides:
        current["storage_backend"] = _validate_choice(
            "storage_backend", overrides["storage_backend"], {"local", "albion"})
    if "albion_base_url" in overrides:
        url = str(overrides["albion_base_url"] or "").strip().rstrip("/")
        if url and not re.fullmatch(r"https?://[^\s/$.?#][^\s]*", url):
            raise ValueError(f"Invalid albion_base_url: {url!r} (expected http(s)://host[:port])")
        current["albion_base_url"] = url
    if "loudness" in overrides:
        current["loudness"] = _truthy(overrides["loudness"])
    for _field, _min, _max in (
        ("max_upload_mb", 16, 5120),
        ("source_ttl_days", 1, 90),
        ("result_ttl_days", 0, 30),
        ("transcript_ttl_days", 30, 3650),
    ):
        if _field in overrides:
            try:
                _v = int(float(overrides[_field]))
            except (TypeError, ValueError):
                raise ValueError(f"Invalid {_field}: {overrides[_field]!r} (expected integer {_min}..{_max})")
            if not (_min <= _v <= _max):
                raise ValueError(f"Invalid {_field}: {_v} (expected {_min}..{_max})")
            current[_field] = _v
    if "comments" in overrides:
        current["comments"] = overrides["comments"] or ""
    if "name" in overrides:
        current["name"] = overrides["name"] or ""
    
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2)
    except Exception as e:
        app.logger.error(f"Could not save settings: {e}")
    
    return current


def get_media_duration(path: str) -> float:
    """Return media duration in seconds using ffprobe, or 0 on error."""
    try:
        import subprocess, json as _json
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "json", path],
            capture_output=True, text=True, timeout=30
        )
        if probe.returncode != 0:
            return 0.0
        data = _json.loads(probe.stdout or "{}")
        return float(data.get("format", {}).get("duration") or 0.0)
    except Exception:
        return 0.0


def _terminate_process(process) -> None:
    """Hard-stop a worker process (terminate, then kill if needed)."""
    if process is None:
        return
    try:
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=1.0)
    except Exception:
        pass
    try:
        _cleanup_cuda_memory()
    except Exception:
        pass


def check_pause_stop(job_id: Optional[str]) -> bool:
    """Check pause/stop controls for a job.
    
    Blocks while job is paused. Returns True if job should stop.
    """
    if not job_id:
        return False
    
    while True:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                return False
            stop = bool(job.get("stop"))
            paused = job.get("state") == "paused"
        
        if stop:
            return True
        if not paused:
            return False
        # Paused - wait until resumed or stopped
        time.sleep(0.1)


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return "." in filename and \
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_ollama_models() -> list:
    """Fetch available Ollama models from local server.
    
    Returns a list of model name strings.
    """
    global ollama_models
    if not OLLAMA_AVAILABLE:
        return []
    try:
        response = ollama.list()
        
        # Extract models list - handles both dict responses and typed responses
        if isinstance(response, dict):
            raw_models = response.get("models", [])
        elif hasattr(response, "models"):
            raw_models = response.models or []
        elif hasattr(response, "get"):
            raw_models = response.get("models", [])
        else:
            raw_models = []
        
        names = []
        for m in raw_models:
            name = None
            
            if isinstance(m, str):
                # Plain string model name
                name = m
            elif isinstance(m, dict):
                # Dict with 'name' or 'model' key
                name = m.get("name") or m.get("model") or m.get("name".upper()) or ""
            else:
                # Typed Model object (ollama._types.Model)
                # Model has .model attribute for name, also check .name
                name = getattr(m, "model", None) or getattr(m, "name", None) or ""
            
            if name and isinstance(name, str):
                names.append(name.strip())
        
        # Remove duplicates while preserving order
        seen = set()
        unique_names = []
        for n in names:
            if n and n not in seen:
                seen.add(n)
                unique_names.append(n)
        
        ollama_models = unique_names
        return unique_names
    except Exception as e:
        # Log error silently and return empty list
        print(f"Error fetching Ollama models: {e}")
        return []


def _is_oom_error(err: Exception) -> bool:
    """Return True if an exception looks like CUDA out-of-memory."""
    msg = str(err).lower()
    return any(needle in msg for needle in [
        "out of memory",
        "cuda failed with error out of memory",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "cuda_error_out_of_memory",
    ])


def _cleanup_cuda_memory() -> None:
    """Best-effort GPU memory cleanup before retry."""
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def release_ollama_gpu_memory() -> None:
    """Ask Ollama to unload models from GPU memory (best effort)."""
    if not OLLAMA_AVAILABLE:
        return
    try:
        models = get_ollama_models()
        for model_name in models:
            if not model_name or model_name.startswith("llamacpp:"):
                continue
            try:
                ollama.generate(model=model_name, prompt="", keep_alive=0)
            except Exception:
                pass
    except Exception:
        pass


def _retry_attempts(device: str, compute_type: str) -> list:
    """Build (device, compute_type) retry attempts for OOM fallback."""
    attempts = [(device, compute_type)]
    if device == "cuda":
        if compute_type != "int8":
            attempts.append(("cuda", "int8"))   # reduce memory on GPU
        attempts.append(("cpu", "float32"))     # safe CPU fallback
    return attempts


class TranscriptionCancelled(Exception):
    """Raised internally when a transcription job requests stop."""


# CTranslate2 cancellation shim: check stop/pause before scheduling each
# model.generate call. We patch the class once + track which inner models
# belong to which jobs. Original method is preserved + called through.
_CT2_JOB_BY_MODEL: Dict[int, str] = {}
_CT2_PATCH_LOCK = threading.Lock()
_ORIGINAL_CT2_GENERATE = None


def _cancellable_ct2_generate(self, *args, **kwargs):
    job_id = _CT2_JOB_BY_MODEL.get(id(self))
    if job_id:
        if check_pause_stop(job_id):   # blocks while paused; returns True on stop
            raise TranscriptionCancelled(job_id)
    if _ORIGINAL_CT2_GENERATE is None:
        raise RuntimeError("CTranslate2 generate was not initialized")
    return _ORIGINAL_CT2_GENERATE(self, *args, **kwargs)


def _register_ct2_cancel(model, job_id: Optional[str]) -> bool:
    """Register inner CTranslate2 Whisper model for cancellation checks."""
    if not job_id:
        return False
    
    global _ORIGINAL_CT2_GENERATE
    
    with _CT2_PATCH_LOCK:
        if _ORIGINAL_CT2_GENERATE is None:
            _ORIGINAL_CT2_GENERATE = type(model).generate
            type(model).generate = _cancellable_ct2_generate
        _CT2_JOB_BY_MODEL[id(model)] = job_id
    return True


def _unregister_ct2_cancel(model) -> None:
    if model is None:
        return
    with _CT2_PATCH_LOCK:
        _CT2_JOB_BY_MODEL.pop(id(model), None)


def transcribe_with_whisper(
    audio_path: str,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = None,
    device: str = "cpu",  # Default to cpu for reliability; user can override to "cuda"
    compute_type: str = "int8",
    vad_filter: bool = True,
    vad_parameters: Optional[Dict[str, Any]] = None,
    comments: str = "",
    job_id: Optional[str] = None,
    collect_segments=None,
) -> str:
    """Transcribe audio using faster-whisper.
    
    Args:
        audio_path: Path to audio file
        model_size: Whisper model size/name
        language: Language code (None for auto-detect)
        device: "cuda" or "cpu" (default: "cpu" for reliability)
        compute_type: "int8", "float16", "float32" (int8 is fastest, float16 balanced)
        vad_filter: Whether to use voice activity detection
        vad_parameters: VAD parameters dict
        comments: Optional comment/prompt to guide recognition
                  (passed to model as initial_prompt)
        job_id: Optional job identifier for pause/stop control
    
    Returns:
        Transcribed text
    """
    # Validate device - fall back to cpu if cuda not available
    effective_device = device
    if device == "cuda" and not torch.cuda.is_available():
        effective_device = "cpu"
    
    # Transcribe with VAD filter passed to transcribe method
    transcribe_kwargs = {"language": language}
    if vad_filter:
        transcribe_kwargs["vad_filter"] = vad_filter
    if vad_parameters:
        transcribe_kwargs["vad_parameters"] = vad_parameters
    if comments and comments.strip():
        transcribe_kwargs["initial_prompt"] = comments.strip()
    
    attempts = _retry_attempts(effective_device, compute_type)
    last_error = None
    
    for attempt_idx, (attempt_device, attempt_compute_type) in enumerate(attempts):
        model = None
        inner_model = None
        segments = None
        try:
            model_kwargs = {"device": attempt_device, "compute_type": attempt_compute_type}
            if vad_parameters:
                model_kwargs["vad_parameters"] = vad_parameters
            
            model = faster_whisper.WhisperModel(model_size, **model_kwargs)
            inner_model = getattr(model, "model", None)
            _register_ct2_cancel(inner_model, job_id) if inner_model is not None else None
            
            segments, info = model.transcribe(audio_path, **transcribe_kwargs)
            
            # Collect full text - check pause/stop between segments
            parts = []
            for segment in segments:
                if check_pause_stop(job_id):
                    break   # stop requested - return partial transcription
                parts.append(segment.text)
                if collect_segments is not None:
                    collect_segments.append({
                        "text": segment.text,
                        "start": getattr(segment, "start", None),
                        "end": getattr(segment, "end", None),
                    })
            
            # Honor stop/pause requested after last segment
            check_pause_stop(job_id)
            return " ".join(parts)
        except TranscriptionCancelled:
            # Stop requested - return partial transcription accumulated so far
            return " ".join(locals().get("parts", []))
        except RuntimeError as e:
            last_error = e
            if not _is_oom_error(e) or attempt_idx == len(attempts) - 1:
                raise
            app.logger.warning(f"CUDA OOM on attempt {attempt_device}/{attempt_compute_type}; retrying. {e}")
            _cleanup_cuda_memory()
            release_ollama_gpu_memory()
        finally:
            try:
                if segments is not None and hasattr(segments, "close"):
                    segments.close()
            except Exception:
                pass
            _unregister_ct2_cancel(inner_model)
            try:
                if model is not None:
                    del model
            except Exception:
                pass
            _cleanup_cuda_memory()
    
    if last_error:
        raise last_error
    return ""


def stream_job_segments_process(
    job_id: str,
    audio_path: str,
    model_size: str,
    language: Optional[str],
    device: str,
    compute_type: str,
    vad_filter: bool,
    vad_parameters: Optional[Dict[str, Any]] = None,
    comments: str = "",
):
    """Run transcription in a separate worker process + stream segments.
    
    Stop request kills worker process immediately. Pause pauses worker
    between chunks/segments. Partial segments already received remain.
    """
    import multiprocessing
    import queue as queue_mod

    # Persistent model pool path: Start auto-loads the model into the pool
    # worker (cached across jobs). Falls back to per-job process below.
    if _ensure_model_pool():
        job_queue = queue_mod.Queue()
        with _MODEL_POOL["lock"]:
            _MODEL_POOL["job_queues"][job_id] = job_queue
            _MODEL_POOL["active_job_id"] = job_id
        with JOBS_LOCK:
            _job = JOBS.get(job_id)
            if _job is not None:
                _job["process"] = None
                _job["cancel_event"] = threading.Event()
                _job["pause_event"] = threading.Event()
                if _job.get("stop"):
                    _job["cancel_event"].set()
        _MODEL_POOL["cmd_q"].put(("job", {
            "job_id": job_id,
            "audio_path": audio_path,
            "model": model_size,
            "language": language,
            "device": device,
            "compute_type": compute_type,
            "vad_filter": vad_filter,
            "vad_parameters": vad_parameters,
            "comments": comments,
        }))
        _sent_controls = set()
        try:
            while True:
                try:
                    msg = job_queue.get(timeout=0.2)
                except queue_mod.Empty:
                    with JOBS_LOCK:
                        _st = dict(JOBS.get(job_id, {}))
                    if _st.get("stop") and "stop" not in _sent_controls:
                        _MODEL_POOL["cmd_q"].put(("stop", job_id))
                        _sent_controls.add("stop")
                    elif _st.get("state") == "paused" and "pause" not in _sent_controls:
                        _MODEL_POOL["cmd_q"].put(("pause", job_id))
                        _sent_controls.add("pause")
                    elif _st.get("state") == "running" and "pause" in _sent_controls and "resume" not in _sent_controls:
                        _MODEL_POOL["cmd_q"].put(("resume", job_id))
                        _sent_controls.add("resume")
                    if not _pool_is_running():
                        raise RuntimeError("Модельный воркер завершился unexpectedly")
                    continue
                if msg[0] == "segment":
                    yield msg[2]
                elif msg[0] == "worker_done":
                    break
                elif msg[0] == "error":
                    raise RuntimeError(msg[2] if len(msg) > 2 else "Transcription worker error")
        finally:
            with _MODEL_POOL["lock"]:
                _MODEL_POOL["job_queues"].pop(job_id, None)
                if _MODEL_POOL.get("active_job_id") == job_id:
                    _MODEL_POOL["active_job_id"] = None
        return
    
    try:
        ctx = multiprocessing.get_context("forkserver")
    except ValueError:
        ctx = multiprocessing.get_context("spawn")
    output_queue = ctx.Queue()
    cancel_event = ctx.Event()
    pause_event = ctx.Event()
    
    from transcribe_worker import transcribe_worker
    
    process = ctx.Process(
        target=transcribe_worker,
        args=(
            output_queue,
            cancel_event,
            pause_event,
            audio_path,
            model_size,
            language,
            device,
            compute_type,
            bool(vad_filter),
            vad_parameters,
            comments,
        ),
        daemon=True,
    )
    process.start()
    
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job["process"] = process
            job["cancel_event"] = cancel_event
            job["pause_event"] = pause_event
            if job.get("stop"):
                cancel_event.set()
    
    try:
        while True:
            try:
                event = output_queue.get(timeout=0.1)
            except queue_mod.Empty:
                if not process.is_alive():
                    break
                continue
            
            event_type = event.get("type")
            if event_type == "segment":
                yield {
                    "text": event.get("text") or "",
                    "start": event.get("start"),
                    "end": event.get("end"),
                }
            elif event_type == "worker_done":
                break
            elif event_type == "error":
                raise RuntimeError(event.get("message") or "Transcription worker error")
            
            with JOBS_LOCK:
                stop_requested = bool(JOBS.get(job_id, {}).get("stop"))
            if stop_requested:
                # Stop button kills worker; return partial output accumulated by caller
                _terminate_process(process)
                break
    finally:
        _terminate_process(process)
        try:
            output_queue.close()
        except Exception:
            pass
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is not None:
                job.pop("process", None)
                job.pop("cancel_event", None)
                job.pop("pause_event", None)


def iter_whisper_segments(
    audio_path: str,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = None,
    device: str = "cpu",
    compute_type: str = "int8",
    vad_filter: bool = True,
    vad_parameters: Optional[Dict[str, Any]] = None,
    comments: str = "",
    job_id: Optional[str] = None,
):
    """Streaming variant of transcribe_with_whisper.
    
    Yields segment dicts as faster-whisper produces them.
    Each segment contains 'text', 'start', 'end'.
    Stops early if paused/stopped via check_pause_stop(job_id).
    """
    effective_device = device
    if device == "cuda" and not torch.cuda.is_available():
        effective_device = "cpu"
    
    transcribe_kwargs = {"language": language}
    if vad_filter:
        transcribe_kwargs["vad_filter"] = vad_filter
    if vad_parameters:
        transcribe_kwargs["vad_parameters"] = vad_parameters
    if comments and comments.strip():
        transcribe_kwargs["initial_prompt"] = comments.strip()
    
    attempts = _retry_attempts(effective_device, compute_type)
    last_error = None
    
    for attempt_idx, (attempt_device, attempt_compute_type) in enumerate(attempts):
        model = None
        inner_model = None
        segments = None
        yielded_any = False
        try:
            model_kwargs = {"device": attempt_device, "compute_type": attempt_compute_type}
            if vad_parameters:
                model_kwargs["vad_parameters"] = vad_parameters
            
            model = faster_whisper.WhisperModel(model_size, **model_kwargs)
            inner_model = getattr(model, "model", None)
            _register_ct2_cancel(inner_model, job_id) if inner_model is not None else None
            segments, info = model.transcribe(audio_path, **transcribe_kwargs)
            
            for segment in segments:
                if check_pause_stop(job_id):
                    return   # stop requested
                yielded_any = True
                yield {
                    "text": segment.text,
                    "start": getattr(segment, "start", None),
                    "end": getattr(segment, "end", None),
                }
            # Honor stop/pause requested after last segment
            check_pause_stop(job_id)
            return
        except TranscriptionCancelled:
            # Stop requested - return partial transcription emitted so far
            return
        except RuntimeError as e:
            last_error = e
            can_retry = _is_oom_error(e) and attempt_idx < len(attempts) - 1 and not yielded_any
            if not can_retry:
                raise
            app.logger.warning(f"CUDA OOM on streaming attempt {attempt_device}/{attempt_compute_type}; retrying. {e}")
            _cleanup_cuda_memory()
            release_ollama_gpu_memory()
        finally:
            try:
                if segments is not None and hasattr(segments, "close"):
                    segments.close()
            except Exception:
                pass
            _unregister_ct2_cancel(inner_model)
            try:
                if model is not None:
                    del model
            except Exception:
                pass
            _cleanup_cuda_memory()
    
    if last_error:
        raise last_error


def _num_speakers_value(value, default=-1) -> int:
    """Parse num_speakers: -1/0/None/''/auto = auto-detect; positive int = fixed count."""
    if value in (None, "", "auto", "auto-detect"):
        return -1
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else -1


def transcribe_with_ollama(
    audio_path: str,
    model_name: str,
    language: Optional[str] = None,
    comments: str = "",
    job_id: Optional[str] = None,
) -> str:
    """Transcribe using Ollama model.
    
    Ollama v0.40.0 has no native audio input in chat API, so we use a
    two-stage pipeline:
      1. faster-whisper transcribes audio to raw text
      2. Ollama model cleans/formats the transcription and applies
         user comments
    
    Args:
        audio_path: Path to audio file
        model_name: Name of Ollama model (e.g., 'qwen3-vl:8b', 'gemma4:12b')
        language: Language code or None
        comments: Optional user comment about recognition context
        job_id: Optional job identifier for pause/stop control
    
    Returns:
        Transcribed (and cleaned) text
    """
    if not OLLAMA_AVAILABLE:
        raise RuntimeError("Ollama Python library not available")
    
    # ---- Stage 1: raw speech-to-text ----
    raw_text = transcribe_with_whisper(
        audio_path,
        model_size="tiny",           # fast pre-transcription
        language=language,
        device="cpu",
        compute_type="int8",
        vad_filter=True,
        comments=comments,           # also guide Whisper with comments
        job_id=job_id,
    )
    
    if not raw_text or not raw_text.strip():
        return raw_text
    
    # If stop was requested, return partial raw transcription
    if check_pause_stop(job_id):
        return raw_text.strip()
    
    # ---- Stage 2: Ollama post-processing ----
    prompt_parts = [
        "You receive raw speech transcription. Clean it up: fix punctuation, "
        "capitalization, remove transcription artifacts and obvious errors, "
        "preserve original wording and language, and output ONLY the final "
        "transcription text. Do not add comments, summaries or explanations.",
    ]
    if language:
        prompt_parts.append(f"\nAudio language: {language}")
    if comments and comments.strip():
        prompt_parts.append(f"\nUser comments about recognition: {comments.strip()}")
    prompt_parts.append(f"\nRaw transcription:\n{raw_text.strip()}")
    prompt = "\n".join(prompt_parts)
    
    response = ollama.chat(
        model=model_name,
        messages=[{
            "role": "user",
            "content": prompt,
        }],
        think=False,   # disable extended thinking for speed + output-only
        options={
            "temperature": 0.1,
            "seed": 42,
        }
    )
    
    # Extract response content
    message = response["message"]["content"] if isinstance(response, dict) else response.message.content
    cleaned = (message or "").strip()
    return cleaned if cleaned else raw_text.strip()


def export_to_txt(text: str, output_path: str) -> None:
    """Export text to TXT file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)


def export_to_docx(text: str, output_path: str) -> None:
    """Export text to DOCX file."""
    if not DOCX_AVAILABLE:
        raise ImportError("python-docx not available")
    doc = DocxDocument()
    for paragraph in text.split("\n"):
        doc.add_paragraph(paragraph)
    doc.save(output_path)


def export_to_pdf(text: str, output_path: str) -> None:
    """Export text to PDF file using reportlab."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas as pdfcanvas
        from reportlab.lib.units import inch
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph
        
        doc = SimpleDocTemplate(output_path, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        for line in text.split("\n"):
            story.append(Paragraph(line, styles["Normal"]))
        
        doc.build(story)
    except Exception:
        # Last resort: write minimal PDF
        with open(output_path, "wb") as f:
            f.write(b"%PDF-1.4\n% Transcription result\n%%EOF\n")


# Load server-side saved HF token into process env on startup
_restore_saved_hf_token_to_env()


@app.route("/")
def index():
    """Main page with transcription interface."""
    # Get available models
    whisper_models = WHISPER_MODELS
    ollama_model_list = get_ollama_models()
    
    # Get CUDA availability
    device_available = "cuda" if torch.cuda.is_available() else "cpu"
    
    return render_template(
        "index.html",
        whisper_models=whisper_models,
        ollama_models=ollama_model_list,
        device_available=device_available,
    )


@app.route("/settings")
def settings_page():
    """Standalone settings page (defaults, storage/Albion, secrets, interface)."""
    return render_template("settings.html")


@app.route("/transcriptions")
def transcriptions_page():
    """Standalone old-transcriptions (archive) page."""
    return render_template("transcriptions.html")


@app.errorhandler(HTTPException)
def handle_http_exception(e):
    """Return JSON error responses for HTTP exceptions."""
    response = e.get_response()
    # If request expects JSON API, return JSON error
    if request.path.startswith("/api/"):
        return jsonify({
            "error": e.description or str(e),
            "code": e.code or 500,
        }), e.code or 500
    # Otherwise render simple text error
    response.data = f"Error {e.code}: {e.description}"
    response.content_type = "text/plain"
    return response


@app.errorhandler(404)
def handle_not_found(e):
    """JSON 404 for API routes."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "Not found", "code": 404}), 404
    return e


@app.errorhandler(500)
def handle_server_error(e):
    """JSON 500 for API routes."""
    description = getattr(e, "description", None) or str(e)
    if request.path.startswith("/api/"):
        return jsonify({"error": description, "code": 500}), 500
    return e


@app.route("/api/uploads", methods=["POST"])
def uploads():
    """Upload one or multiple audio/video files and create persistent jobs (no transcription yet)."""
    files = request.files.getlist("files")
    if not files:
        files = request.files.getlist("file")
    if not files and "file" in request.files:
        files = [request.files["file"]]
    
    files = [f for f in files if f and f.filename]
    if not files:
        abort(400, "No file part in the request")
    
    app_defaults = get_app_defaults()
    
    default_name = (
        request.form.get("name") or request.form.get("job_name") or app_defaults.get("name") or ""
    ).strip()
    
    # Defaults for per-job settings (app-wide defaults + per-request overrides)
    language = request.form.get("language", app_defaults.get("language", "ru")) or app_defaults.get("language", "ru")
    device = request.form.get("device", app_defaults.get("device", "cuda")) or app_defaults.get("device", "cuda")
    compute_type = request.form.get("compute_type", app_defaults.get("compute_type", "int8")) or app_defaults.get("compute_type", "int8")
    vad_filter = request.form.get(
        "vad_filter", str(app_defaults.get("vad_filter", True))
    ).lower() in ("1", "true", "yes", "on")
    model_size = request.form.get("model", app_defaults.get("model", "large-v3-turbo")) or app_defaults.get("model", "large-v3-turbo")
    ollama_model = request.form.get("ollama_model", app_defaults.get("ollama_model", "")) or ""
    use_ollama = request.form.get(
        "use_ollama", "true" if app_defaults.get("model_type") == "ollama" else "false"
    ).lower() in ("1", "true", "yes", "on")
    comments = request.form.get("comments", app_defaults.get("comments", "")) or ""
    
    num_speakers = _num_speakers_value(
        request.form.get("num_speakers", app_defaults.get("num_speakers", -1)),
        default=-1,
    )
    try:
        diarization_threshold = float(request.form.get("diarization_threshold", app_defaults.get("diarization_threshold", 0.5)) or 0.5)
    except (TypeError, ValueError):
        diarization_threshold = 0.5
    diarization_engine = _normalize_diarization_engine(
        request.form.get("diarization_engine", app_defaults.get("diarization_engine", "nemotron"))
    )
    noise_reduction = _normalize_noise_reduction(
        request.form.get("noise_reduction", app_defaults.get("noise_reduction", "off"))
    )
    loudness = _truthy(request.form.get("loudness", str(app_defaults.get("loudness", False))))
    # Strict validation of final effective values (QA P1-2)
    try:
        _validate_whisper_model(model_size)
        _validate_choice("device", device, ALLOWED_DEVICES)
        _validate_choice("compute_type", compute_type, ALLOWED_COMPUTE_TYPES)
        _validate_language(language)
        num_speakers = _validate_num_speakers(num_speakers)
        diarization_threshold = _validate_diarization_threshold(diarization_threshold)
        if request.form.get("diarization_engine"):
            if _strict_diarization_engine(request.form.get("diarization_engine")) is None:
                raise ValueError(f"Invalid diarization_engine: {request.form.get('diarization_engine')!r}")
        if request.form.get("noise_reduction"):
            if _strict_noise_reduction(request.form.get("noise_reduction")) is None:
                raise ValueError(f"Invalid noise_reduction: {request.form.get('noise_reduction')!r}")
        if request.form.get("diarization_threshold"):
            _validate_diarization_threshold(request.form.get("diarization_threshold"))
        if request.form.get("num_speakers"):
            _validate_num_speakers(request.form.get("num_speakers"))
    except ValueError as e:
        abort(400, str(e))
    
    created_jobs = []
    errors = []
    
    for file in files:
        original_filename = file.filename or "audio"
        
        job_id = str(uuid.uuid4())
        inbox_path = INBOX_DIR / f"{uuid.uuid4().hex}.inbox"
        file_path = None
        
        try:
            file.save(inbox_path)
            file_size = _check_upload_size(inbox_path)
            
            # Extract best audio track -> FLAC 16k mono master, drop video container
            file_path, duration, _orig_size = _store_upload_as_source(
                job_id, inbox_path, original_filename
            )
            
            job_name = default_name or original_filename
            
            create_job_record(
                job_id=job_id,
                name=job_name,
                filename=original_filename,
                stored_path=str(file_path),
                size=file_size,
                duration=duration,
                comments=comments,
                language=language,
                device=device,
                compute_type=compute_type,
                vad_filter=vad_filter,
                whisper_model=model_size,
                ollama_model=ollama_model,
                use_ollama=use_ollama,
                status="idle",
                settings={
                    "model": model_size,
                    "ollama_model": ollama_model,
                    "language": language,
                    "device": device,
                    "compute_type": compute_type,
                    "vad_filter": vad_filter,
                    "use_ollama": use_ollama,
                    "comments": comments,
                    "num_speakers": num_speakers,
                    "diarization_threshold": diarization_threshold,
                    "diarization_engine": diarization_engine,
                    "noise_reduction": noise_reduction,
                    "loudness": loudness,
                },
            )
            created_jobs.append(get_job_record(job_id))
        except Exception as e:
            try:
                inbox_path.unlink(missing_ok=True)
            except OSError:
                pass
            if file_path:
                try:
                    Path(file_path).unlink(missing_ok=True)
                except OSError:
                    pass
                _purge_job_artifacts(job_id)
            errors.append({"filename": original_filename, "error": str(e)})
    
    if not created_jobs and errors:
        abort(400, "; ".join(f"{e['filename']}: {e['error']}" for e in errors))
    
    return jsonify({"jobs": created_jobs, "errors": errors})


@app.route("/api/transcribe", methods=["POST"])
def transcribe():
    """API endpoint for audio transcription."""
    try:
        # Check if file was uploaded
        if "file" not in request.files:
            abort(400, "No file part in the request")
        
        file = request.files["file"]
        if file.filename == "":
            abort(400, "No file selected")
        
        # Get form parameters
        model_size = request.form.get("model", "large-v3-turbo")
        language = request.form.get("language", None)
        device = request.form.get("device", "cuda")
        compute_type = request.form.get("compute_type", "int8")
        vad_filter = request.form.get("vad_filter", "true").lower() == "true"
        use_ollama = request.form.get("use_ollama", "false").lower() == "true"
        ollama_model = request.form.get("ollama_model", "")
        comments = request.form.get("comments", "")
        job_name = (request.form.get("job_name") or request.form.get("name") or "").strip()
        
        # Normalize language: empty or "auto" means auto-detect
        if language in (None, "", "auto"):
            language = None
        if device in (None, ""):
            device = "cpu"
        
        # Register job + persistent record
        job_id = request.form.get("job_id") or str(uuid.uuid4())
        original_filename = file.filename or "audio"
        inbox_path = INBOX_DIR / f"{uuid.uuid4().hex}.inbox"
        file.save(inbox_path)
        try:
            file_size = _check_upload_size(inbox_path)
            # Extract best audio track -> FLAC 16k mono master
            file_path, duration, _orig_size = _store_upload_as_source(
                job_id, inbox_path, original_filename
            )
        except ValueError as e:
            inbox_path.unlink(missing_ok=True)
            abort(400, str(e))
        
        # Persistent job record
        create_job_record(
            job_id=job_id,
            name=job_name,
            filename=original_filename,
            stored_path=str(file_path),
            size=file_size,
            duration=duration,
            comments=comments,
            language=language or "auto",
            device=device,
            compute_type=compute_type,
            vad_filter=vad_filter,
            whisper_model=model_size,
            ollama_model=ollama_model,
            use_ollama=use_ollama,
            settings={
                "model": model_size,
                "ollama_model": ollama_model,
                "language": language or "auto",
                "device": device,
                "compute_type": compute_type,
                "vad_filter": vad_filter,
                "use_ollama": use_ollama,
                "comments": comments,
                "streaming": False,
            },
        )
        
        # Register active job for pause/stop control
        with JOBS_LOCK:
            JOBS[job_id] = {"state": "running", "stop": False, "created": time.time()}
        
        # Perform transcription
        text = ""
        try:
            if use_ollama:
                if not OLLAMA_AVAILABLE:
                    raise RuntimeError("Ollama integration not available")
                if not ollama_model:
                    raise ValueError("Ollama model name required")
                text = transcribe_with_ollama(
                    str(file_path),
                    ollama_model,
                    language,
                    comments=comments,
                    job_id=job_id,
                )
            else:
                text = transcribe_with_whisper(
                    str(file_path),
                    model_size=model_size,
                    language=language,
                    device=device,
                    compute_type=compute_type,
                    vad_filter=vad_filter,
                    comments=comments,
                    job_id=job_id,
                )
        except HTTPException as e:
            error_msg = str(getattr(e, "description", None) or e)
            update_job(
                job_id,
                status="failed",
                error=error_msg,
                finished_at=time.time(),
            )
            with JOBS_LOCK:
                JOBS.pop(job_id, None)
            raise
        except Exception as e:
            error_msg = str(e)
            # Mark persistent job failed
            update_job(
                job_id,
                status="failed",
                error=error_msg,
                finished_at=time.time(),
            )
            with JOBS_LOCK:
                JOBS.pop(job_id, None)
            abort(500, f"Transcription failed: {error_msg}")
        
        # Capture control state before removing job
        with JOBS_LOCK:
            stopped = bool(JOBS.get(job_id, {}).get("stop"))
            JOBS.pop(job_id, None)
        
        # Update persistent record
        update_job(
            job_id,
            status="stopped" if stopped else "completed",
            result=text,
            finished_at=time.time(),
            stopped=stopped,
            error="",
        )
        archive_transcription(job_id)
        
        # NOTE: original uploaded file kept in UPLOADS_DIR (not deleted)
        
        # Prepare response
        response = {
            "text": text,
            "model": model_size if not use_ollama else ollama_model,
            "device": device,
            "language": language or "auto-detected",
            "stopped": stopped,
            "job_id": job_id,
            "filename": original_filename,
        }
        
        # If comments were provided, include them in the response
        if comments:
            response["comments"] = comments
        
        return jsonify(response)
        
    except HTTPException:
        raise
    except Exception as e:
        app.logger.error(f"Transcription error: {str(e)}")
        abort(500, str(e))


@app.route("/api/transcribe_control", methods=["POST"])
def transcribe_control():
    """Pause, resume, or stop an active transcription job."""
    data = request.get_json(silent=True) or request.form
    job_id = (data.get("job_id") or "").strip()
    action = (data.get("action") or "").strip().lower()
    
    if not job_id:
        abort(400, "job_id required")
    if action not in ("pause", "resume", "stop", "status"):
        abort(400, f"Unsupported action: {action}")
    
    with JOBS_LOCK:
        active = JOBS.get(job_id)
        persistent = get_job_record(job_id)
        
        if active is None and persistent is None:
            abort(404, f"Job not found: {job_id}")
        
        persistent_status = (persistent or {}).get("status", "idle")
        job_active = active is not None or persistent_status in ("running", "paused", "stopping")
        
        if action == "pause":
            if active is not None:
                active["state"] = "paused"
                pause_event = active.get("pause_event")
                if pause_event is not None:
                    pause_event.set()
                update_job(job_id, status="paused")
            elif persistent_status in ("running", "paused", "stopping"):
                update_job(job_id, status="paused")
            # else no-op on inactive job
        elif action == "resume":
            if active is not None:
                active["state"] = "running"
                pause_event = active.get("pause_event")
                if pause_event is not None:
                    pause_event.clear()
                update_job(job_id, status="running")
            elif persistent_status in ("running", "paused", "stopping"):
                update_job(job_id, status="running")
            # else no-op on inactive job
        elif action == "stop":
            if active is not None:
                active["stop"] = True
                active["state"] = "running"   # wake up if paused
                # Hard stop: kill separate worker process immediately
                cancel_event = active.get("cancel_event")
                pause_event = active.get("pause_event")
                if cancel_event is not None:
                    cancel_event.set()
                if pause_event is not None:
                    pause_event.clear()
                _terminate_process(active.get("process"))
                update_job(job_id, status="stopping")
            elif persistent_status in ("running", "paused", "stopping"):
                update_job(job_id, status="stopped", finished_at=time.time(), stopped=1)
            # else no-op on inactive job
        # status = read only
        
        current_state = (active or {}).get("state", persistent_status)
        current_stop = bool((active or {}).get("stop", (persistent or {}).get("stopped", False)))
    
    return jsonify({
        "job_id": job_id,
        "action": action,
        "state": current_state,
        "stop": current_stop,
    })


@app.route("/api/jobs", methods=["GET"])
def list_jobs():
    """Return persistent job history (newest first)."""
    limit = request.args.get("limit", 100)
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 100
    
    jobs = list_job_records(limit=limit)
    # Trim huge result fields for list view; full result available in /api/jobs/<id>
    for job in jobs:
        result = job.get("result") or ""
        job["result_preview"] = result[:200] + ("..." if len(result) > 200 else "")
        job.pop("result", None)
    return jsonify({"jobs": jobs})


@app.route("/api/jobs/delete", methods=["POST", "DELETE"])
def delete_jobs():
    """Remove selected jobs from current list + delete original files.
    
    Transcription history is preserved in persistent transcription archive,
    including records whose original file was removed. Returns JSON.
    """
    try:
        if request.is_json:
            payload = request.get_json(silent=True) or {}
        else:
            payload = request.form.to_dict() if request.form else {}
        
        job_ids = payload.get("job_ids") or payload.get("ids") or []
        if isinstance(job_ids, str):
            job_ids = [job_ids]
        single_id = payload.get("job_id") or payload.get("id")
        if single_id:
            job_ids.append(single_id)
        
        job_ids = [str(j).strip() for j in job_ids if str(j).strip()]
        if not job_ids:
            abort(400, "No job ids provided")
        
        deleted = []
        skipped = []
        errors = []
        
        with JOBS_LOCK:
            active_ids = set(JOBS.keys())
        
        for job_id in job_ids:
            if job_id in active_ids:
                # Try to stop active job before deletion
                with JOBS_LOCK:
                    if job_id in JOBS:
                        JOBS[job_id]["stop"] = True
                        JOBS[job_id]["state"] = "running"
                skipped.append({"job_id": job_id, "reason": "job active; stop requested, retry after it finishes"})
                continue
            
            job = get_job_record(job_id)
            if job is None:
                skipped.append({"job_id": job_id, "reason": "not found"})
                continue
            
            # Save/keep transcription in archive BEFORE removing job + file
            archive_transcription(job_id, source_deleted=True, file_deleted=True)
            
            # Remove source/result files and mark artifact rows
            _purge_job_artifacts(job_id)
            
            # Remove original uploaded file + result MP3 artifact
            stored_path = job.get("stored_path") or ""
            if stored_path:
                try:
                    p = Path(stored_path)
                    if p.exists():
                        p.unlink()
                except Exception as e:
                    errors.append({"job_id": job_id, "error": str(e)})
            try:
                _mp3 = _result_mp3_path(job_id)
                if _mp3.exists():
                    _mp3.unlink()
            except Exception:
                pass
            
            with _db_connect() as conn:
                conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                # Mark archived transcription: original file no longer available
                conn.execute(
                    "UPDATE transcriptions SET file_deleted = 1, source_deleted = 1 WHERE id = ?",
                    (job_id,),
                )
                conn.commit()
            deleted.append(job_id)
        
        return jsonify({"deleted": deleted, "skipped": skipped, "errors": errors})
    except HTTPException:
        raise
    except Exception as e:
        app.logger.error(f"Delete jobs error: {str(e)}")
        return jsonify({"error": str(e), "code": 500}), 500


@app.route("/api/jobs/<job_id>", methods=["GET"])
def get_job(job_id: str):
    """Return full persistent job record."""
    job = get_job_record(job_id)
    if job is None:
        abort(404, f"Job not found: {job_id}")
    return jsonify(job)


@app.route("/api/jobs/<job_id>/file", methods=["GET"])
def get_job_file(job_id: str):
    """Download the stored source audio master (FLAC) for a job."""
    job = get_job_record(job_id)
    if job is None:
        abort(404, f"Job not found: {job_id}")
    
    stored_path = job.get("stored_path") or ""
    if not stored_path or not Path(stored_path).exists():
        remote_source = _artifact_remote_id(job_id, "source")
        if remote_source:
            name = job.get("filename") or f"{job_id}.flac"
            return _albion_download_response(remote_source, f"{Path(name).stem}.flac", "audio/flac")
        abort(404, "Source audio not found on server")
    
    name = job.get("filename") or Path(stored_path).name
    suffix = Path(stored_path).suffix
    if suffix and not name.lower().endswith(suffix.lower()):
        name = f"{Path(name).stem}{suffix}"
    
    return send_file(
        stored_path,
        as_attachment=True,
        download_name=name,
    )


@app.route("/api/transcribe_stream", methods=["POST"])
def transcribe_stream():
    """Streaming transcription using Server-Sent Events.
    
    Emits SSE events:
      - segment: {"type": "segment", "text": ..., "start": ..., "end": ...}
      - done:    {"type": "done", "text": full_text}
      - error:   {"type": "error", "message": ...}
    """
    def sse(payload: Dict[str, Any]) -> str:
        """Format a Server-Sent Event payload."""
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    
    # ---- Validation (before streaming starts) ----
    if "file" not in request.files:
        abort(400, "No file part in the request")
    
    file = request.files["file"]
    if file.filename == "":
        abort(400, "No file selected")
    
    # Parameters
    model_size = request.form.get("model", "large-v3-turbo")
    language = request.form.get("language", None)
    device = request.form.get("device", "cpu")
    compute_type = request.form.get("compute_type", "int8")
    vad_filter = request.form.get("vad_filter", "true").lower() == "true"
    comments = request.form.get("comments", "")
    job_name = (request.form.get("job_name") or request.form.get("name") or "").strip()
    num_speakers = _num_speakers_value(request.form.get("num_speakers", -1), default=-1)
    try:
        diarization_threshold = float(request.form.get("diarization_threshold", 0.5) or 0.5)
    except (TypeError, ValueError):
        diarization_threshold = 0.5
    diarization_engine = _normalize_diarization_engine(
        request.form.get("diarization_engine", get_app_defaults().get("diarization_engine", "nemotron"))
    )
    noise_reduction = _normalize_noise_reduction(
        request.form.get("noise_reduction", get_app_defaults().get("noise_reduction", "off"))
    )
    loudness = _truthy(request.form.get("loudness", str(get_app_defaults().get("loudness", False))))
    
    if language in (None, "", "auto"):
        language = None
    if device in (None, ""):
        device = "cpu"
    
    # Job + persistent record
    job_id = request.form.get("job_id") or str(uuid.uuid4())
    original_filename = file.filename or "audio"
    inbox_path = INBOX_DIR / f"{uuid.uuid4().hex}.inbox"
    file.save(inbox_path)
    try:
        file_size = _check_upload_size(inbox_path)
        # Extract best audio track -> FLAC 16k mono master
        file_path, duration, _orig_size = _store_upload_as_source(
            job_id, inbox_path, original_filename
        )
    except ValueError as e:
        inbox_path.unlink(missing_ok=True)
        abort(400, str(e))
    
    # Persistent job record
    create_job_record(
        job_id=job_id,
        name=job_name,
        filename=original_filename,
        stored_path=str(file_path),
        size=file_size,
        duration=duration,
        comments=comments,
        language=language or "auto",
        device=device,
        compute_type=compute_type,
        vad_filter=vad_filter,
        whisper_model=model_size,
        ollama_model="",
        use_ollama=False,
        settings={
            "model": model_size,
            "language": language or "auto",
            "device": device,
            "compute_type": compute_type,
            "vad_filter": vad_filter,
            "comments": comments,
            "streaming": True,
            "num_speakers": num_speakers,
            "diarization_threshold": diarization_threshold,
            "diarization_engine": diarization_engine,
            "noise_reduction": noise_reduction,
            "loudness": loudness,
        },
    )
    
    # Register active job for pause/stop
    with JOBS_LOCK:
        JOBS[job_id] = {"state": "running", "stop": False, "created": time.time()}
    
    # ---- Streaming generator ----
    @stream_with_context
    def generate():
        full_parts = []
        transcription_segments = []
        cleaned_path = None
        loud_path = None
        gpu_acquired = False
        audio_for_processing = str(file_path)
        try:
            _queued_notice = False
            while not _GPU_SEMAPHORE.acquire(timeout=0.5):
                with JOBS_LOCK:
                    if JOBS.get(job_id, {}).get("stop"):
                        break
                if not _queued_notice:
                    yield sse({"type": "status", "message": "Ожидание свободной видеокарты..."})
                    _queued_notice = True
            else:
                gpu_acquired = True
            with JOBS_LOCK:
                _stop_now = bool(JOBS.get(job_id, {}).get("stop"))
            if _stop_now:
                if gpu_acquired:
                    _GPU_SEMAPHORE.release()
                    gpu_acquired = False
                update_job(job_id, status="stopped", finished_at=time.time(), stopped=1, error="")
                yield sse({"type": "done", "text": "", "stopped": True, "job_id": job_id})
                return
            if noise_reduction and noise_reduction != "off":
                try:
                    from denoise_audio import denoise_audio
                    audio_for_processing, cleaned_path = denoise_audio(
                        str(file_path), backend=noise_reduction, work_dir=str(UPLOADS_DIR / "_denoised"))
                    yield sse({"type": "status", "message": f"Шумоподавление: {noise_reduction}"})
                except Exception as denoise_err:
                    app.logger.warning(f"Noise reduction skipped: {denoise_err}")
                    yield sse({"type": "status", "message": f"Шумоподавление пропущено: {denoise_err}"})
                    audio_for_processing = str(file_path)
                    cleaned_path = None
            if loudness:
                try:
                    audio_for_processing, loud_path = _apply_loudness_if_enabled(
                        audio_for_processing, True, str(UPLOADS_DIR / "_denoised"))
                    yield sse({"type": "status", "message": "Громче: нормализация -16 LUFS, пик -1.5 дБ"})
                except Exception as loud_err:
                    app.logger.warning(f"Loudnorm skipped: {loud_err}")
                    yield sse({"type": "status", "message": f"Нормализация громкости пропущена: {loud_err}"})
            for seg in stream_job_segments_process(
                job_id=job_id,
                audio_path=audio_for_processing,
                model_size=model_size,
                language=language,
                device=device,
                compute_type=compute_type,
                vad_filter=vad_filter,
                comments=comments,
            ):
                seg_text = seg.get("text") or ""
                full_parts.append(seg_text)
                transcription_segments.append(seg)
                yield sse({
                    "type": "segment",
                    "text": seg_text,
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                })
            
            raw_full_text = "".join(full_parts)
            # Speaker diarization + per-speaker rendering for final output.
            # Skipped when stopped: the user asked to halt now - don't spend
            # minutes diarizing the whole file to finalize a partial result.
            full_text = raw_full_text
            with JOBS_LOCK:
                stop_requested = bool(JOBS.get(job_id, {}).get("stop"))
            if not stop_requested:
                try:
                    from speaker_diarization import format_segments_with_speakers
                    speaker_text = format_segments_with_speakers(
                        audio_for_processing,
                        transcription_segments,
                        num_clusters=num_speakers,
                        threshold=diarization_threshold,
                        engine=diarization_engine,
                    )
                    if speaker_text:
                        full_text = speaker_text
                except Exception as diar_err:
                    app.logger.warning(f"Speaker diarization skipped: {diar_err}")
            
            try:
                if transcription_segments:
                    _ensure_result_mp3(job_id, audio_for_processing)
            except Exception as mp3_err:
                app.logger.warning(f"Result MP3 generation skipped: {mp3_err}")
            
            with JOBS_LOCK:
                stopped = bool(JOBS.get(job_id, {}).get("stop"))
            
            update_job(
                job_id,
                status="stopped" if stopped else "completed",
                result=full_text,
                finished_at=time.time(),
                stopped=stopped,
                error="",
            )
            archive_transcription(job_id)
            yield sse({"type": "done", "text": full_text, "stopped": stopped, "job_id": job_id})
        except Exception as e:
            app.logger.error(f"Streaming transcription error: {str(e)}")
            update_job(
                job_id,
                status="failed",
                error=str(e),
                finished_at=time.time(),
            )
            yield sse({"type": "error", "message": str(e), "job_id": job_id})
        finally:
            if gpu_acquired:
                _GPU_SEMAPHORE.release()
            with JOBS_LOCK:
                JOBS.pop(job_id, None)
            try:
                if cleaned_path and os.path.exists(cleaned_path):
                    os.unlink(cleaned_path)
                if loud_path and os.path.exists(loud_path):
                    os.unlink(loud_path)
            except Exception:
                pass
            # NOTE: original uploaded file kept in UPLOADS_DIR (not deleted)
    
    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.route("/api/jobs/<job_id>/rerun_stream", methods=["POST"])
def rerun_job_stream(job_id: str):
    """Restart a saved job with SSE streaming output (Whisper only)."""
    job = get_job_record(job_id)
    if job is None:
        abort(404, f"Job not found: {job_id}")
    
    stored_path = job.get("stored_path") or ""
    if not stored_path or not Path(stored_path).exists():
        abort(404, "Original file not found on server")
    
    if request.is_json:
        overrides = request.get_json(silent=True) or {}
    else:
        overrides = request.form.to_dict() if request.form else {}
    if not isinstance(overrides, dict):
        overrides = {}
    
    try:
        current_settings = json.loads(job.get("settings") or "{}")
    except Exception:
        current_settings = {}
    if not isinstance(current_settings, dict):
        current_settings = {}
    
    def pick(key, current, default=""):
        if key in overrides and overrides[key] not in (None, ""):
            return overrides[key]
        if current not in (None, ""):
            return current
        return default
    
    name = pick("name", job.get("name") or job.get("filename"), job.get("filename") or "")
    comments = overrides.get("comments", job.get("comments", "") or "") or ""
    language = overrides.get("language", job.get("language") or "auto") or "auto"
    if language in ("", "auto", "auto-detected"):
        language = None
    device = overrides.get("device", job.get("device") or "cpu") or "cpu"
    compute_type = overrides.get("compute_type", job.get("compute_type") or "int8") or "int8"
    
    vad_filter = overrides.get("vad_filter", bool(job.get("vad_filter", 1)))
    if isinstance(vad_filter, str):
        vad_filter = vad_filter.lower() in ("1", "true", "yes", "on")
    vad_filter = bool(vad_filter)
    
    model_size = overrides.get("model") or overrides.get("whisper_model") or job.get("whisper_model") or "large-v3-turbo"
    
    num_speakers = _num_speakers_value(
        overrides.get("num_speakers", current_settings.get("num_speakers", -1)),
        default=-1,
    )
    diarization_threshold = overrides.get(
        "diarization_threshold",
        current_settings.get("diarization_threshold", os.environ.get("ALBION_DIARIZATION_THRESHOLD", 0.5)),
    )
    diarization_engine = _normalize_diarization_engine(
        overrides.get("diarization_engine")
        or current_settings.get("diarization_engine")
        or get_app_defaults().get("diarization_engine")
        or os.environ.get("ALBION_DIARIZATION_ENGINE")
        or "nemotron"
    )
    try:
        diarization_threshold = float(diarization_threshold if diarization_threshold not in (None, "") else 0.5)
    except (TypeError, ValueError):
        diarization_threshold = 0.5
    noise_reduction = _normalize_noise_reduction(
        overrides.get("noise_reduction")
        or current_settings.get("noise_reduction")
        or get_app_defaults().get("noise_reduction")
        or "off"
    )
    loudness = _truthy(
        overrides.get("loudness", current_settings.get("loudness", get_app_defaults().get("loudness", False)))
    )
    # Strict validation of rerun overrides (QA P1-2)
    try:
        _validate_whisper_model(model_size)
        _validate_choice("device", device, ALLOWED_DEVICES)
        _validate_choice("compute_type", compute_type, ALLOWED_COMPUTE_TYPES)
        if overrides.get("language"):
            _validate_language(overrides.get("language"))
        if overrides.get("diarization_engine") and _strict_diarization_engine(overrides.get("diarization_engine")) is None:
            raise ValueError(f"Invalid diarization_engine: {overrides.get('diarization_engine')!r}")
        if overrides.get("noise_reduction") and _strict_noise_reduction(overrides.get("noise_reduction")) is None:
            raise ValueError(f"Invalid noise_reduction: {overrides.get('noise_reduction')!r}")
        if "num_speakers" in overrides:
            num_speakers = _validate_num_speakers(overrides.get("num_speakers"))
        if "diarization_threshold" in overrides:
            diarization_threshold = _validate_diarization_threshold(
                0.5 if overrides.get("diarization_threshold") in (None, "") else overrides.get("diarization_threshold")
            )
    except ValueError as e:
        abort(400, str(e))
    
    with JOBS_LOCK:
        if job_id in JOBS:
            abort(409, f"Job already running: {job_id}")
        JOBS[job_id] = {"state": "running", "stop": False, "created": time.time()}
    
    merged_settings = dict(current_settings)
    merged_settings.update({
        "model": model_size,
        "language": language or "auto",
        "device": device,
        "compute_type": compute_type,
        "vad_filter": vad_filter,
        "comments": comments,
        "num_speakers": num_speakers,
        "diarization_threshold": diarization_threshold,
        "diarization_engine": diarization_engine,
        "noise_reduction": noise_reduction,
        "loudness": loudness,
    })
    
    update_job(
        job_id,
        name=name, status="running", result="", error="",
        comments=comments, language=language or "auto", device=device,
        compute_type=compute_type, vad_filter=vad_filter,
        whisper_model=model_size, ollama_model="", use_ollama=False,
        started_at=time.time(), finished_at=None, stopped=0,
        settings=merged_settings,
    )
    
    def sse(payload: Dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    
    @stream_with_context
    def generate():
        full_parts = []
        transcription_segments = []
        cleaned_path = None
        loud_path = None
        gpu_acquired = False
        audio_for_processing = stored_path
        try:
            _queued_notice = False
            while not _GPU_SEMAPHORE.acquire(timeout=0.5):
                with JOBS_LOCK:
                    if JOBS.get(job_id, {}).get("stop"):
                        break
                if not _queued_notice:
                    yield sse({"type": "status", "message": "Ожидание свободной видеокарты..."})
                    _queued_notice = True
            else:
                gpu_acquired = True
            with JOBS_LOCK:
                _stop_now = bool(JOBS.get(job_id, {}).get("stop"))
            if _stop_now:
                if gpu_acquired:
                    _GPU_SEMAPHORE.release()
                    gpu_acquired = False
                update_job(job_id, status="stopped", finished_at=time.time(), stopped=1, error="")
                yield sse({"type": "done", "text": "", "stopped": True, "job_id": job_id})
                return
            if noise_reduction and noise_reduction != "off":
                try:
                    from denoise_audio import denoise_audio
                    audio_for_processing, cleaned_path = denoise_audio(
                        stored_path,
                        backend=noise_reduction,
                        work_dir=str(UPLOADS_DIR / "_denoised"),
                    )
                    yield sse({"type": "status", "message": f"Шумоподавление: {noise_reduction}"})
                except Exception as denoise_err:
                    app.logger.warning(f"Noise reduction skipped: {denoise_err}")
                    yield sse({"type": "status", "message": f"Шумоподавление пропущено: {denoise_err}"})
                    audio_for_processing = stored_path
                    cleaned_path = None
            if loudness:
                try:
                    audio_for_processing, loud_path = _apply_loudness_if_enabled(
                        audio_for_processing, True, str(UPLOADS_DIR / "_denoised"))
                    yield sse({"type": "status", "message": "Громче: нормализация -16 LUFS, пик -1.5 дБ"})
                except Exception as loud_err:
                    app.logger.warning(f"Loudnorm skipped: {loud_err}")
                    yield sse({"type": "status", "message": f"Нормализация громкости пропущена: {loud_err}"})

            for seg in stream_job_segments_process(
                job_id=job_id,
                audio_path=audio_for_processing,
                model_size=model_size,
                language=language,
                device=device,
                compute_type=compute_type,
                vad_filter=vad_filter,
                comments=comments,
            ):
                seg_text = seg.get("text") or ""
                full_parts.append(seg_text)
                transcription_segments.append(seg)
                yield sse({
                    "type": "segment",
                    "text": seg_text,
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                })
            
            raw_full_text = "".join(full_parts)
            # Speaker diarization + per-speaker rendering for final output.
            # Skipped when stopped: the user asked to halt now - don't spend
            # minutes diarizing the whole file to finalize a partial result.
            full_text = raw_full_text
            with JOBS_LOCK:
                stop_requested = bool(JOBS.get(job_id, {}).get("stop"))
            if not stop_requested:
                try:
                    from speaker_diarization import format_segments_with_speakers
                    speaker_text = format_segments_with_speakers(
                        audio_for_processing,
                        transcription_segments,
                        num_clusters=num_speakers,
                        threshold=diarization_threshold,
                        engine=diarization_engine,
                    )
                    if speaker_text:
                        full_text = speaker_text
                except Exception as diar_err:
                    app.logger.warning(f"Speaker diarization skipped: {diar_err}")
            
            try:
                if transcription_segments:
                    _ensure_result_mp3(job_id, audio_for_processing)
            except Exception as mp3_err:
                app.logger.warning(f"Result MP3 generation skipped: {mp3_err}")
            
            with JOBS_LOCK:
                stopped = bool(JOBS.get(job_id, {}).get("stop"))
            
            update_job(
                job_id,
                status="stopped" if stopped else "completed",
                result=full_text, finished_at=time.time(), stopped=stopped, error="",
            )
            archive_transcription(job_id)
            yield sse({"type": "done", "text": full_text, "stopped": stopped, "job_id": job_id})
        except Exception as e:
            app.logger.error(f"Rerun streaming error: {str(e)}")
            update_job(job_id, status="failed", error=str(e), finished_at=time.time())
            yield sse({"type": "error", "message": str(e), "job_id": job_id})
        finally:
            if gpu_acquired:
                _GPU_SEMAPHORE.release()
            with JOBS_LOCK:
                JOBS.pop(job_id, None)
            try:
                if cleaned_path and os.path.exists(cleaned_path):
                    os.unlink(cleaned_path)
                if loud_path and os.path.exists(loud_path):
                    os.unlink(loud_path)
            except Exception:
                pass
    
    return Response(
        generate(), mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.route("/api/jobs/<job_id>/rerun", methods=["POST"])
def rerun_job(job_id: str):
    """Restart an existing job using its saved original file.
    
    Optional JSON/form overrides (same names as /api/transcribe fields):
      name, comments, language, device, compute_type, vad_filter,
      model / whisper_model, ollama_model, use_ollama
    """
    job = get_job_record(job_id)
    if job is None:
        abort(404, f"Job not found: {job_id}")
    
    stored_path = job.get("stored_path") or ""
    if not stored_path or not Path(stored_path).exists():
        abort(404, "Original file not found on server")
    
    # Collect overrides
    if request.is_json:
        overrides = request.get_json(silent=True) or {}
    else:
        overrides = request.form.to_dict() if request.form else {}
    if not isinstance(overrides, dict):
        overrides = {}
    
    def pick(key, current, default=""):
        if key in overrides and overrides[key] not in (None, ""):
            return overrides[key]
        if current not in (None, ""):
            return current
        return default
    
    name = pick("name", job.get("name") or job.get("filename"), job.get("filename") or "")
    comments = overrides.get("comments", job.get("comments", "") or "") or ""
    language = overrides.get("language", job.get("language") or "auto") or "auto"
    if language in ("", "auto", "auto-detected"):
        language = None
    device = overrides.get("device", job.get("device") or "cpu") or "cpu"
    compute_type = overrides.get("compute_type", job.get("compute_type") or "int8") or "int8"
    
    vad_filter = overrides.get("vad_filter", bool(job.get("vad_filter", 1)))
    if isinstance(vad_filter, str):
        vad_filter = vad_filter.lower() in ("1", "true", "yes", "on")
    vad_filter = bool(vad_filter)
    
    whisper_model = (
        overrides.get("model")
        or overrides.get("whisper_model")
        or job.get("whisper_model")
        or "large-v3-turbo"
    )
    ollama_model = overrides.get("ollama_model") or job.get("ollama_model") or ""
    
    use_ollama = overrides.get("use_ollama", bool(job.get("use_ollama", 0)))
    if isinstance(use_ollama, str):
        use_ollama = use_ollama.lower() in ("1", "true", "yes", "on")
    use_ollama = bool(use_ollama)
    
    # Strict validation of rerun overrides (QA P1-2)
    try:
        if not use_ollama:
            _validate_whisper_model(whisper_model)
        _validate_choice("device", device, ALLOWED_DEVICES)
        _validate_choice("compute_type", compute_type, ALLOWED_COMPUTE_TYPES)
        if overrides.get("language"):
            _validate_language(overrides.get("language"))
        if overrides.get("diarization_engine") and _strict_diarization_engine(overrides.get("diarization_engine")) is None:
            raise ValueError(f"Invalid diarization_engine: {overrides.get('diarization_engine')!r}")
        if overrides.get("noise_reduction") and _strict_noise_reduction(overrides.get("noise_reduction")) is None:
            raise ValueError(f"Invalid noise_reduction: {overrides.get('noise_reduction')!r}")
        if "num_speakers" in overrides:
            _validate_num_speakers(overrides.get("num_speakers"))
        if "diarization_threshold" in overrides:
            _validate_diarization_threshold(
                0.5 if overrides.get("diarization_threshold") in (None, "") else overrides.get("diarization_threshold")
            )
    except ValueError as e:
        abort(400, str(e))
    
    # Reject concurrent restart of same job
    with JOBS_LOCK:
        if job_id in JOBS:
            abort(409, f"Job already running: {job_id}")
        JOBS[job_id] = {"state": "running", "stop": False, "created": time.time()}
    
    # Effective diarization/noise settings (sync path parity with streaming)
    try:
        _current_settings = json.loads(job.get("settings") or "{}")
    except Exception:
        _current_settings = {}
    if not isinstance(_current_settings, dict):
        _current_settings = {}
    _num_speakers = _num_speakers_value(
        overrides.get("num_speakers", _current_settings.get("num_speakers", -1)), default=-1
    )
    if _num_speakers > MAX_NUM_SPEAKERS:
        _num_speakers = MAX_NUM_SPEAKERS
    try:
        _diar_threshold = float(
            overrides.get("diarization_threshold", _current_settings.get("diarization_threshold", 0.5))
        )
    except (TypeError, ValueError):
        _diar_threshold = 0.5
    if _diar_threshold != _diar_threshold:  # NaN guard
        _diar_threshold = 0.5
    _diar_threshold = min(max(_diar_threshold, DIARIZATION_THRESHOLD_MIN), DIARIZATION_THRESHOLD_MAX)
    _diar_engine = _normalize_diarization_engine(
        overrides.get("diarization_engine")
        or _current_settings.get("diarization_engine")
        or get_app_defaults().get("diarization_engine")
        or "nemotron"
    )
    _noise_reduction = _normalize_noise_reduction(
        overrides.get("noise_reduction")
        or _current_settings.get("noise_reduction")
        or get_app_defaults().get("noise_reduction")
        or "off"
    )
    _loudness = _truthy(
        overrides.get("loudness", _current_settings.get("loudness", get_app_defaults().get("loudness", False)))
    )
    
    settings = {
        "model": whisper_model,
        "ollama_model": ollama_model,
        "language": language or "auto",
        "device": device,
        "compute_type": compute_type,
        "vad_filter": vad_filter,
        "use_ollama": use_ollama,
        "comments": comments,
        "rerun": True,
        "num_speakers": _num_speakers,
        "diarization_threshold": _diar_threshold,
        "diarization_engine": _diar_engine,
        "noise_reduction": _noise_reduction,
        "loudness": _loudness,
    }
    
    update_job(
        job_id,
        name=name,
        status="running",
        result="",
        error="",
        comments=comments,
        language=language or "auto",
        device=device,
        compute_type=compute_type,
        vad_filter=vad_filter,
        whisper_model=whisper_model,
        ollama_model=ollama_model,
        use_ollama=use_ollama,
        started_at=time.time(),
        finished_at=None,
        stopped=0,
        settings=settings,
    )
    
    cleaned_path = None
    loud_path = None
    audio_for_processing = stored_path
    if _noise_reduction and _noise_reduction != "off":
        try:
            from denoise_audio import denoise_audio
            audio_for_processing, cleaned_path = denoise_audio(
                stored_path, backend=_noise_reduction, work_dir=str(UPLOADS_DIR / "_denoised"))
        except Exception as denoise_err:
            app.logger.warning(f"Noise reduction skipped (sync rerun): {denoise_err}")
            audio_for_processing = stored_path
            cleaned_path = None
    if _loudness:
        try:
            audio_for_processing, loud_path = _apply_loudness_if_enabled(
                audio_for_processing, True, str(UPLOADS_DIR / "_denoised"))
        except Exception as loud_err:
            app.logger.warning(f"Loudnorm skipped (sync rerun): {loud_err}")
            loud_path = None

    _gpu_acquired = False
    if not use_ollama:
        _GPU_SEMAPHORE.acquire()
        _gpu_acquired = True

    def _cleanup_cleaned():
        nonlocal _gpu_acquired
        try:
            if cleaned_path and os.path.exists(cleaned_path):
                os.unlink(cleaned_path)
            if loud_path and os.path.exists(loud_path):
                os.unlink(loud_path)
        except Exception:
            pass
        finally:
            if _gpu_acquired:
                _GPU_SEMAPHORE.release()
                _gpu_acquired = False

    try:
        if use_ollama:
            if not OLLAMA_AVAILABLE:
                raise RuntimeError("Ollama integration not available")
            if not ollama_model:
                raise ValueError("Ollama model name required")
            text = transcribe_with_ollama(
                audio_for_processing,
                ollama_model,
                language,
                comments=comments,
                job_id=job_id,
            )
            # Ollama path returns plain text without timestamps -> diarization
            # by overlap is impossible; result stays raw (documented limitation).
        else:
            collected_segments = []
            text = transcribe_with_whisper(
                audio_for_processing,
                model_size=whisper_model,
                language=language,
                device=device,
                compute_type=compute_type,
                vad_filter=vad_filter,
                comments=comments,
                job_id=job_id,
                collect_segments=collected_segments,
            )
            with JOBS_LOCK:
                _stop_requested = bool(JOBS.get(job_id, {}).get("stop"))
            if not _stop_requested and collected_segments:
                try:
                    from speaker_diarization import format_segments_with_speakers
                    speaker_text = format_segments_with_speakers(
                        audio_for_processing,
                        collected_segments,
                        num_clusters=_num_speakers,
                        threshold=_diar_threshold,
                        engine=_diar_engine,
                    )
                    if speaker_text:
                        text = speaker_text
                except Exception as diar_err:
                    app.logger.warning(f"Speaker diarization skipped (sync rerun): {diar_err}")
    except HTTPException:
        _cleanup_cleaned()
        with JOBS_LOCK:
            JOBS.pop(job_id, None)
        update_job(job_id, status="failed", error="Job interrupted", finished_at=time.time())
        raise
    except Exception as e:
        _cleanup_cleaned()
        error_msg = str(e)
        with JOBS_LOCK:
            JOBS.pop(job_id, None)
        update_job(job_id, status="failed", error=error_msg, finished_at=time.time())
        abort(500, f"Rerun failed: {error_msg}")
    try:
        if text:
            _ensure_result_mp3(job_id, audio_for_processing)
    except Exception as mp3_err:
        app.logger.warning(f"Result MP3 generation skipped (sync rerun): {mp3_err}")
    _cleanup_cleaned()
    
    with JOBS_LOCK:
        stopped = bool(JOBS.get(job_id, {}).get("stop"))
        JOBS.pop(job_id, None)
    
    update_job(
        job_id,
        status="stopped" if stopped else "completed",
        result=text,
        finished_at=time.time(),
        stopped=stopped,
        error="",
    )
    archive_transcription(job_id)
    
    return jsonify(get_job_record(job_id))


@app.route("/api/jobs/<job_id>/settings", methods=["POST", "PATCH"])
def update_job_settings(job_id: str):
    """Save per-job settings (incl. comment + name) without restarting."""
    job = get_job_record(job_id)
    if job is None:
        abort(404, f"Job not found: {job_id}")
    
    if request.is_json:
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.form.to_dict() if request.form else {}
    
    fields: Dict[str, Any] = {}
    try:
        current_settings = json.loads(job.get("settings") or "{}")
    except Exception:
        current_settings = {}
    if not isinstance(current_settings, dict):
        current_settings = {}
    
    if "name" in payload:
        fields["name"] = (payload.get("name") or "").strip() or (job.get("filename") or "")
    if "comments" in payload:
        fields["comments"] = payload.get("comments") or ""
    if "language" in payload:
        try:
            fields["language"] = _validate_language(payload.get("language"))
        except ValueError as e:
            abort(400, str(e))
    if "device" in payload:
        try:
            fields["device"] = _validate_choice("device", payload.get("device") or "cpu", ALLOWED_DEVICES)
        except ValueError as e:
            abort(400, str(e))
    if "compute_type" in payload:
        try:
            fields["compute_type"] = _validate_choice("compute_type", payload.get("compute_type") or "int8", ALLOWED_COMPUTE_TYPES)
        except ValueError as e:
            abort(400, str(e))
    if "vad_filter" in payload:
        v = payload.get("vad_filter")
        if isinstance(v, str):
            v = v.lower() in ("1", "true", "yes", "on")
        fields["vad_filter"] = bool(v)
    if "model" in payload or "whisper_model" in payload:
        try:
            fields["whisper_model"] = _validate_whisper_model(
                payload.get("model") or payload.get("whisper_model")
            ) or "large-v3-turbo"
        except ValueError as e:
            abort(400, str(e))
    if "ollama_model" in payload:
        fields["ollama_model"] = payload.get("ollama_model") or ""
    if "use_ollama" in payload:
        v = payload.get("use_ollama")
        if isinstance(v, str):
            v = v.lower() in ("1", "true", "yes", "on")
        fields["use_ollama"] = bool(v)
    
    # Diarization / speaker-output settings
    settings_changed = False
    if "diarization_engine" in payload:
        eng = _strict_diarization_engine(payload.get("diarization_engine"))
        if eng is None:
            abort(400, f"Invalid diarization_engine: {payload.get('diarization_engine')!r} (expected 'nemotron', 'sherpa' or 'pyannote')")
        current_settings["diarization_engine"] = eng
        settings_changed = True
    if "noise_reduction" in payload:
        nr = _strict_noise_reduction(payload.get("noise_reduction"))
        if nr is None:
            abort(400, f"Invalid noise_reduction: {payload.get('noise_reduction')!r} (expected 'off', 'spectral' or 'deepfilter')")
        current_settings["noise_reduction"] = nr
        settings_changed = True
    if "loudness" in payload:
        current_settings["loudness"] = _truthy(payload.get("loudness"))
        settings_changed = True
    for key in ("num_speakers", "diarization_threshold"):
        if key not in payload:
            continue
        value = payload.get(key)
        try:
            if key == "num_speakers":
                value = _validate_num_speakers(value)
            else:
                value = _validate_diarization_threshold(0.5 if value in (None, "") else value)
        except ValueError as e:
            abort(400, str(e))
        current_settings[key] = value
        settings_changed = True
    if settings_changed:
        fields["settings"] = current_settings
    
    if fields:
        update_job(job_id, **fields)
    
    return jsonify(get_job_record(job_id))


@app.route("/api/jobs/<job_id>/result-audio", methods=["GET"])
def download_result_audio(job_id: str):
    """Download processed audio result as MP3 320 kbps stereo (generated if missing)."""
    job = get_job_record(job_id)
    if job is None:
        abort(404, f"Job not found: {job_id}")

    mp3_path = _result_mp3_path(job_id)
    if not mp3_path.exists():
        remote_result = _artifact_remote_id(job_id, "result_mp3")
        if remote_result:
            _raw_base = (job.get("name") or job.get("filename") or "transcription").strip()
            _base_name = secure_filename(_raw_base.rsplit(".", 1)[0]) or "transcription"
            return _albion_download_response(remote_result, f"{_base_name}.mp3", "audio/mpeg")
        stored_path = job.get("stored_path") or ""
        if not stored_path or not Path(stored_path).exists():
            abort(404, "Original file not found on server")
        try:
            _settings = json.loads(job.get("settings") or "{}")
        except Exception:
            _settings = {}
        if not isinstance(_settings, dict):
            _settings = {}
        src_for_mp3 = stored_path
        tmp_wav = None
        try:
            if _truthy(_settings.get("loudness")):
                tmp_wav = str(TEMP_DIR / f"{job_id[:8]}_loudnorm.wav")
                src_for_mp3, _ = _apply_loudness_if_enabled(stored_path, True, str(TEMP_DIR))
                tmp_wav = src_for_mp3
            _ensure_result_mp3(job_id, src_for_mp3)
        except Exception as e:
            abort(500, f"Could not generate result MP3: {e}")
        finally:
            try:
                if tmp_wav and os.path.exists(tmp_wav):
                    os.unlink(tmp_wav)
            except Exception:
                pass

    raw_base = (job.get("name") or job.get("filename") or "transcription").strip()
    base_name = secure_filename(raw_base.rsplit(".", 1)[0]) or "transcription"
    return send_file(
        str(mp3_path),
        as_attachment=True,
        download_name=f"{base_name}.mp3",
        mimetype="audio/mpeg",
    )


@app.route("/api/jobs/<job_id>/export", methods=["GET"])
def export_job_result(job_id: str):
    """Download transcription result as txt/docx/pdf."""
    _sweep_temp_dir()
    job = get_job_record(job_id)
    if job is None:
        abort(404, f"Job not found: {job_id}")
    
    text = job.get("result") or ""
    if not text.strip():
        abort(400, "No transcription result to export")
    
    format_type = (request.args.get("format", "txt") or "txt").lower()
    if format_type == "doc":   # tolerate 'doc'
        format_type = "docx"
    if format_type not in ("txt", "docx", "pdf"):
        abort(400, f"Unsupported export format: {format_type}")
    
    # Output filename base = job name or filename
    raw_base = (job.get("name") or job.get("filename") or "transcription").strip()
    base_name = secure_filename(raw_base.rsplit(".", 1)[0]) or "transcription"
    
    unique_id = str(uuid.uuid4())[:8]
    output_path = TEMP_DIR / f"job_{job_id[:8]}_{unique_id}.{format_type}"
    
    if format_type == "txt":
        export_to_txt(text, str(output_path))
    elif format_type == "docx":
        export_to_docx(text, str(output_path))
    else:
        export_to_pdf(text, str(output_path))
    
    mimetype = "text/plain" if format_type == "txt" else f"application/{format_type}"
    return send_file(
        str(output_path),
        as_attachment=True,
        download_name=f"{base_name}.{format_type}",
        mimetype=mimetype,
    )


@app.route("/api/export", methods=["POST"])
def export():
    """API endpoint for exporting transcription to file."""
    _sweep_temp_dir()
    try:
        data = request.get_json()
        if not data or "text" not in data:
            abort(400, "No text provided for export")
        
        text = data["text"]
        format_type = data.get("format", "txt")  # txt, docx, pdf
        comments = data.get("comments", "")
        
        # Add comments to text if provided
        if comments:
            text = f"Comments: {comments}\n\n---\n\n{text}"
        
        # Generate unique filename
        unique_id = str(uuid.uuid4())[:8]
        output_path = TEMP_DIR / f"transcription_{unique_id}.{format_type}"
        
        if format_type == "txt":
            export_to_txt(text, str(output_path))
        elif format_type == "docx":
            export_to_docx(text, str(output_path))
        elif format_type == "pdf":
            export_to_pdf(text, str(output_path))
        else:
            abort(400, f"Unsupported export format: {format_type}")
        
        return send_file(
            str(output_path),
            as_attachment=True,
            download_name=f"transcription_{unique_id}.{format_type}",
            mimetype=f"application/{format_type}",
        )
        
    except HTTPException:
        raise
    except Exception as e:
        app.logger.error(f"Export error: {str(e)}")
        abort(500, str(e))


@app.route("/api/system", methods=["GET"])
def system_status():
    """System load + model + working status for footer (cached 4s: nvidia-smi spawn is costly)."""
    _now = time.time()
    if _SYSTEM_CACHE["data"] is not None and _now - _SYSTEM_CACHE["at"] < 4:
        return jsonify(_SYSTEM_CACHE["data"])
    try:
        import psutil
        cpu_percent = psutil.cpu_percent(interval=0.05)
        mem = psutil.virtual_memory()
        ram_percent = mem.percent
        ram_used_gb = mem.used / (1024 ** 3)
        ram_total_gb = mem.total / (1024 ** 3)
    except Exception:
        try:
            load1 = os.getloadavg()[0]
        except Exception:
            load1 = 0.0
        cpu_percent = load1
        ram_percent = 0
        ram_used_gb = 0
        ram_total_gb = 0
    
    # GPU status via nvidia-smi (if available)
    gpu = None
    try:
        import subprocess
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3
        )
        if probe.returncode == 0 and probe.stdout.strip():
            parts = [p.strip() for p in probe.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                gpu = {
                    "name": parts[0],
                    "memory_used_mb": float(parts[1] or 0),
                    "memory_total_mb": float(parts[2] or 0),
                    "utilization_percent": float(parts[3] or 0),
                }
    except Exception:
        gpu = None
    
    with JOBS_LOCK:
        active_jobs = list(JOBS.values())
        active_count = len(active_jobs)
        paused = sum(1 for j in active_jobs if j.get("state") == "paused")
        running = active_count - paused
    
    # Determine current model
    model_name = "large-v3-turbo"
    try:
        records = list_job_records(limit=1)
        if records:
            r = records[0]
            model_name = (r.get("ollama_model") if r.get("use_ollama") else r.get("whisper_model")) or model_name
    except Exception:
        pass
    
    if running:
        status = "в процессе"
    elif paused:
        status = "пауза"
    else:
        status = "готов к работе"
    
    payload = {
        "status": status,
        "model": model_name,
        "active_jobs": active_count,
        "running_jobs": running,
        "paused_jobs": paused,
        "cpu_percent": round(cpu_percent, 1),
        "ram_percent": round(ram_percent, 1),
        "ram_used_gb": round(ram_used_gb, 1),
        "ram_total_gb": round(ram_total_gb, 1),
        "gpu": gpu,
    }
    _SYSTEM_CACHE.update({"at": time.time(), "data": payload})
    return jsonify(payload)


@app.route("/api/transcriptions", methods=["GET"])
def list_transcriptions():
    """Return persistent transcription archive (all, incl. deleted original files)."""
    limit = request.args.get("limit", 500)
    try: limit = int(limit)
    except (TypeError, ValueError): limit = 500
    return jsonify({"transcriptions": list_transcription_records(limit=limit)})


@app.route("/api/transcriptions/<transcription_id>", methods=["DELETE"])
def delete_transcription(transcription_id: str):
    """Delete a transcript archive record (audio/job are not touched)."""
    with _db_connect() as conn:
        cur = conn.execute("DELETE FROM transcriptions WHERE id = ?", (transcription_id,))
        conn.commit()
        deleted = cur.rowcount
    if not deleted:
        abort(404, f"Transcription not found: {transcription_id}")
    return jsonify({"deleted": True, "id": transcription_id})


@app.route("/api/settings/albion-token", methods=["POST"])
def save_albion_token():
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        payload = {}
    token = (payload.get("token") or "").strip()
    if not token:
        abort(400, "Token is empty")
    try:
        set_albion_token(token)
    except Exception:
        abort(500, "Could not save token")
    return jsonify({"albion_token_set": bool(get_albion_token()), "albion_token_source": get_albion_token_source()})


@app.route("/api/settings/albion-token/clear", methods=["POST", "DELETE"])
def clear_albion_token_route():
    clear_albion_token()
    return jsonify({"albion_token_set": bool(get_albion_token()), "albion_token_source": get_albion_token_source()})


@app.route("/api/settings/albion-token/status", methods=["GET"])
def albion_token_status():
    return jsonify({"albion_token_set": bool(get_albion_token()), "albion_token_source": get_albion_token_source()})


@app.route("/api/settings/storage/verify", methods=["POST"])
def verify_albion_storage():
    """Check Albion media-storage connection via GET /api/v1/integration/verify."""
    import urllib.error
    import urllib.request

    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        payload = {}
    base = (
        str(payload.get("albion_base_url") or "").strip().rstrip("/")
        or get_albion_base_url()
    )
    token = get_albion_token()
    if not base:
        return jsonify({"ok": False, "error": "Не указан адрес медиахранилища (albion_base_url)"}), 400
    if not token:
        return jsonify({"ok": False, "error": "Токен Альбион Диска не задан"}), 400
    url = base + "/api/v1/integration/verify"
    req = urllib.request.Request(url, headers={"X-API-Key": token}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace") or "{}")
        return jsonify({"ok": True, "base_url": base, **(data if isinstance(data, dict) else {})})
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode("utf-8", "replace") or "{}")
        except Exception:
            detail = {}
        msg = detail.get("error") if isinstance(detail, dict) else None
        return jsonify({"ok": False, "error": msg or f"Хранилище ответило HTTP {e.code}", "status": e.code}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"Не удалось подключиться: {e}"}), 502


@app.route("/api/settings", methods=["GET"])
def read_app_settings():
    """Return app-wide default transcription settings + secret status (not token value)."""
    return jsonify({
        "settings": get_app_defaults(),   # no secrets
        "defaults": DEFAULT_SETTINGS,
        "hf_token_set": bool(get_hf_token()),
        "hf_token_source": get_hf_token_source(),   # label only; never token value
        "albion_token_set": bool(get_albion_token()),
        "albion_token_source": get_albion_token_source(),
        "albion_base_url": get_albion_base_url(),
    })


@app.route("/api/settings", methods=["POST", "PATCH"])
def write_app_settings():
    """Update app-wide default transcription settings."""
    if request.is_json:
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.form.to_dict() if request.form else {}
    if not isinstance(payload, dict):
        payload = {}
    # Accept nested {"settings": {...}}
    if isinstance(payload.get("settings"), dict):
        payload = payload["settings"]
    try:
        saved = save_app_defaults(payload)
    except ValueError as e:
        abort(400, str(e))
    return jsonify({"settings": saved})


@app.route("/api/settings/hf-token", methods=["POST"])
def save_hf_token():
    """Save Hugging Face token server-side. Token is never returned or logged."""
    if request.is_json:
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.form.to_dict() if request.form else {}
    
    token = (payload.get("token") or payload.get("hf_token") or payload.get("HF_TOKEN") or "").strip()
    if not token:
        abort(400, "Token is empty")
    
    try:
        set_hf_token(token)
    except Exception:
        # Deliberately no exception details containing secret
        abort(500, "Could not save token")
    
    return jsonify({
        "hf_token_set": bool(get_hf_token()),
        "hf_token_source": get_hf_token_source(),
    })


@app.route("/api/settings/hf-token/clear", methods=["POST", "DELETE"])
def clear_hf_token_route():
    """Clear Hugging Face token from app + process environment + saved secrets."""
    clear_hf_token()
    return jsonify({"hf_token_set": bool(get_hf_token()), "hf_token_source": get_hf_token_source()})


@app.route("/api/settings/hf-token/status", methods=["GET"])
def hf_token_status():
    """Return whether token is set + source label only."""
    return jsonify({"hf_token_set": bool(get_hf_token()), "hf_token_source": get_hf_token_source()})


@app.route("/api/models/preload", methods=["GET"])
def preload_status():
    """Status of the persistent model pool (loaded/loading/scheduled unload)."""
    return jsonify(_preload_status())


@app.route("/api/models/preload", methods=["POST"])
def preload_models():
    """Load (or keep) the Whisper model in the persistent pool worker."""
    payload = request.get_json(silent=True) or {}
    defaults = get_app_defaults()
    model = payload.get("model") or payload.get("whisper_model") or defaults.get("model") or "large-v3-turbo"
    device = payload.get("device") or defaults.get("device") or "cuda"
    compute = payload.get("compute_type") or payload.get("compute") or defaults.get("compute_type") or "int8"
    try:
        _validate_whisper_model(model)
        _validate_choice("device", device, ALLOWED_DEVICES)
        _validate_choice("compute_type", compute, ALLOWED_COMPUTE_TYPES)
    except ValueError as e:
        abort(400, str(e))
    if _MODEL_POOL.get("active_job_id"):
        abort(409, "Модельный воркер занят заданием; дождитесь завершения или выгрузите после")
    if not _ensure_model_pool():
        abort(500, "Could not start model worker")
    _cancel_unload_timer()
    key = (model, device, compute)
    if _MODEL_POOL.get("loaded_key") == key:
        return jsonify(_preload_status())
    ev = threading.Event()
    with _MODEL_POOL["lock"]:
        _MODEL_POOL["load_event"] = ev
        _MODEL_POOL["load_error"] = None
        _MODEL_POOL["loading"] = True
    try:
        _MODEL_POOL["cmd_q"].put(("load", key))
        if not ev.wait(timeout=600):
            abort(500, "Model load timed out")
        if _MODEL_POOL.get("load_error"):
            abort(500, f"Model load failed: {_MODEL_POOL['load_error']}")
    finally:
        with _MODEL_POOL["lock"]:
            _MODEL_POOL["loading"] = False
    return jsonify(_preload_status())


@app.route("/api/models/unload", methods=["POST"])
def unload_models():
    """Unload models now (stop persistent worker, free VRAM)."""
    _unload_models_now()
    return jsonify(_preload_status())


@app.route("/api/models/heartbeat", methods=["POST"])
def preload_heartbeat():
    """User is present on the page: cancel scheduled auto-unload."""
    _cancel_unload_timer()
    return jsonify(_preload_status())


@app.route("/api/models/unload-schedule", methods=["POST"])
def preload_unload_schedule():
    """User left the page (beacon): auto-unload models in 5 minutes unless heartbeat resumes."""
    if _pool_is_running():
        _schedule_unload(UNLOAD_DELAY_SEC)
    return jsonify(_preload_status())


@app.route("/api/models", methods=["GET"])
def get_models():
    """API endpoint to get available models."""
    try:
        from speaker_diarization import nemotron_status
        nemotron = nemotron_status()
    except Exception:
        nemotron = {"available": False}
    try:
        from denoise_audio import noise_reduction_status
        nr_status = noise_reduction_status()
    except Exception:
        nr_status = {"off": {"available": True}, "spectral": {"available": True}, "deepfilter": {"available": False}}
    return jsonify({
        "whisper_models": WHISPER_MODELS,
        "ollama_models": get_ollama_models(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "default_whisper_model": "large-v3-turbo",
        "default_diarization_engine": "nemotron",
        "diarization_engines": {
            "nemotron": nemotron,
            "sherpa": {"available": True},
            "pyannote": {"available": True},
        },
        "noise_reduction_backends": nr_status,
        "default_noise_reduction": "off",
    })


@app.route("/api/storage/status", methods=["GET"])
def storage_status():
    """Storage overview: artifact counts/sizes, expired items, inbox backlog."""
    now = time.time()
    result = {"source": 0, "result_mp3": 0, "working": 0, "expired": 0,
              "bytes": 0, "inbox_files": 0, "expires_soon": 0,
              "uploaded": 0, "upload_failed": 0}
    try:
        with _db_connect() as conn:
            rows = conn.execute(
                "SELECT kind, size_bytes, expires_at, sync_status FROM artifacts WHERE deleted_at IS NULL"
            ).fetchall()
        for row in rows:
            kind = row["kind"] or "other"
            result[kind] = result.get(kind, 0) + 1
            result["bytes"] += int(row["size_bytes"] or 0)
            if row["sync_status"] == "uploaded":
                result["uploaded"] += 1
            elif row["sync_status"] == "failed":
                result["upload_failed"] += 1
            if row["expires_at"] and row["expires_at"] < now:
                result["expired"] += 1
            elif row["expires_at"] and row["expires_at"] < now + 86400:
                result["expires_soon"] += 1
        result["inbox_files"] = len(list(INBOX_DIR.glob("*.inbox")))
    except Exception as e:
        return jsonify({"error": str(e), "code": 500}), 500
    result["bytes_mb"] = round(result["bytes"] / 1048576, 1)
    result["backend"] = "albion" if _albion_config() else "local"
    return jsonify(result)


@app.route("/api/storage/cleanup", methods=["POST"])
def storage_cleanup():
    """Run the retention sweep immediately."""
    stats = cleanup_expired_storage()
    return jsonify({"ok": True, "cleaned": stats})


@app.route("/api/jobs/<job_id>/artifacts", methods=["GET"])
def job_artifacts(job_id: str):
    """List live artifacts of a job."""
    with _db_connect() as conn:
        rows = conn.execute(
            "SELECT id, kind, format, sample_rate, channels, bitrate, size_bytes, storage,"
            " display_name, created_at, expires_at, sync_status, remote_id, remote_url FROM artifacts"
            " WHERE job_id = ? AND deleted_at IS NULL ORDER BY created_at",
            (job_id,),
        ).fetchall()
    return jsonify({"artifacts": [dict(r) for r in rows]})


@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "faster_whisper_version": faster_whisper.__version__,
    })


if __name__ == "__main__":
    # Initialize Ollama models list
    get_ollama_models()
    # Start retention sweeps (expired source/result audio, transcripts, inbox)
    _start_retention_worker()
    # Run Flask app
    app.run(
        host=APP_HOST,
        port=APP_PORT,
        debug=False,
        threaded=True,
    )