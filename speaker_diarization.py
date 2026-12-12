#!/usr/bin/env python3
"""Speaker diarization + transcription segment labeling using sherpa-onnx.

Pipeline:
  1. audio diarization -> speaker spans (start, end, speaker_id)
  2. align transcription segments (with timestamps) to speaker spans
  3. render per-speaker transcript

No Hugging Face token required. Models are downloaded on first use into
models/diarization.
"""

from __future__ import annotations

import json
import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models" / "diarization"

SEGMENTATION_MODEL = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
DEFAULT_EMBEDDING_MODEL = MODELS_DIR / "3dspeaker_eres2net_base_16k.onnx"
EMBEDDING_MODEL = Path(os.environ.get("ALBION_DIARIZATION_EMBEDDING_MODEL", str(DEFAULT_EMBEDDING_MODEL)))

SEGMENTATION_TAR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)

_diarizer = None
_diarizer_key = None
_diarizer_failed = False

# Optional pyannote diarization backend
_pyannote_diarizer = None
_pyannote_device = None

PYANNOTE_MODEL = "pyannote/speaker-diarization-3.1"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)


def ensure_diarization_models() -> bool:
    """Download diarization models if missing. Returns True if ready."""
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        
        if not SEGMENTATION_MODEL.exists():
            archive = MODELS_DIR / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
            _download(SEGMENTATION_TAR_URL, archive)
            with tarfile.open(archive, "r:bz2") as tf:
                tf.extractall(MODELS_DIR, filter="data")
            archive.unlink(missing_ok=True)
        
        if not EMBEDDING_MODEL.exists():
            if EMBEDDING_MODEL == DEFAULT_EMBEDDING_MODEL:
                _download(EMBEDDING_URL, EMBEDDING_MODEL)
            else:
                # Custom embedding model must already exist or be downloaded by caller
                return False
        
        return SEGMENTATION_MODEL.exists() and EMBEDDING_MODEL.exists()
    except Exception:
        return False


def get_diarizer(
    num_clusters: Optional[int] = None,
    threshold: Optional[float] = None,
    min_duration_on: Optional[float] = None,
    min_duration_off: Optional[float] = None,
):
    """Return cached sherpa-onnx OfflineSpeakerDiarization or None.
    
    Args:
      num_clusters: -1/0/None = auto-detect; positive int = fixed speaker count
      threshold: clustering threshold; uses ALBION_DIARIZATION_THRESHOLD / 0.5
      min_duration_on / min_duration_off: speech/pause duration filters
    """
    global _diarizer, _diarizer_key, _diarizer_failed
    
    n_clusters = int(num_clusters if num_clusters is not None else os.environ.get("ALBION_NUM_SPEAKERS", "-1") or -1)
    if n_clusters == 0:
        n_clusters = -1
    n_clusters = max(-1, n_clusters)
    
    threshold_val = float(threshold if threshold is not None else os.environ.get("ALBION_DIARIZATION_THRESHOLD", "0.5") or 0.5)
    min_on = float(min_duration_on if min_duration_on is not None else os.environ.get("ALBION_DIARIZATION_MIN_ON", "0.3") or 0.3)
    min_off = float(min_duration_off if min_duration_off is not None else os.environ.get("ALBION_DIARIZATION_MIN_OFF", "0.5") or 0.5)
    
    cache_key = (n_clusters, threshold_val, min_on, min_off)
    
    if _diarizer is not None and _diarizer_key == cache_key:
        return _diarizer
    if _diarizer_key != cache_key:
        _diarizer_failed = False
    if _diarizer_failed:
        return None
    
    try:
        import sherpa_onnx
        
        if not ensure_diarization_models():
            _diarizer_failed = True
            return None
        
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(SEGMENTATION_MODEL),
                ),
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(EMBEDDING_MODEL),
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=n_clusters,
                threshold=threshold_val,
            ),
            min_duration_on=min_on,
            min_duration_off=min_off,
        )
        _diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
        _diarizer_key = cache_key
        _diarizer_failed = False
        return _diarizer
    except Exception:
        _diarizer_failed = True
        return None


def _speaker_to_int(label: Any, mapping: Dict[Any, int]) -> int:
    """Convert diarization speaker label (SPEAKER_00, SPEAKER_1, str, int) to int."""
    if isinstance(label, int):
        return label
    s = str(label)
    if s.isdigit():
        return int(s)
    tail = s.rsplit("_", 1)[-1]
    if tail.isdigit():
        return int(tail)
    if label not in mapping:
        mapping[label] = len(mapping)
    return mapping[label]


def _get_hf_token() -> str:
    """Read HF token from env or server-side app secrets; never print it."""
    env_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or ""
    ).strip()
    if env_token:
        return env_token
    
    secrets_path = PROJECT_DIR / "data" / "secrets.json"
    try:
        if secrets_path.exists():
            with open(secrets_path, "r", encoding="utf-8") as f:
                secrets = json.load(f)
            return str(secrets.get("HF_TOKEN") or secrets.get("hf_token") or "").strip()
    except Exception:
        pass
    return ""


NEMOTRON_MODEL_PATH = PROJECT_DIR / "models" / "nemotron_diarization" / "Nemotron-3-Diarization.nemo"
NEMOTRON_WORKER = PROJECT_DIR / "nemotron_diarization_worker.py"


def nemotron_python() -> Optional[Path]:
    """Locate the Python interpreter of the separate NeMo-Speech environment."""
    candidates = []
    env_python = os.environ.get("ALBION_NEMOTRON_PYTHON")
    if env_python:
        candidates.append(Path(env_python))
    candidates.extend([
        PROJECT_DIR / "nemo-speech-venv" / "bin" / "python",
        PROJECT_DIR / ".venv-nemo" / "bin" / "python",
        Path.home() / "nemo-speech-venv" / "bin" / "python",
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def nemotron_status() -> Dict[str, Any]:
    """Describe whether the Nemotron backend is usable (for UI + diagnostics)."""
    python_path = nemotron_python()
    model_path = Path(os.environ.get("ALBION_NEMOTRON_MODEL", str(NEMOTRON_MODEL_PATH)))
    return {
        "available": bool(python_path and model_path.exists() and NEMOTRON_WORKER.exists()),
        "python": str(python_path) if python_path else "",
        "model": str(model_path) if model_path.exists() else "",
        "worker": str(NEMOTRON_WORKER) if NEMOTRON_WORKER.exists() else "",
    }


def get_nemotron_spans(
    audio_path: str,
    num_clusters: Optional[int] = None,   # reserved; Nemotron detects speakers automatically
) -> List[Dict[str, Any]]:
    """Return speaker spans using NVIDIA Nemotron-3-Diarization in separate NeMo venv."""
    import subprocess
    import tempfile

    worker = NEMOTRON_WORKER
    model_path = Path(os.environ.get("ALBION_NEMOTRON_MODEL", str(NEMOTRON_MODEL_PATH)))
    nemo_python = nemotron_python()

    if nemo_python is None:
        print("Nemotron diarization unavailable: NeMo-Speech Python not found "
              "(set ALBION_NEMOTRON_PYTHON or create ./nemo-speech-venv)")
        return []
    if not model_path.exists():
        print("Nemotron diarization unavailable: Nemotron-3-Diarization.nemo not found")
        return []
    if not worker.exists():
        print("Nemotron diarization unavailable: worker not found")
        return []
    
    with tempfile.NamedTemporaryFile(prefix="nemotron_spans_", suffix=".json", delete=False) as tmp:
        output_json = tmp.name
    
    try:
        result = subprocess.run(
            [str(nemo_python), str(worker), audio_path, str(model_path), output_json],
            capture_output=True,
            text=True,
            timeout=int(os.environ.get("ALBION_NEMOTRON_TIMEOUT", "3600")),
            check=False,
        )
        if result.returncode != 0:
            msg = (result.stderr or result.stdout or "").replace("\n", " ")[:500]
            print(f"Nemotron diarization failed: {msg}")
            return []
        
        with open(output_json, "r", encoding="utf-8") as f:
            spans = json.load(f)
        return spans if isinstance(spans, list) else []
    except Exception as e:
        print(f"Nemotron diarization failed: {type(e).__name__}: {str(e)[:500]}")
        return []
    finally:
        try:
            os.unlink(output_json)
        except Exception:
            pass


def shutil_which(name: str):
    try:
        import shutil
        return shutil.which(name)
    except Exception:
        return None


def get_pyannote_diarizer():
    """Return cached pyannote `speaker-diarization-3.1` pipeline or None."""
    global _pyannote_diarizer, _pyannote_device
    
    if _pyannote_diarizer is not None:
        return _pyannote_diarizer
    
    token = _get_hf_token()
    if not token:
        return None
    
    try:
        import torch
        from pyannote.audio import Pipeline
        
        pipeline = Pipeline.from_pretrained(PYANNOTE_MODEL, token=token)
        if pipeline is None:
            return None
        
        device_name = os.environ.get("ALBION_DIARIZATION_DEVICE", "cpu").lower()
        if device_name in ("cuda", "gpu") and torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
            _pyannote_device = "cuda"
        else:
            pipeline.to(torch.device("cpu"))
            _pyannote_device = "cpu"
        
        _pyannote_diarizer = pipeline
        return _pyannote_diarizer
    except Exception as e:
        # Honest diagnostic; no token value printed
        print(f"Pyannote diarization unavailable: {type(e).__name__}: {str(e)[:500]}")
        return None


def get_pyannote_spans(
    audio_path: str,
    num_clusters: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return speaker spans using pyannote speaker-diarization-3.1."""
    pipeline = get_pyannote_diarizer()
    if pipeline is None:
        return []
    
    try:
        import numpy as np
        import torch
        import faster_whisper
        
        samples = faster_whisper.decode_audio(audio_path, sampling_rate=16000)
        if samples is None or len(samples) == 0:
            return []
        
        waveform = torch.from_numpy(np.asarray(samples, dtype=np.float32)).unsqueeze(0)
        call_kwargs = {}
        if num_clusters is not None and int(num_clusters) > 0:
            call_kwargs["num_speakers"] = int(num_clusters)
        
        result = pipeline({"waveform": waveform, "sample_rate": 16000}, **call_kwargs)
        
        if hasattr(result, "speaker_diarization"):
            annotation = result.speaker_diarization
        else:
            annotation = result
        
        spans = []
        speaker_mapping = {}
        
        # pyannote Annotation.itertracks(yield_label=True) -> (segment, speaker)
        for turn, speaker in annotation.itertracks(yield_label=True):
            spans.append({
                "start": float(getattr(turn, "start", 0.0) or 0.0),
                "end": float(getattr(turn, "end", 0.0) or 0.0),
                "speaker": _speaker_to_int(speaker, speaker_mapping),
            })
        return spans
    except Exception as e:
        print(f"Pyannote diarization failed: {type(e).__name__}: {str(e)[:500]}")
        return []


def get_speaker_spans(
    audio_path: str,
    num_clusters: Optional[int] = None,
    threshold: Optional[float] = None,
    min_duration_on: Optional[float] = None,
    min_duration_off: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Return diarization spans: [{start, end, speaker}]."""
    diarizer = get_diarizer(
        num_clusters=num_clusters,
        threshold=threshold,
        min_duration_on=min_duration_on,
        min_duration_off=min_duration_off,
    )
    if diarizer is None:
        return []
    
    try:
        # Decode audio to 16kHz mono float32 using faster-whisper's robust decoder
        import faster_whisper
        samples = faster_whisper.decode_audio(audio_path, sampling_rate=diarizer.sample_rate)
        if samples is None or len(samples) == 0:
            return []
        
        result = diarizer.process(samples).sort_by_start_time()
        spans = []
        for seg in result:
            spans.append({
                "start": float(getattr(seg, "start", 0.0) or 0.0),
                "end": float(getattr(seg, "end", 0.0) or 0.0),
                "speaker": int(getattr(seg, "speaker", 0) or 0),
            })
        return spans
    except Exception:
        return []


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def speaker_name(speaker_id: int) -> str:
    return f"Спикер {speaker_id + 1}"


def assign_speakers(
    transcription_segments: List[Dict[str, Any]],
    speaker_spans: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Attach `speaker` id to transcription segments by maximum timestamp overlap.
    
    Raw diarization cluster ids are renumbered sequentially (Спикер 1, Спикер 2, ...)
    in order of first appearance in this transcript.
    """
    labeled = []
    raw_to_local = {}   # raw diarization speaker id -> local sequential id
    
    for seg in transcription_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start)
        raw_speaker = 0
        
        if speaker_spans:
            speaker_segments = [
                (span, _overlap(start, end, span.get("start", 0.0), span.get("end", 0.0)))
                for span in speaker_spans
            ]
            best_span, best_overlap = max(speaker_segments, key=lambda x: x[1])
            if best_overlap <= 0:
                # No timestamp overlap - choose nearest span by midpoint distance
                midpoint = (start + end) / 2.0
                best_span = min(
                    speaker_spans,
                    key=lambda s: min(
                        abs(midpoint - s.get("start", 0.0)),
                        abs(midpoint - s.get("end", 0.0)),
                    ),
                )
            raw_speaker = int(best_span.get("speaker", 0) or 0)
        
        if raw_speaker not in raw_to_local:
            raw_to_local[raw_speaker] = len(raw_to_local)
        speaker = raw_to_local[raw_speaker]
        
        labeled.append({**seg, "speaker": speaker, "speaker_name": speaker_name(speaker)})
    
    return labeled


def render_speaker_transcript(transcription_segments: List[Dict[str, Any]]) -> str:
    """Render contiguous per-speaker blocks.

    Format:
      Спикер 1: text...
      
      Спикер 2: text...
    """
    groups = []
    
    for seg in transcription_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        label = seg.get("speaker_name") or speaker_name(int(seg.get("speaker") or 0))
        
        if groups and groups[-1]["speaker_name"] == label:
            groups[-1]["text"].append(text)
        else:
            groups.append({"speaker_name": label, "text": [text]})
    
    return "\n\n".join(
        f"{group['speaker_name']}: {' '.join(group['text']).strip()}"
        for group in groups
    ).strip()


def format_segments_with_speakers(
    audio_path: str,
    transcription_segments: List[Dict[str, Any]],
    num_clusters: Optional[int] = None,
    threshold: Optional[float] = None,
    min_duration_on: Optional[float] = None,
    min_duration_off: Optional[float] = None,
    engine: Optional[str] = None,
) -> str:
    """Diarize audio + align transcription segments; render speaker-separated transcript.

    Returns empty string if diarization can't run; caller should fall back to raw.
    """
    diarization_engine = (engine or os.environ.get("ALBION_DIARIZATION_ENGINE") or "sherpa").lower()
    if diarization_engine in ("off", "none", "no", "disabled"):
        return ""
    if not transcription_segments:
        return ""
    
    # Keep only segments with text + timestamps
    clean_segments = []
    for seg in transcription_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        clean_segments.append({
            "text": seg.get("text") or text,
            "start": seg.get("start"),
            "end": seg.get("end"),
        })
    if not clean_segments:
        return ""
    
    if diarization_engine in (
        "nemotron", "nemotron-3", "nvidia", "nvidia-nemotron-3", "nvidia-nemotron-3-diarization",
        "nvidia/nemotron-3-diarization", "nemotron-3-diarization",
    ):
        speaker_spans = get_nemotron_spans(
            audio_path,
            num_clusters=num_clusters,
        )
        if not speaker_spans:
            print("Nemotron returned no spans; falling back to sherpa-onnx")
            speaker_spans = get_speaker_spans(
                audio_path,
                num_clusters=num_clusters,
                threshold=threshold,
                min_duration_on=min_duration_on,
                min_duration_off=min_duration_off,
            )
    elif diarization_engine in (
        "pyannote", "pyannote3.1", "pyannote-3.1", "pyannote_3.1",
        "pyannote/speaker-diarization-3.1", "speaker-diarization-3.1",
    ):
        speaker_spans = get_pyannote_spans(
            audio_path,
            num_clusters=num_clusters,
        )
    else:
        speaker_spans = get_speaker_spans(
            audio_path,
            num_clusters=num_clusters,
            threshold=threshold,
            min_duration_on=min_duration_on,
            min_duration_off=min_duration_off,
        )
    if not speaker_spans:
        return ""   # no acoustic diarization - caller falls back to raw
    labeled = assign_speakers(clean_segments, speaker_spans)
    return render_speaker_transcript(labeled)
