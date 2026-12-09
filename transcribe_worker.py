#!/usr/bin/env python3
"""Separate-process transcription worker.

Parent kills this process on hard stop. Streams segment events over a
multiprocessing Queue. Pause uses an event; stop uses cancel event + terminate.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

def _is_oom_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(needle in msg for needle in [
        "out of memory",
        "cuda failed with error out of memory",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "cuda_error_out_of_memory",
    ])


def _retry_attempts(device: str, compute_type: str) -> list:
    attempts = [(device, compute_type)]
    if device == "cuda":
        if compute_type != "int8":
            attempts.append(("cuda", "int8"))
        attempts.append(("cpu", "float32"))
    return attempts


def _setup_cuda_libraries() -> None:
    try:
        import ctypes
    except Exception:
        return
    lib_dirs = [
        os.environ.get("CUDA_LIBRARY_PATH", ""),
        "/usr/local/lib/ollama/cuda_v12",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/lib",
    ]
    wanted = ["libcublasLt.so.12", "libcublas.so.12", "libcudart.so.12"]
    for directory in lib_dirs:
        if not directory or not os.path.isdir(directory):
            continue
        os.environ["LD_LIBRARY_PATH"] = directory + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        loaded = False
        for name in wanted:
            p = os.path.join(directory, name)
            if os.path.exists(p):
                try: ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL); loaded=True
                except OSError: pass
        if loaded:
            break


class WorkerCancelled(Exception):
    pass


def check_cancel_stop(cancel_event, pause_event=None) -> bool:
    """Block while paused. Return True if cancellation requested."""
    if pause_event is not None:
        while pause_event.is_set() and not cancel_event.is_set():
            import time
            time.sleep(0.05)
    return cancel_event.is_set()


def transcribe_worker(
    output_queue,
    cancel_event,
    pause_event,
    audio_path: str,
    model_size: str,
    language: Optional[str],
    device: str,
    compute_type: str,
    vad_filter: bool,
    vad_parameters: Optional[Dict[str, Any]],
    comments: str,
) -> None:
    """Worker entry point. Emits segment/worker_done/error events."""
    try:
        _setup_cuda_libraries()
        import torch
        import faster_whisper
        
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
            segments = None
            try:
                model_kwargs = {"device": attempt_device, "compute_type": attempt_compute_type}
                if vad_parameters:
                    model_kwargs["vad_parameters"] = vad_parameters
                
                if check_cancel_stop(cancel_event, pause_event):
                    output_queue.put({"type": "worker_done"})
                    return
                
                model = faster_whisper.WhisperModel(model_size, **model_kwargs)
                segments, info = model.transcribe(audio_path, **transcribe_kwargs)
                
                for segment in segments:
                    if check_cancel_stop(cancel_event, pause_event):
                        break
                    output_queue.put({
                        "type": "segment",
                        "text": segment.text,
                        "start": getattr(segment, "start", None),
                        "end": getattr(segment, "end", None),
                    })
                
                output_queue.put({"type": "worker_done"})
                return
            except WorkerCancelled:
                output_queue.put({"type": "worker_done"})
                return
            except RuntimeError as e:
                last_error = e
                can_retry = (
                    _is_oom_error(e)
                    and attempt_idx < len(attempts) - 1
                    and cancel_event.is_set() is False
                )
                if not can_retry:
                    raise
                # retry cuda int8 / cpu float32
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            finally:
                try:
                    if segments is not None and hasattr(segments, "close"):
                        segments.close()
                except Exception:
                    pass
                try:
                    if model is not None:
                        del model
                except Exception:
                    pass
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        
        if last_error:
            raise last_error
    except Exception as e:
        try:
            output_queue.put({"type": "error", "message": str(e)})
        except Exception:
            pass
