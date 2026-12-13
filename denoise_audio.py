#!/usr/bin/env python3
"""Optional audio denoising for transcription preprocessing.

Backends:
  - off:      return original file
  - spectral: NumPy-only spectral NR ported from workspace/audio_cleanup/scripts/denoise.py
  - deepfilter: DeepFilterNet (if installed)

The output is a temporary 16 kHz mono WAV suitable for faster-whisper/diarization.
Original file is never modified.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# ----------------------------- spectral NR (ported) -----------------------------
# Ported from /home/alexice/Desktop/MEGA/workspace/audio_cleanup/scripts/denoise.py

import numpy as np


def _read_wav(path: str) -> Tuple[np.ndarray, int]:
    import struct
    with open(path, 'rb') as f:
        data = f.read()
    pos, fmt, raw = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        sz = struct.unpack('<I', data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + sz]
        if cid == b'fmt ':
            tag, nch, sr, _, _, bits = struct.unpack('<HHIIHH', body[:16])
            if tag == 0xFFFE:
                tag = struct.unpack('<H', body[24:26])[0]
            fmt = (tag, nch, sr, bits)
        elif cid == b'data':
            raw = body
        pos += 8 + sz + (sz & 1)
    if fmt is None or raw is None:
        raise ValueError('invalid wav')
    tag, nch, sr, bits = fmt
    if tag == 3 and bits == 32:
        x = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
    elif tag == 1 and bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float64) / 8388608.0
    elif tag == 1 and bits == 16:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    else:
        raise ValueError(f'unsupported wav fmt {tag} {bits}bit')
    return x.reshape(-1, nch), sr


def _write_wav_float(path: str, x: np.ndarray, sr: int) -> None:
    import struct
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    inter = x.reshape(-1)
    data = inter.tobytes()
    fmt = struct.pack('<HHIIHH', 3, x.shape[1], sr, sr * x.shape[1] * 4, x.shape[1] * 4, 32)
    chunks = b'fmt ' + struct.pack('<I', len(fmt)) + fmt
    chunks += b'data' + struct.pack('<I', len(data)) + data
    with open(path, 'wb') as f:
        f.write(b'RIFF' + struct.pack('<I', 4 + len(chunks)) + b'WAVE' + chunks)


def _stft(x, N, hop):
    win = np.hanning(N).astype(np.float64)
    pad = N
    xp = np.concatenate([np.zeros(pad), x, np.zeros(pad + N)])
    nf = 1 + (len(xp) - N) // hop
    idx = np.arange(N)[None, :] + hop * np.arange(nf)[:, None]
    frames = xp[idx] * win
    S = np.fft.rfft(frames, axis=1).T
    return S, win


def _istft(S, win, N, hop, length):
    frames = np.fft.irfft(S.T, n=N, axis=1) * win
    total = len(frames) * hop + N
    out = np.zeros(total)
    norm = np.zeros(total)
    w2 = win ** 2
    for i in range(len(frames)):
        s = i * hop
        out[s:s + N] += frames[i]
        norm[s:s + N] += w2
    out = out / np.maximum(norm, 1e-9)
    pad = N
    return out[pad:pad + length]


def _running_percentile(a, half, q):
    n = len(a)
    out = np.empty(n)
    pad = np.pad(a, (half, half), mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
    step = 64
    for i in range(0, n, step):
        j = min(n, i + step)
        out[i:j] = np.percentile(win[i:j], q, axis=1)
    return out


def _denoise_channel(x, sr, floor_db=-18.0, dd=0.98, release=0.85,
                     noise_pct=12.0, noise_scale=1.3, nr_enabled=1,
                     burst_min_frames=18, burst_ratio=2.0, burst_max_db=10.0, burst_smooth=45,
                     hf_abs_db=-42.0, loud_ratio_db=-12.0, loud_level_db=-25.0,
                     loud_max_db=10.0, loud_min_frames=10, thump_max_db=0.0, verbose=False):
    N, hop = 2048, 512
    S, win = _stft(x, N, hop)
    F, Tn = S.shape
    P = np.abs(S) ** 2
    fq = np.fft.rfftfreq(N, 1 / sr)

    Nz = np.percentile(P, noise_pct, axis=1) * noise_scale
    Nz = np.maximum(Nz, 1e-14)

    if nr_enabled:
        G = np.zeros_like(P)
        prev = P[:, 0]
        for t in range(Tn):
            gamma = P[:, t] / Nz
            xi = dd * (prev / Nz) + (1.0 - dd) * np.maximum(gamma - 1.0, 0.0)
            g = xi / (1.0 + xi)
            G[:, t] = g
            prev = P[:, t]
        Gfloor = 10 ** (floor_db / 20.0)
        G = np.maximum(G, Gfloor)
    else:
        G = np.ones_like(P)
        Gfloor = 1.0

    hf = (fq >= 3500) & (fq <= 12000)
    lf = (fq >= 150) & (fq <= 800)
    E_hf = P[hf].sum(axis=0) + 1e-14
    E_lf = P[lf].sum(axis=0) + 1e-14
    tilt = E_hf / E_lf
    base = _running_percentile(tilt, 480, 25)
    hf_db = 10 * np.log10(E_hf + 1e-14)
    cand = (tilt > base * burst_ratio) & (hf_db > hf_abs_db)
    bursts = np.zeros(Tn, dtype=bool)
    i = 0
    while i < Tn:
        if cand[i]:
            j = i
            while j < Tn and cand[j]:
                j += 1
            if (j - i) >= burst_min_frames:
                bursts[i:j] = True
            i = j
        else:
            i += 1
    att = np.zeros(Tn)
    if bursts.any():
        excess = 10 * np.log10(np.maximum(tilt[bursts] / base[bursts], 1.0))
        db = np.clip(2.0 + 0.45 * (excess - 8.0), 0.0, burst_max_db)
        att[bursts] = db
    if att.any():
        k = np.ones(burst_smooth) / burst_smooth
        att_s = np.maximum(np.convolve(att, k, mode='same'), 0.0)
        shape = np.where(fq < 800, 0.30, np.where(fq < 1500, 0.60, 1.0))
        G = G * (10 ** (-(att_s[None, :] * shape[:, None]) / 20.0))

    # loud contact suppressor
    hb = (fq >= 2500) & (fq <= 10000)
    lb = (fq >= 150) & (fq <= 900)
    lvl = 10 * np.log10(np.mean(P, axis=0) + 1e-20)
    hl = 10 * np.log10((P[hb].sum(axis=0) + 1e-20) / (P[lb].sum(axis=0) + 1e-20))
    cand2 = (hl > loud_ratio_db) & (lvl > loud_level_db)
    loud = np.zeros(Tn, dtype=bool)
    i = 0
    while i < Tn:
        if cand2[i]:
            j = i
            while j < Tn and cand2[j]:
                j += 1
            if (j - i) >= loud_min_frames:
                loud[i:j] = True
            i = j
        else:
            i += 1
    if loud.any():
        excess = np.maximum(hl[loud] - loud_ratio_db, 0.0)
        db = np.clip(2.0 + 0.35 * excess, 0.0, loud_max_db)
        env = np.zeros(Tn)
        env[loud] = db
        a = 0.0
        for t in range(Tn):
            a = env[t] if env[t] > a else a * 0.995
            env[t] = a
        shape2 = np.where(fq < 800, 0.40, np.where(fq < 1500, 0.70, 1.0))
        G = G * (10 ** (-(env[None, :] * shape2[:, None]) / 20.0))

    # thump suppressor
    lfb = (fq >= 35) & (fq < 280)
    lf_env = 10 * np.log10(np.mean(P[lfb], axis=0) + 1e-20)
    lf_base = _running_percentile(lf_env, 480, 25)
    thump = np.zeros(Tn, dtype=bool)
    for t in range(3, Tn):
        rise = lf_env[t] - lf_env[t - 3]
        if rise > 8.0 and lf_env[t] > lf_base[t] + 10.0:
            j = t
            while j < min(Tn, t + 12) and lf_env[j] > lf_base[j] + 6.0:
                j += 1
            if (j - t) <= 11:
                thump[t] = True
    if thump.any() and thump_max_db > 0:
        env2 = np.zeros(Tn)
        env2[thump] = thump_max_db
        a = 0.0
        for t in range(Tn):
            a = env2[t] if env2[t] > a else a * 0.97
            env2[t] = a
        shape3 = np.where(fq < 300, 1.0, np.where(fq < 600, 0.35, 0.0))
        G = G * (10 ** (-(env2[None, :] * shape3[:, None]) / 20.0))

    for t in range(1, Tn):
        G[:, t] = np.maximum(G[:, t], release * G[:, t - 1])
    for t in range(1, Tn):
        G[:, t] = 0.55 * G[:, t - 1] + 0.45 * G[:, t]
    G = np.maximum(G, Gfloor * 0.7)

    Gs = G.copy()
    if F > 2:
        k = np.array([0.25, 0.5, 0.25])
        Gs = np.apply_along_axis(lambda c: np.convolve(c, k, mode='same'), 0, Gs)
        Gs = np.maximum(Gs, Gfloor)
    Y = S * Gs
    y = _istft(Y, win, N, hop, len(x))
    return y, bursts


def _denoise_mono_chunked(x: np.ndarray, sr: int, cfg: dict, chunk_sec: float = 120.0, overlap_sec: float = 3.0) -> np.ndarray:
    """Denoise long mono audio in overlapping chunks (bounded memory).

    Whole-file STFT keeps several full-size float/complex matrices; for long
    files that is multiple GB. Chunked processing with linear crossfade in
    overlap regions keeps memory roughly constant and avoids boundary clicks.
    """
    chunk = max(1, int(chunk_sec * sr))
    overlap = max(0, min(int(overlap_sec * sr), chunk // 2))
    total = len(x)
    out = np.zeros(total, dtype=np.float64)
    weight = np.zeros(total, dtype=np.float64)
    step = chunk - overlap if overlap else chunk
    start = 0
    while start < total:
        end = min(total, start + chunk)
        seg = x[start:end]
        y, _ = _denoise_channel(seg, sr, **cfg)
        w = np.ones(end - start, dtype=np.float64)
        if overlap and start > 0:
            w[:overlap] = np.linspace(0.0, 1.0, overlap, endpoint=False)
        if overlap and end < total:
            w[-overlap:] = np.linspace(1.0, 0.0, overlap, endpoint=False)
        out[start:end] += y * w
        weight[start:end] += w
        if end >= total:
            break
        start += step
    return out / np.maximum(weight, 1e-9)


def denoise_wav_spectral(src: str, dst: str, cfg: Optional[Dict[str, Any]] = None) -> str:
    cfg = dict(cfg or {})
    x, sr = _read_wav(src)
    if x.shape[1] > 1:
        # mixdown to mono for ASR
        x = np.mean(x, axis=1, keepdims=True)
    mono = x[:, 0]
    if len(mono) > 180 * sr:
        y = _denoise_mono_chunked(mono, sr, cfg)
    else:
        y, _ = _denoise_channel(mono, sr, **cfg)
    _write_wav_float(dst, y.reshape(-1, 1), sr)
    return dst

# ----------------------------- ffmpeg helpers -----------------------------

def _run(cmd: list[str], timeout: int = 3600) -> None:
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or 'command failed')[-2000:])


def prepare_wav_16k_mono(src: str, dst: str) -> str:
    """Decode any media to 16k mono PCM WAV for denoising/ASR."""
    _run([
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
        '-i', src,
        '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le',
        dst,
    ])
    return dst


# ----------------------------- backends -----------------------------

def _deepfilter_cli():
    """Find DeepFilterNet CLI (supports separate venv)."""
    candidates = []
    env = os.environ.get('ALBION_DEEPFILTER_BIN')
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    candidates += [
        here / '.venv-deepfilter' / 'bin' / 'deepFilter',
        here / '.venv-deepfilter' / 'bin' / 'deep-filter',
        Path.home() / '.venv-deepfilter' / 'bin' / 'deepFilter',
    ]
    for c in candidates:
        if c.exists():
            return [str(c)]
    from shutil import which
    for name in ('deepFilter', 'deep-filter'):
        p = which(name)
        if p:
            return [p]
    py = os.environ.get('ALBION_DEEPFILTER_PYTHON')
    py_candidates = [Path(py)] if py else []
    py_candidates += [here / '.venv-deepfilter' / 'bin' / 'python']
    for p in py_candidates:
        if p.exists():
            return [str(p), '-m', 'df.enhance']
    return None


def deepfilter_available() -> bool:
    try:
        from df.enhance import enhance  # noqa: F401
        return True
    except Exception:
        pass
    return _deepfilter_cli() is not None


def denoise_with_deepfilter(src_wav: str, dst_wav: str) -> str:
    """Denoise with DeepFilterNet. Output normalized to 16k mono wav."""
    cli = _deepfilter_cli()
    if cli:
        out_dir = str(Path(dst_wav).parent)
        cmd = cli + ['-o', out_dir, src_wav]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout or 'deepFilter failed')[-2000:])
        src_name = Path(src_wav).stem
        candidates = sorted(Path(out_dir).glob(src_name + '*DeepFilter*.wav'), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            candidates = sorted(Path(out_dir).glob('*DeepFilter*.wav'), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            cand2 = Path(out_dir) / (src_name + '.wav')
            if cand2.exists() and str(cand2) != src_wav:
                candidates = [cand2]
        if not candidates:
            raise RuntimeError('DeepFilterNet produced no output file')
        produced = str(candidates[0])
        prepare_wav_16k_mono(produced, dst_wav)
        if produced != dst_wav:
            try:
                os.unlink(produced)
            except Exception:
                pass
        return dst_wav

    from df.enhance import enhance, init_df, load_audio, save_audio
    model, df_state, _ = init_df()
    audio, _ = load_audio(src_wav, sr=df_state.sr())
    enhanced = enhance(model, df_state, audio)
    save_audio(dst_wav, enhanced, df_state.sr())
    prepare_wav_16k_mono(dst_wav, dst_wav + '.16k.wav')
    os.replace(dst_wav + '.16k.wav', dst_wav)
    return dst_wav


SPECTRAL_DEFAULT_CFG = {
    'nr_enabled': 1,
    'floor_db': -18.0,
    'noise_pct': 12,
    'noise_scale': 1.3,
    'burst_ratio': 2.0,
    'burst_min_frames': 18,
    'burst_max_db': 10,
    'burst_smooth': 45,
    'hf_abs_db': -42.0,
    'loud_ratio_db': -12.0,
    'loud_level_db': -25.0,
    'loud_max_db': 10.0,
    'loud_min_frames': 10,
    'thump_max_db': 0.0,
}


def denoise_audio(src_path: str, backend: str = 'off', work_dir: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """Return (path_to_use, temp_path_or_None).

    If backend is off/unavailable, returns (src_path, None).
    """
    backend = (backend or 'off').lower().strip()
    if backend in ('off', 'none', '', 'false', '0'):
        return src_path, None

    work = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / 'albion_denoise'
    work.mkdir(parents=True, exist_ok=True)
    base = Path(src_path).stem
    prepared = str(work / f'{base}.16k.wav')
    cleaned = str(work / f'{base}.{backend}.wav')

    prepare_wav_16k_mono(src_path, prepared)

    if backend == 'spectral':
        denoise_wav_spectral(prepared, cleaned, SPECTRAL_DEFAULT_CFG)
    elif backend == 'deepfilter':
        if not deepfilter_available():
            raise RuntimeError('DeepFilterNet не установлен. Установите: pip install deepfilternet')
        denoise_with_deepfilter(prepared, cleaned)
    else:
        return src_path, None

    # we can remove intermediate prepared file
    try:
        if prepared != cleaned and os.path.exists(prepared):
            os.unlink(prepared)
    except Exception:
        pass
    return cleaned, cleaned


def noise_reduction_status() -> Dict[str, Any]:
    return {
        'off': {'available': True},
        'spectral': {'available': True, 'note': 'NumPy spectral NR (audio_cleanup/denoise.py)'},
        'deepfilter': {'available': deepfilter_available(), 'note': 'DeepFilterNet (pip install deepfilternet)'},
    }


# ----------------------------- loudness (Громче) -----------------------------
# Speech/dialogue loudness target: -16 LUFS integrated (podcast/dialogue
# adaptation of EBU R128), true-peak ceiling -1.5 dBTP headroom.
LOUDNORM_I = -16.0
LOUDNORM_TP = -1.5
LOUDNORM_LRA = 11.0
_LOUD_COMP = "acompressor=threshold=-18dB:ratio=2:attack=5:release=150:makeup=1"


def normalize_loudness(src_path: str, dst_wav: str, target_i: float = LOUDNORM_I,
                       true_peak: float = LOUDNORM_TP, lra: float = LOUDNORM_LRA) -> str:
    """Normalize loudness to target LUFS with gentle compression + true-peak headroom.

    Two-pass ffmpeg loudnorm (measurement pass, then measured linear/dynamic pass).
    A mild compressor runs before loudnorm in both passes. Output: WAV used for ASR/mp3.
    """
    import json as _json

    def _ffmpeg(args):
        return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3600)

    chain = f"{_LOUD_COMP},loudnorm=I={target_i}:TP={true_peak}:LRA={lra}"
    # Pass 1: measure
    r1 = _ffmpeg(['ffmpeg', '-hide_banner', '-i', src_path, '-vn', '-af',
                  chain + ':print_format=json', '-f', 'null', '-'])
    measured = None
    if r1.returncode == 0:
        err = r1.stderr or ''
        start = err.rfind('{')
        if start >= 0:
            try:
                measured = _json.loads(err[start:err.rfind('}') + 1])
            except Exception:
                measured = None
    if measured:
        af2 = (
            f"{_LOUD_COMP},loudnorm=I={target_i}:TP={true_peak}:LRA={lra}"
            f":measured_I={measured.get('input_i')}:measured_TP={measured.get('input_tp')}"
            f":measured_LRA={measured.get('input_lra')}:measured_thresh={measured.get('input_thresh')}"
            f":offset={measured.get('target_offset')}:linear=true"
        )
    else:
        af2 = chain
    r2 = _ffmpeg(['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', src_path,
                  '-vn', '-af', af2, '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', dst_wav])
    if r2.returncode != 0:
        raise RuntimeError((r2.stderr or 'loudnorm failed')[-2000:])
    return dst_wav


def to_mp3_320_stereo(src_path: str, dst_mp3: str) -> str:
    """Render downloadable result audio: MP3 320 kbps stereo (only result format)."""
    _run([
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
        '-i', src_path,
        '-vn', '-ac', '2', '-ar', '44100', '-b:a', '320k', '-codec:a', 'libmp3lame',
        dst_mp3,
    ])
    return dst_mp3
