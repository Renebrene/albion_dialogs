#!/usr/bin/env python3
"""Separate NVIDIA Nemotron-3 diarization worker.

Run with NeMo-Speech Python, e.g. `nemo-speech-venv/bin/python`.
Outputs JSON speaker spans [{start,end,speaker}].
No transcription is performed here; spans are aligned to Whisper output.
"""

from __future__ import annotations

import json
import sys
from typing import Any


def _speaker_id(speaker: Any) -> int:
    s = str(speaker).strip()
    tail = s.rsplit("_", 1)[-1]
    if tail.isdigit():
        return int(tail)
    # Numeric string / int
    if s.isdigit():
        return int(s)
    return 0


def main() -> int:
    if len(sys.argv) < 4:
        print("usage: nemotron_diarization_worker.py audio_path model_path output_json", file=sys.stderr)
        return 2
    
    audio_path, model_path, output_json = sys.argv[1], sys.argv[2], sys.argv[3]
    
    from nemo.collections.asr.models import SortformerEncLabelModel
    
    diar_model = SortformerEncLabelModel.restore_from(
        restore_path=model_path,
        map_location="cpu",   # diarization on CPU; transcription GPU can remain
        strict=False,
    )
    diar_model.eval()
    
    predicted_segments = diar_model.diarize(audio=[audio_path], batch_size=1, verbose=False)
    first = (predicted_segments or [[]])[0] or []
    
    spans = []
    for item in first:
        if isinstance(item, str):
            parts = item.strip().split()
            if len(parts) < 3:
                continue
            start_s, end_s, speaker = parts[0], parts[1], parts[2]
        else:
            # Some versions return tuples; handle (start,end,speaker)
            if len(item) < 3:
                continue
            start_s, end_s, speaker = item[0], item[1], item[2]
        
        try:
            start = float(start_s)
            end = float(end_s)
        except (TypeError, ValueError):
            continue
        
        spans.append({
            "start": start,
            "end": end,
            "speaker": _speaker_id(speaker),
        })
    
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(spans, f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())