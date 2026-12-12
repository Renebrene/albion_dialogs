#!/usr/bin/env bash
# DeepFilterNet venv: pinned torch/torchaudio compatible with deepfilternet 0.5.6.
# Run from project root:  bash scripts/setup_deepfilter_venv.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv-deepfilter/bin/python

if [ ! -x "$PY" ]; then
  uv venv .venv-deepfilter --python 3.11
  UV_HTTP_TIMEOUT=300 uv pip install --python "$PY" deepfilternet --only-binary deepfilterlib
fi

# deepfilternet 0.5.6 imports torchaudio.backend.common (removed in torchaudio>=2.6/2.11)
UV_HTTP_TIMEOUT=300 uv pip install --python "$PY" \
  'torch==2.5.1' 'torchaudio==2.5.1' \
  --index-url https://download.pytorch.org/whl/cpu

"$PY" -c "import torch, torchaudio; from df.enhance import enhance; print('torch', torch.__version__, '| torchaudio', torchaudio.__version__, '| df import ok')"

# Smoke test on 10 seconds of speech if a sample is available
SAMPLE=data/qa_60s.wav
if [ -f "$SAMPLE" ]; then
  ffmpeg -y -v error -i "$SAMPLE" -t 10 -ac 1 -ar 16000 -c:a pcm_s16le /tmp/df_sample.wav
  python3 - <<'PYEOF'
from denoise_audio import denoise_audio
out, _ = denoise_audio('/tmp/df_sample.wav', 'deepfilter', '/tmp/df_test')
import os
print('deepfilter smoke OK:', out, os.path.getsize(out), 'bytes')
PYEOF
fi
echo "DeepFilterNet venv ready."
