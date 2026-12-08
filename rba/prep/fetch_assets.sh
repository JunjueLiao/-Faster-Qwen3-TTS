#!/bin/bash
# Populate $ASSETS with public Qwen3-TTS weights (hardlinked from local HF cache when present, else downloaded)
# and one public LibriTTS-R parquet shard for building the 24 kHz speech fixture.
#   ASSETS       task assets directory (required)
#   HF_ENDPOINT  optional Hugging Face mirror (default https://huggingface.co)
set -euo pipefail
A=${ASSETS:?set ASSETS}
HUB=${HF_ENDPOINT:-https://huggingface.co}
FORM_DL=${FORM_DL:-$(cd "$(dirname "$0")/.." && pwd)/downloads/libritts}
mkdir -p "$A/models" "$A/hf" "$A/data" "$FORM_DL"

materialize_model() {
  local repo=$1 name=$2
  local dst="$A/models/$name"
  if [ -f "$dst/config.json" ] && [ -f "$dst/model.safetensors" ]; then
    echo "== $name already present at $dst"
    return
  fi
  local cache_dir="$HOME/.cache/huggingface/hub/models--${repo//\//--}/snapshots"
  local snap=""
  if [ -d "$cache_dir" ]; then
    snap=$(ls -dt "$cache_dir"/* 2>/dev/null | head -n 1 || true)
  fi
  if [ -n "$snap" ] && [ -f "$snap/config.json" ]; then
    echo "== materializing $name from local HF cache $snap (hardlinking blobs)"
    "$A/env/bin/python" - "$snap" "$dst" <<'PY'
import os, shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for root, dirs, files in os.walk(src):
    rel = Path(root).relative_to(src)
    (dst / rel).mkdir(parents=True, exist_ok=True)
    for fn in files:
        sp = Path(root) / fn
        real = sp.resolve()
        dp = dst / rel / fn
        if dp.exists():
            dp.unlink()
        try:
            os.link(real, dp)
        except OSError:
            shutil.copy2(real, dp)
print('materialized', dst, 'files:', sum(1 for p in dst.rglob('*') if p.is_file()))
PY
  else
    echo "== downloading $repo from $HUB to $dst"
    HF_ENDPOINT="$HUB" "$A/env/bin/python" - "$repo" "$dst" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PY
  fi
}

materialize_model "Qwen/Qwen3-TTS-12Hz-1.7B-Base" "Qwen3-TTS-12Hz-1.7B-Base"
materialize_model "Qwen/Qwen3-TTS-Tokenizer-12Hz" "Qwen3-TTS-Tokenizer-12Hz"

SHARD="train.other.500-00000-of-00102.parquet"
if [ ! -s "$FORM_DL/$SHARD" ]; then
  echo "== downloading public LibriTTS-R shard $SHARD"
  curl -sSL --fail -o "$FORM_DL/$SHARD" "$HUB/datasets/parler-tts/libritts_r_filtered/resolve/main/other/$SHARD"
fi
ls -lh "$FORM_DL/$SHARD" "$A/models/Qwen3-TTS-12Hz-1.7B-Base" "$A/models/Qwen3-TTS-Tokenizer-12Hz"
echo FETCH_DONE
