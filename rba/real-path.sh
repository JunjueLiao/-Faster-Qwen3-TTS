#!/bin/bash
# Real-path check for Qwen3-TTS-12Hz-1.7B-Base SFT:
#   1. Runs 1 epoch (24 disjoint 24 kHz utterances = 12 micro-steps = 3 optimizer steps) of finetuning/sft_12hz.py
#      with the per-GPU load of GOAL.md (bs=2, grad_accum=4, lr=2e-5), saving checkpoint-epoch-0.
#   2. Loads checkpoint-epoch-0 with Qwen3TTSModel.from_pretrained and runs a short custom-voice generation
#      to confirm the saved checkpoint is complete and usable.
#
# Variables set by goal/clawo/real_path.sh:
#   TREE    candidate directory named in ws/FINAL.json
#   CONFIG  switch file ({"environment": {...}}), or empty
#   OUT     output directory under ws/runs/clawo-final/
set -euo pipefail
W=$PWD
mkdir -p "$OUT"
if [ -n "${CONFIG:-}" ]; then
  switches=$(python3 -c 'import json, re, shlex, sys
for k, v in (json.load(open(sys.argv[1])).get("environment") or {}).items():
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
        sys.exit(f"switch file: {k!r} is not a variable name")
    print(f"export {k}={shlex.quote(str(v))}")' "$CONFIG")
  eval "$switches"
fi
cd "$TREE"
export PYTHONPATH="$PWD:$PWD/finetuning"

MODEL_PATH="${ASSETS:?set ASSETS}/models/Qwen3-TTS-12Hz-1.7B-Base"
REAL_JSONL="$ASSETS/data/real_path_train.jsonl"
CKPT_ROOT="$W/$OUT/ckpt"

# 1. Real training run through epoch 0 and checkpoint save
start=$(date +%s)
python finetuning/sft_12hz.py \
  --init_model_path "$MODEL_PATH" \
  --output_model_path "$CKPT_ROOT" \
  --train_jsonl "$REAL_JSONL" \
  --batch_size 2 \
  --lr 2e-5 \
  --num_epochs 1 \
  --speaker_name speaker_test \
  > "$W/$OUT/train.log" 2>&1
echo "train: 1 epoch (24 samples, 3 optimizer steps) + checkpoint save in $(( $(date +%s) - start )) s"

# 2. Verify saved checkpoint files and load + run short inference
CKPT="$CKPT_ROOT/checkpoint-epoch-0"
test -s "$CKPT/model.safetensors"
test -s "$CKPT/config.json"

start=$(date +%s)
python - "$CKPT" > "$W/$OUT/load_infer.log" 2>&1 <<'PY'
import sys, numpy as np, torch
from qwen_tts import Qwen3TTSModel

ckpt = sys.argv[1]
tts = Qwen3TTSModel.from_pretrained(
    ckpt,
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)
wavs, sr = tts.generate_custom_voice(
    text="Hello, this is a checkpoint verification test.",
    speaker="speaker_test",
    max_new_tokens=32,
)
assert sr == 24000, f"unexpected sample rate {sr}"
assert len(wavs) == 1 and wavs[0].size > 0, "empty waveform"
assert np.isfinite(wavs[0]).all(), "non-finite waveform"
print(f"loaded {ckpt}: sr={sr} samples={wavs[0].size} rms={float(np.sqrt(np.mean(wavs[0]**2))):.4f}")
PY
echo "checkpoint load + infer: ok in $(( $(date +%s) - start )) s"
