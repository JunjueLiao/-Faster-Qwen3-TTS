#!/bin/bash
# Build the tokenized training fixture ($ASSETS/data/train_fixture.jsonl) and real-path split
# ($ASSETS/data/real_path_train.jsonl) using the pinned reference's finetuning/prepare_data.py.
set -euo pipefail
A=${ASSETS:?set ASSETS}
W=${WORK:?set WORK}/qwen3-tts/ws
HERE=$(cd "$(dirname "$0")" && pwd)
SHARD=${SHARD:-$(cd "$HERE/.." && pwd)/downloads/libritts/train.other.500-00000-of-00102.parquet}
PROBE_PY=${PROBE_PY:-$(cd "$HERE/.." && pwd)/probe/env/bin/python}

echo "== extracting 24 kHz wavs and raw jsonls from $SHARD"
"$PROBE_PY" -I "$HERE/build_fixture.py" "$SHARD" "$A/data"

echo "== encoding audio_codes with Qwen3-TTS-Tokenizer-12Hz on GPU ${CUDA_VISIBLE_DEVICES:-0}"
for split in train_fixture real_path; do
  RAW="$A/data/${split}_raw.jsonl"
  OUT="$A/data/${split}.jsonl"
  if [ "$split" = real_path ]; then OUT="$A/data/real_path_train.jsonl"; fi
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
    PYTHONPATH="$W/targets/reference" \
    HF_HOME="$A/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$A/env/bin/python" "$W/targets/reference/finetuning/prepare_data.py" \
      --device cuda:0 \
      --tokenizer_model_path "$A/models/Qwen3-TTS-Tokenizer-12Hz" \
      --input_jsonl "$RAW" \
      --output_jsonl "$OUT"
done

echo "== fixture summary"
"$A/env/bin/python" - "$A/data/train_fixture.jsonl" "$A/data/real_path_train.jsonl" <<'PY'
import json, sys
for p in sys.argv[1:]:
    rows = [json.loads(l) for l in open(p)]
    lens = sorted(len(r['audio_codes']) for r in rows)
    print(f'{p}: n={len(rows)}, audio_codes frames min={lens[0]} med={lens[len(lens)//2]} '
          f'mean={sum(lens)/len(lens):.1f} max={lens[-1]} groups={len(rows[0]["audio_codes"][0])}')
PY
echo FIXTURE_DONE
