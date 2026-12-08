# Reproducing round 30

Use a Linux host with one idle A100-SXM4-40GB, CUDA 12.8-compatible tools, Conda and Git. With the original prepared assets, run the following from the evidence checkout.

```bash
export ASSETS=/home/minic/rba/work/rba_runs/qwen3-tts/assets
bash rba/reproduce.sh
```

The runner prints its temporary working directory. It verifies the frozen manifest, checks out the exact reference and candidate, runs paired reference/candidate/reference timing and all correctness gates, then trains, saves and reloads a checkpoint. Results are in runs/recheck and runs/real-path inside that directory. Keep this directory outside the candidate tree.

## Rebuilding the original assets

Use a clean container or host with a writable volume mounted at the ASSETS path above. The frozen JSONL contains absolute audio paths and is byte-hashed. Run these commands from the evidence checkout. The original fixture extractor requires a separate Python with pyarrow.

```bash
set -eu
export ASSETS=/home/minic/rba/work/rba_runs/qwen3-tts/assets
export WORK=$(mktemp -d)
export FORM_DL="$WORK/shard"
mkdir -p "$ASSETS" "$WORK/qwen3-tts/ws/targets" "$FORM_DL"
git clone . "$WORK/qwen3-tts/ws/targets/reference"
git -C "$WORK/qwen3-tts/ws/targets/reference" checkout --detach ca60c1ba7a182acf289dbb4fd6db777067e4b893
bash rba/prep/install_env.sh
"$ASSETS/env/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download
for model, rev in [
    ("Qwen3-TTS-12Hz-1.7B-Base", "fd4b254389122332181a7c3db7f27e918eec64e3"),
    ("Qwen3-TTS-Tokenizer-12Hz", "7dd38ad4e9bad454aae9cd937d0cd577604fe229"),
]:
    snapshot_download("Qwen/" + model, revision=rev, local_dir=os.path.join(os.environ["ASSETS"], "models", model))
PY
bash rba/prep/fetch_assets.sh
export SHARD="$FORM_DL/train.other.500-00000-of-00102.parquet"
echo "74946dc4f3e6e318fe4de8db399585761303a16abaebeaf17184f61414a64188  $SHARD" | sha256sum -c -
conda create -y -p "$WORK/extractor" -c conda-forge python=3.11 pyarrow
PROBE_PY="$WORK/extractor/bin/python" bash rba/prep/build_fixture.sh
```

The frozen judge fingerprints its two large weight files by size and nanosecond mtime. For newly downloaded private copies, check the original content hashes before restoring the recorded timestamps. The other inputs are checked by SHA-256 directly by the judge.

```bash
(
set -eu
cd "$ASSETS/models/Qwen3-TTS-12Hz-1.7B-Base"
echo '38fc7fc51c5e776e840414b6fd443962e9411b9654888fd7913e4da643cb857c  model.safetensors' | sha256sum -c -
echo '836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258  speech_tokenizer/model.safetensors' | sha256sum -c -
touch -m -d @1796387966.789114159 model.safetensors
touch -m -d @1796387990.728232674 speech_tokenizer/model.safetensors
)
bash rba/reproduce.sh
```

The original paired timing was 1.0993 to 0.2127 seconds per steady-state iteration. The original Gate 3 decision records 32 optimizer steps at seed 10, checks loss finiteness throughout, and compares seven early-step statistics from the first one to four updates against six frozen reference seeds. It measures short-run training equivalence. The held-out checkpoint reload and generation are functional checks. No speech-quality non-inferiority study is included.
