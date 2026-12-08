#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
export ASSETS=${ASSETS:?set ASSETS to the prepared assets directory}
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen-round30.XXXXXXXX")
echo "Reproduction workspace: $work"
cd "$work"
cp -r "$here"/{bench,numerics,task,switches} .
cp "$here/judge.sha256" .
sha256sum -c judge.sha256
mkdir targets
git clone -q --no-checkout "$repo" Qwen3-TTS
git -C Qwen3-TTS checkout -q --detach 0aac983e682cdf2dc654a0b1f79b772ff7edd753
git clone -q --no-checkout "$repo" targets/reference
git -C targets/reference checkout -q --detach ca60c1ba7a182acf289dbb4fd6db777067e4b893
source "$here/sandbox.env"
touch task/final-evaluation
config=switches/round30-direct-norm-gradients.json
python bench/bench.py check --tree Qwen3-TTS --config "$config" --final --out runs/recheck
TREE=Qwen3-TTS CONFIG="$config" OUT=runs/real-path bash "$here/real-path.sh"
