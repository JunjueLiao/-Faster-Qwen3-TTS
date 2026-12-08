#!/bin/bash
# Standalone Python environment for the Qwen3-TTS SFT task under $ASSETS/env.
#
#   ASSETS     task assets directory (required)            ENV_DIR  where to build (default $ASSETS/env)
#   CONDA      conda executable (default conda on PATH)    PIP_INDEX_URL / PIP_EXTRA_INDEX_URL honoured by pip
#
# Packages: the exact versions of the repository owner's environment (owner_env_freeze.txt: Python 3.11.18,
# torch 2.8.0+cu128, transformers 4.57.3, accelerate 1.12.0, flash-attn 2.8.3.post2 prebuilt wheel, ...), minus the
# editable qwen-tts install (the judge imports qwen_tts from the tree under test), minus the CUDA 13 libraries that
# nothing in this stack imports, and minus the cuda-toolkit / cuda-bindings / cuda-pathfinder meta packages.
set -euo pipefail
A=${ASSETS:?set ASSETS}
E=${ENV_DIR:-$A/env}
CONDA=${CONDA:-conda}
HERE=$(cd "$(dirname "$0")" && pwd)

[ -x "$E/bin/python" ] || "$CONDA" create -y -q -p "$E" python=3.11.18 pip wheel
PIP="$E/bin/pip"

# Host compilers, the versions the owner's environment has (GCC 13.4, ninja 1.13.2): torch.utils.cpp_extension and
# nvcc need a host C++ compiler, and the system gcc here has no C++ front end (no cc1plus). conda only links the
# plain names on activation, which the sandbox does not run, so link them here: `$ASSETS/env/bin` is first on PATH.
if ! [ -x "$E/bin/x86_64-conda-linux-gnu-g++" ]; then
  echo "== conda: gcc_impl_linux-64 / gxx_impl_linux-64 13.4.0, ninja"
  "$CONDA" install -y -q -p "$E" -c conda-forge gcc_impl_linux-64=13.4.0 gxx_impl_linux-64=13.4.0 ninja=1.13.2
fi
for pair in gcc:x86_64-conda-linux-gnu-gcc g++:x86_64-conda-linux-gnu-g++ cc:x86_64-conda-linux-gnu-gcc c++:x86_64-conda-linux-gnu-g++; do
  link=${pair%%:*} target=${pair##*:}
  [ -e "$E/bin/$link" ] || ln -s "$target" "$E/bin/$link"
done
"$CONDA" list -p "$E" --export > "$A/env_conda.txt" 2>/dev/null || true
req=$(mktemp)
grep -v -E '^(-e |packaging @ )' "$HERE/owner_env_freeze.txt" \
  | grep -v -E '^(nvidia-cublas|nvidia-cudnn-cu13|nvidia-cuda-cccl|nvidia-cuda-cupti|nvidia-cuda-nvrtc|nvidia-cuda-runtime|nvidia-cufft|nvidia-cufile|nvidia-curand|nvidia-cusolver|nvidia-cusparse|nvidia-cusparselt-cu13|nvidia-nccl-cu13|nvidia-nvjitlink|nvidia-nvshmem-cu13|nvidia-nvtx|cuda-toolkit|cuda-bindings|cuda-pathfinder)==' \
  > "$req"
echo "== pip install $(wc -l < "$req") pinned packages (--no-deps: the freeze is the full closure; the owner's set has "
echo "   pillow 13.0.0 against gradio's pillow<13, which a resolving install refuses)"
"$PIP" install -q --upgrade pip
"$PIP" install -q --no-deps -r "$req" --extra-index-url https://download.pytorch.org/whl/cu128
rm -f "$req"
"$PIP" check || true
"$PIP" freeze > "$A/env_freeze.txt"
# console scripts carry the interpreter path of the build location: an environment built elsewhere and moved (as the
# first one here was: assets/env.new -> assets/env) has `pip`, `torchrun`, ... pointing at a path that no longer exists
python_bin=$(ls "$E"/bin/python3.* 2>/dev/null | sort -V | tail -n 1)
for f in "$E"/bin/*; do
  if [ -f "$f" ] && head -c 3 "$f" | grep -q '^#!' && head -n 1 "$f" | grep -q '/bin/python' && ! head -n 1 "$f" | grep -q "^#!$python_bin"; then
    sed -i "1s|^#!.*python[^ ]*|#!$python_bin|" "$f"
    echo "   shebang repaired: $(basename "$f")"
  fi
done

echo "== verify isolation (qwen_tts must NOT import without PYTHONPATH)"
if (cd /tmp && "$E/bin/python" -c "import qwen_tts") 2>/dev/null; then
  echo "ERROR: qwen_tts is importable from the environment; it must come from the tree under test"
  exit 1
fi
echo "isolation ok"

echo "== verify stack on GPU"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$E/bin/python" - <<'PY'
import torch, triton, transformers, accelerate, flash_attn, librosa, soundfile, safetensors, numpy
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(),
      'triton', triton.__version__, 'transformers', transformers.__version__, 'accelerate', accelerate.__version__,
      'flash_attn', flash_attn.__version__, 'numpy', numpy.__version__)
print('gpu', torch.cuda.device_count(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
q = torch.randn(2, 16, 64, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
from flash_attn import flash_attn_func
out = flash_attn_func(q, q, q, causal=True, deterministic=True)
out.float().sum().backward()
torch.cuda.synchronize()
print('flash_attn deterministic backward ok', float(q.grad.float().abs().mean()))
f = torch.compile(lambda a: torch.nn.functional.silu(a * 2).sum())
print('torch.compile ok', float(f(torch.randn(1024, 1024, device='cuda'))))
PY
echo ENV_DONE
