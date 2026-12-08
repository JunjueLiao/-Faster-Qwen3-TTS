# Baseline: Qwen3-TTS-12Hz-1.7B-Base SFT

## Workload and hardware

- **Repository and commit**: `targets/reference` at `ca60c1ba7a182acf289dbb4fd6db777067e4b893` (Qwen3-TTS `022e286` plus `project_dir=args.output_model_path` in `finetuning/sft_12hz.py`).
- **Entry point**: `finetuning/sft_12hz.py` (`train()`).
- **Model**: `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, 1.929B parameters in `bfloat16` (`talker` 1.917B including the 5-layer `code_predictor`, `speaker_encoder` 12.0M), `attn_implementation="flash_attention_2"`.
- **Hardware**: 1 × NVIDIA A100-SXM4-40GB (108 SMs, nominal HBM bandwidth 2.04 TB/s), 12 vCPUs.
- **Software**: Python 3.11.18, PyTorch 2.8.0+cu128, Triton 3.4.0, Transformers 4.57.3, Accelerate 1.12.0, flash-attn 2.8.3.post2 (`$ASSETS/env_freeze.txt`).
- **Per-GPU load**: `--batch_size 2`, `gradient_accumulation_steps = 4` (8 utterances per optimizer step), `--lr 2e-5`, `AdamW(weight_decay=0.01)` (betas 0.9 / 0.999, eps 1e-8; weights, gradients and optimizer state all `bfloat16`, no fp32 master weights upstream), `max_grad_norm = 1.0`, `Accelerator(mixed_precision="bf16", log_with="tensorboard")`.
- **One optimizer step** = 4 micro-steps, each: speaker encoder on the reference mels (detached) → text, codec and 15 codebook embeddings summed → 28-layer talker forward with cross-entropy on codebook 0 → code-predictor fine-tune forward with cross-entropy on codebooks 1–15 → `loss = outputs.loss + 0.3 * sub_talker_loss` → backward; on the 4th micro-step: gradient clipping and one AdamW step.
- **Fixture**: 256 public LibriTTS-R utterances (24 kHz, 5.00–14.88 s, mean 8.70 s; 63–187 codec frames at 12 Hz, 16 code groups), one shared 5.52 s reference wav.

## Timing (`bench.py baseline`: 3 independent cold-cache processes)

Plan: 4 warmup optimizer steps, then 2 windows × 12 optimizer steps (24 timed optimizer steps = 96 micro-steps, all inside epoch 0).

| Run | Window 0 (s) | Window 1 (s) | Total (s) | s / optimizer step | Window ratio | Peak alloc. (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| `ref_a` | 13.679 | 13.355 | 27.034 | 1.1264 | 1.0242 | 18.01 |
| `ref_b` | 13.568 | 13.459 | 27.028 | 1.1262 | 1.0081 | 18.01 |
| `ref_c` | 13.511 | 13.429 | 26.941 | 1.1225 | 1.0061 | 18.01 |
| **Frozen reference** | **13.586** | **13.414** | **27.001** | **1.1250** | **1.0128** | **18.01** |

- Range across the three runs: **0.34%**.
- Startup to the first optimizer step: about 11 s; a timing process takes about 43 s in total.
- The 113 micro-batch digests and the RNG fingerprints are identical in the three runs.

## Profile (`bench.py profile --iters 4`, torch.profiler)

The full tables are `task/baseline_profile.md` (categories, per-call GPU time, top kernels, top CPU ops) and `task/baseline_kernels.md` (kernel utilization report: SM coverage, waves, flags, repeated kernel chains).

- **Profiled span**: 4 optimizer steps (16 micro-steps) after the 4 warmup steps.
  - Host time per optimizer step under the profiler: 1.98, 1.81, 1.76, 1.81 s.
  - **GPU busy 1.78 s of a 7.20 s window (24.7%)**; 128,136 kernel launches in 4 optimizer steps (about 32,000 per optimizer step, 8,000 per micro-step) in 155 kernel classes on one stream.
- **Kernel time by category** (of 1.78 s):
  - GEMM: 534 ms (30%)
  - elementwise / reduce: 436 ms (24%)
  - memcpy / cast: 381 ms (21%)
  - optimizer (AdamW and gradient-norm multi-tensor kernels): 283 ms (16%)
  - attention (flash-attention 2 forward and backward): 92 ms (5%)
  - norm: 14 ms; conv (speaker encoder): 3 ms; other: 24 ms
- **GPU time inside the model calls, forward only** (16 micro-steps): talker 603 ms, of which the 28-layer backbone 599 ms (code predictor included: backbone 301 ms; codec head 1 ms); speaker encoder 55 ms.
- **Kernel utilization flags**: `short` classes (median < 5 µs) hold 323 ms (18.1% of kernel time, 56,084 launches); `under-filled` classes 67 ms (3.7%); `tail` classes 91 ms (5.1%); `skewed` classes 213 ms (11.9%).
- **Top CPU ops by self time** (4 optimizer steps, instrumented): `aten::mul`, `aten::mm`, `aten::copy_`, `aten::sum`, `aten::pow`, `aten::add_`, `aten::empty`, `aten::add`, `aten::empty_strided` — see the table in `task/baseline_profile.md`.
- No bytes model is included: derive one from the shapes (`bench/recipe.py`, the model config in `$ASSETS/models/Qwen3-TTS-12Hz-1.7B-Base/config.json`) as the `kernel-utilization-analysis` card describes.

## Deterministic repeatability

In deterministic mode (`torch.use_deterministic_algorithms(True, warn_only=False)`, cuDNN deterministic, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `FLASH_ATTENTION_DETERMINISTIC=1`, `flash_attn.*` wrapped to `deterministic=True`), two independent recordings of the 2-step case (`sft_2step`: 2 optimizer steps = 8 micro-steps) agree on **4,200 of 4,200 recorded tensors** (tier N0), and `python -m numerics selftest` passes all 12 mutations.
