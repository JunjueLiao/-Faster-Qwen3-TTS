# Faster-Qwen3-TTS

**5.1683× faster steady-state supervised fine-tuning of Qwen3-TTS-12Hz-1.7B-Base on one NVIDIA A100-SXM4-40GB.** The frozen ResearchBoost-Agent judge returned **PASS at Tier N1** on the optimized training code. This measurement covers training iterations. Speech generation speed and perceptual quality were outside the benchmark.

| Paired final measurement | Seconds per iteration | Speedup |
| --- | ---: | ---: |
| Reference | 1.0993 | 1.0000× |
| Optimized | 0.2127 | **5.1683×** |

The judge timed reference → candidate → reference on a [LibriTTS-R fixture](rba/prep/fetch_assets.sh) with BF16, FlashAttention 2, batch size 2, four gradient accumulation steps and a learning rate of 2e-5. Each timed iteration is one optimizer step. Codex (`gpt-6.2-astra`) optimized the training entry point against reference commit `ca60c1b`. The judged candidate is `0aac983e682cdf2dc654a0b1f79b772ff7edd753`. [Final measurement and configuration](rba/runs/final/check.json)

## Startup cost and break-even

**Short runs can take longer with the optimizations enabled.** In the paired benchmark, the optimized process took 1.3 s longer overall even though each steady-state step was faster.

| Elapsed time on one A100 | Reference | Optimized |
| --- | ---: | ---: |
| Start through the first completed optimizer step | 10.6 s | 35.7 s |
| Full benchmark process (4 warm-up steps + 24 timed steps) | 42.2 s | 43.5 s |

The extra 25.1 s at startup takes **about 28 additional optimizer steps** to recover at the measured steady-state saving of 0.8866 s per step. This estimate assumes a constant step time. The first step is included in warm-up.

Reference times are the mean of the two [reference runs](rba/runs/final/check.json#L144-L342). The process times cover the timing benchmark only. Checkpoint saving and generation were tested separately. [Timing protocol](rba/bench/bench.json) · [Optimizer step timer](rba/bench/timing.py#L286-L295)

## Statistical validation

- **Two-step numerical check.** Of 4,200 comparisons, 1,118 were bitwise identical and 119 exceeded their diagnostic thresholds. The report records zero exact-check failures and zero dtype or precision-mode changes. [Numerical comparison](rba/runs/final/compare.json) · [Final verdict](rba/runs/final/check.json)
- **Training trajectory.** All recorded losses stayed finite over 32 optimizer steps on 256 fixture utterances. The judge compared seven early-step statistics for candidate seed 10 against variability measured on six reference seeds. The statistics cover losses, gradient norm and parameter updates in the first one to four steps. All seven fell within the frozen 3σ bounds. The largest absolute deviation was 2.29σ for the first update to small talker weights. [Endpoint definitions](rba/bench/traj/spec.json) · [Trajectory report](rba/runs/final/traj_report.json)
- **Checkpoint validation.** A separate run trained for one epoch on 24 held-out utterances, saved and reloaded the checkpoint, and generated 59,520 finite samples at 24 kHz. [Training log](rba/runs/real-path/train.log) · [Reload and generation log](rba/runs/real-path/load_infer.log)

### Gradient accumulation precision

With `QWEN_TTS_ACCUMULATE_IN_GRAPHS=1` and `QWEN_TTS_DIRECT_LINEAR_GRADIENTS=1`, eligible linear layers [accumulate weight gradients inside cuBLAS GEMM](qwen_tts/core/models/graph_linear.py#L43-L65). GEMM uses FP32 computation and writes the result to a BF16 gradient buffer. When adding a micro-batch to an existing gradient, this skips one intermediate BF16 rounding of the micro-batch gradient. The fused path can retain more precision, so results can differ bitwise even with the same tensor dtypes.

The frozen evaluator reported N1 based on the recorded run. The final pass reflects statistical agreement over the tested trajectory.

## Where the training time went

The largest observed change came from capturing the **talker decoder** in a CUDA graph. With predictor graph replay already enabled, adding talker graph replay reduced iteration time from **826.4 to 470.0 ms**. The graph reuses a captured sequence of GPU launches for the decoder forward and backward passes. Later rounds reduced padding and wrote gradients directly into accumulation buffers. [Training graph implementation](qwen_tts/core/models/training_graph.py) · [Decoder integration](qwen_tts/core/models/modeling_qwen3_tts.py)

These are cumulative development measurements against a frozen **1,125.0 ms** reference. Each row starts with the earlier optimizations enabled. The differences depend on that order and can include interactions. The headline above comes from the separate paired final measurement.

| Round | Changes enabled by this point | ms/iteration |
| --- | --- | ---: |
| Baseline | Reference SFT training loop | 1,125.0 |
| 5 | Fused AdamW, Triton RMSNorm, dense causal FlashAttention for right-padded batches, fused rotary embeddings | 844.1 |
| 6 | Capture predictor forward and backward | 826.4 |
| 7 | Capture talker decoder forward and backward | 470.0 |
| 11 | Refine graph sizes, prepare masks earlier, use nonblocking transfers and replay the speaker encoder | 338.6 |
| 18 | Accumulate gradients in graph storage, pack valid talker tokens and Q/K/V projections, write linear weight gradients directly to their destinations | 271.9 |
| 29 | Prepare indices on the host, fuse Q/K normalization with rotary embeddings, update touched text rows, defer loss logging, batch predictor heads, reuse codec embeddings and refine graph capacities | 223.6 |
| 30 | Reduce normalization weight gradients directly into the accumulation buffer | 212.6 |

The final change saved 11.0 ms on top of round 29. It removes an intermediate write and accumulation during backward. The selected switches and their implementation are available for inspection. [Round 30 configuration](rba/switches/round30-direct-norm-gradients.json) · [Normalization weight gradient kernel](qwen_tts/core/models/norm_weight_gradient.py) · [Linear gradient accumulation](qwen_tts/core/models/graph_linear.py)

## Configuration and limits

### CUDA graph capacities

The **5.1683×** result applies to the measured batch-size-2 workload with the [round 30 settings](rba/switches/round30-direct-norm-gradients.json). The three capacity lists in that file set the following limits.

| Input dimension | Maximum | Environment variable |
| --- | ---: | --- |
| Valid talker tokens packed across one micro-batch | 448 | `QWEN_TTS_PACKED_TALKER_TOKENS` |
| Talker tokens per sequence, including padding | 256 | `QWEN_TTS_TALKER_GRAPH_TOKENS` |
| Predictor frames per micro-batch | 336 | `QWEN_TTS_PREDICTOR_GRAPH_FRAMES` |

When an input exceeds a limit, the affected [talker decoder](qwen_tts/core/models/modeling_qwen3_tts.py#L1853-L1862) or [predictor](qwen_tts/core/models/modeling_qwen3_tts.py#L1211-L1226) falls back to eager execution. For example, two sequences with 230 valid tokens each fit the per-sequence limit but exceed the packed limit (460 > 448). Larger batches such as the [batch-size-32 example](finetuning/README.md#L53) can trigger this fallback and lose much of the speedup.

### Environment switches

[The reproduction script](rba/reproduce.sh#L17-L21) loads all 23 settings for the optimized run. To use the same optimizations with `finetuning/sft_12hz.py`, load the settings before Python imports the model. In addition to the three capacity lists above, the configuration sets the following switches to `1` and sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

<details>
<summary>Training switches by function (each name has the QWEN_TTS_ prefix)</summary>

| Function | Switches |
| --- | --- |
| Optimizer and fused kernels | `FUSED_ADAMW`, `FUSED_RMS_NORM`, `FUSED_ROTARY`, `FUSED_QK_NORM_ROTARY` |
| Attention and projections | `DENSE_TRAIN_ATTENTION`, `PACK_QKV`, `BATCH_PREDICTOR_HEADS` |
| Input preparation and transfers | `PREPARE_SFT_MASKS`, `HOST_SFT_MASKS`, `NONBLOCKING_BATCHES` |
| Speaker encoder and activations | `SPEAKER_GRAPH`, `LAST_HIDDEN_STATE`, `REUSE_CODEC_EMBEDDINGS` |
| Gradient storage and accumulation | `ACCUMULATE_IN_GRAPHS`, `PACKED_GRAPH_GRADIENTS`, `DIRECT_LINEAR_GRADIENTS`, `DIRECT_NORM_GRADIENTS`, `ROW_TEXT_GRADIENTS` |
| Loss logging | `ASYNC_LOSS_LOG` |

</details>

<details>
<summary>Run one training epoch with the same settings outside the judge</summary>

Use the [prepared container](rba/REPRODUCE.md) with `ASSETS` set and run this from the repository root. The example loads the same settings into the training process and saves the checkpoint under a new directory in `/results`.

```bash
source rba/sandbox.env
"$ASSETS/env/bin/python" - <<'PY'
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

assets = Path(os.environ["ASSETS"])
config = Path("rba/switches/round30-direct-norm-gradients.json")
settings = json.loads(config.read_text())["environment"]
output = tempfile.mkdtemp(prefix="sft-", dir="/results")
print("Output directory", output, flush=True)
subprocess.run([
    sys.executable, "finetuning/sft_12hz.py",
    "--init_model_path", assets / "models/Qwen3-TTS-12Hz-1.7B-Base",
    "--train_jsonl", assets / "data/train_fixture.jsonl",
    "--output_model_path", output,
    "--batch_size", "2", "--lr", "2e-5", "--num_epochs", "1",
], env={**os.environ, **settings, "PYTHONPATH": str(Path.cwd())}, check=True)
PY
```

</details>

## Reproduce

The guide mounts a host directory of your choice into a GPU container, prepares the pinned assets, and runs the paired judge and checkpoint reload. Once the assets are ready, run the following inside that container. [Environment setup and reproduction commands](rba/REPRODUCE.md)

```bash
bash rba/reproduce.sh
```

## Upstream

The training code is based on QwenLM's Qwen3-TTS at `022e286`, with the baseline Accelerator project-directory fix at `ca60c1b`. The upstream project provides model downloads, inference examples and usage documentation. [Upstream README](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/README.md) · [License](LICENSE) · [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)
