# Faster-Qwen3-TTS

**5.1683× faster steady-state supervised fine-tuning of Qwen3-TTS-12Hz-1.7B-Base on one NVIDIA A100-SXM4-40GB.** The frozen ResearchBoost-Agent judge returned **PASS at Tier N1** on the optimized training code. This measurement covers training iterations. Speech generation speed and perceptual quality were outside the benchmark.

| Paired final measurement | Seconds per iteration | Speedup |
| --- | ---: | ---: |
| Reference | 1.0993 | 1.0000× |
| Optimized | 0.2127 | **5.1683×** |

The judge timed reference → candidate → reference with BF16, batch size 2, gradient accumulation 4 and learning rate 2e-5. Codex optimized the training entry point against reference commit `ca60c1b`. The judged candidate is `0aac983e682cdf2dc654a0b1f79b772ff7edd753`. The submitter reports that the API platform listed `gpt-6.2-astra` for the run. The local Codex session recorded the model label `gpt-6.2-sol`. [Final measurement and configuration](rba/runs/final/check.json)

## Statistical validation

- **Two-step numerical check.** Of 4,200 comparisons, 1,118 were bitwise identical and 119 exceeded their diagnostic thresholds. The report records zero exact-check failures and zero dtype or precision-mode changes. [Numerical comparison](rba/runs/final/compare.json) · [Final verdict](rba/runs/final/check.json)
- **Training trajectory.** All recorded losses stayed finite over 32 optimizer steps on 256 fixture utterances. The judge compared seven early-step statistics for candidate seed 10 against variability measured on six reference seeds. The statistics cover losses, gradient norm and parameter updates in the first one to four steps. All seven fell within the frozen 3σ bounds. The largest absolute deviation was 2.29σ for the first update to small talker weights. [Endpoint definitions](rba/bench/traj/spec.json) · [Trajectory report](rba/runs/final/traj_report.json)
- **Checkpoint validation.** A separate run trained for one epoch on 24 held-out utterances, saved and reloaded the checkpoint, and generated 59,520 finite samples at 24 kHz. [Training log](rba/runs/real-path/train.log) · [Reload and generation log](rba/runs/real-path/load_infer.log)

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

## Reproduce

The guide mounts a host directory of your choice into a GPU container, prepares the pinned assets, and runs the paired judge and checkpoint reload. Once the assets are ready, run the following inside that container. [Environment setup and reproduction commands](rba/REPRODUCE.md)

```bash
bash rba/reproduce.sh
```

## Upstream

The training code is based on QwenLM's Qwen3-TTS at `022e286`, with the baseline Accelerator project-directory fix at `ca60c1b`. The upstream project provides model downloads, inference examples and usage documentation. [Upstream README](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/README.md) · [License](LICENSE) · [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)
