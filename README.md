# Faster-Qwen3-TTS

**5.1683× faster steady-state supervised fine-tuning of Qwen3-TTS-12Hz-1.7B-Base on one NVIDIA A100-SXM4-40GB.** The frozen ResearchBoost-Agent judge returned **PASS at Tier N1** on the optimized training code. This measurement covers training iterations. Speech generation speed and perceptual quality were outside the benchmark.

| Paired final measurement | Seconds per iteration | Speedup |
| --- | ---: | ---: |
| Reference | 1.0993 | 1.0000× |
| Optimized | 0.2127 | **5.1683×** |

The judge timed reference → candidate → reference with BF16, batch size 2, gradient accumulation 4 and learning rate 2e-5. Codex (gpt-6.2-sol) optimized the training entry point against reference commit `ca60c1b`. The judged candidate is `0aac983e682cdf2dc654a0b1f79b772ff7edd753`. [Final measurement and configuration](rba/runs/final/check.json)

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

## Comparison with SGLang-Omni

We found **four concrete implementation parallels** in SGLang-Omni's Qwen3-TTS inference code at commit `4aa4086`. Two apply CUDA graph replay to different model components. The comparison below identifies shared techniques. It does not estimate a fraction of our speedup or compare runtime between training and serving.

| Technique | This training implementation | SGLang-Omni source at the inspected revision |
| --- | --- | --- |
| Predictor graph replay | Captures the predictor backbone's forward and backward passes for selected frame capacities. [Training predictor](qwen_tts/core/models/modeling_qwen3_tts.py#L1158) | Captures the per-token decode chain by batch bucket and sampling signature, then copies inputs into persistent buffers for replay. [PredictorDecodeGraph](https://github.com/sgl-project/sglang-omni/blob/4aa4086b8c5a5a0fea864caeccc0a6a89ac16860/sglang_omni/models/qwen3_tts/sglang_model.py#L246-L315) |
| Speaker encoder graph replay | Recomputes the detached speaker embedding using a captured graph for a matching input shape. [Training speaker encoder](qwen_tts/core/models/modeling_qwen3_tts.py#L385) | Copies mel frames into a bucket's static input, replays the graph and clones the embedding. [Speaker encoder runner](https://github.com/sgl-project/sglang-omni/blob/4aa4086b8c5a5a0fea864caeccc0a6a89ac16860/sglang_omni/models/qwen3_tts/speaker_encoder_cuda_graph.py#L325-L333) |
| Combined Q/K/V projection | Packs three weights for one linear projection and routes gradients back to the original parameters. [Packed projection](qwen_tts/core/models/packed_qkv.py) | Calls one QKV projection on predictor hidden states and splits the output into query, key and value. [Predictor attention](https://github.com/sgl-project/sglang-omni/blob/4aa4086b8c5a5a0fea864caeccc0a6a89ac16860/sglang_omni/models/qwen3_tts/sglang_model.py#L2435-L2441) |
| Fused Q/K normalization and rotary embeddings | A Triton training operation combines the transforms and supports backward on the A100. [Training operation](qwen_tts/core/models/fused_qk_norm_rotary.py) | The SM90 CuTeDSL pre-attention kernel normalizes Q/K channels, applies the learned scales and rotates the result in the same kernel. This source is specific to that backend. [SM90 pre-attention kernel](https://github.com/sgl-project/sglang-omni/blob/4aa4086b8c5a5a0fea864caeccc0a6a89ac16860/sglang_omni/models/qwen3_tts/cutedsl/sm90/pre_attention.py#L390-L442) |

Our optimizer update, backward graph capture and direct accumulation of parameter gradients address work specific to training. The large round 7 timing change measures the talker training graph on top of the round 6 stack. Measuring how much of the final speedup comes from any chosen subset would require rerunning that subset with controlled switches.

## Reproduce

Follow the asset and environment setup in the reproduction guide. With the original assets prepared, run the following from this checkout. The runner verifies the judge manifest, checks out the measured reference and candidate, runs the paired judge and checks checkpoint reload. [Reproduction guide](rba/REPRODUCE.md)

```bash
export ASSETS=/home/minic/rba/work/rba_runs/qwen3-tts/assets
bash rba/reproduce.sh
```

## Upstream

The training code is based on QwenLM's Qwen3-TTS at `022e286`, with the baseline Accelerator project-directory fix at `ca60c1b`. The upstream project provides model downloads, inference examples and usage documentation. [Upstream README](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/README.md) · [License](LICENSE) · [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)
