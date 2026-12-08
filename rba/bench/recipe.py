"""Frozen workload recipe for Qwen3-TTS-12Hz-1.7B-Base single-speaker SFT (finetuning/sft_12hz.py).

Workload confirmed by the repository owner:
  - Entry point: finetuning/sft_12hz.py
  - Base model: Qwen/Qwen3-TTS-12Hz-1.7B-Base (materialized offline at $ASSETS/models/Qwen3-TTS-12Hz-1.7B-Base)
  - Hardware: 1x NVIDIA A100-SXM4-40GB
  - Per-GPU batch size: 2, gradient accumulation steps: 4 (global batch: 8)
  - Optimizer: AdamW(lr=2e-5, weight_decay=0.01), max_grad_norm=1.0
  - Precision: bf16 weights & optimizer state, Accelerator(mixed_precision="bf16"), flash_attention_2
  - Fixture: 256 public 24 kHz LibriTTS-R utterances (5-15 s) with pre-extracted 12 Hz audio_codes
"""
from pathlib import Path

ENTRY = 'finetuning/sft_12hz.py'
WORLD_SIZE = 1
BATCH_SIZE = 2
GRAD_ACCUM = 4
LR = 2e-5
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 10
SPEAKER_NAME = 'speaker_test'
SEED = 10


def argv(scratch, model_path, train_jsonl, num_epochs=NUM_EPOCHS, lr=LR, batch_size=BATCH_SIZE):
    scratch = Path(scratch)
    return [
        '--init_model_path', str(model_path),
        '--output_model_path', str(scratch / 'output'),
        '--train_jsonl', str(train_jsonl),
        '--batch_size', str(batch_size),
        '--lr', str(lr),
        '--num_epochs', str(num_epochs),
        '--speaker_name', SPEAKER_NAME,
    ]
