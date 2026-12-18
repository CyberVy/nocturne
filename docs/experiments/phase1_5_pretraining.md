# Phase 1.5 Pretraining Experiment (`modern_base`, ctx=2048)

## Overview

Phase 1.5 upgrades Nocturne's from-scratch solo-piano Transformer from the Phase 1 baseline (`base`, learned absolute positional embeddings + LayerNorm + GELU, `ctx=1024`, 1,200 steps, full `val_loss=2.5026`) to the modern `modern_base` architecture (**RoPE + RMSNorm + SwiGLU**, `ctx=2048`, train-time random-offset window cropping with BOS anchoring) trained across **4,500 cumulative optimizer steps (~294.9M tokens)** on the full MAESTRO v3.0.0 corpus.

- **Run Date**: 2026-12-18 / 2026-12-19
- **Target Goal**: Push full-split validation loss cleanly below `2.0` (`2.5026 -> < 2.0`).
- **Achieved Result**: Full validation loss **`1.9801`** (`ppl = 7.24`, **-0.5225 nats / -40.7% perplexity**), full test loss **`1.9048`** (`ppl = 6.72`, **-0.5369 nats / -41.5% perplexity**).
- **Local Compact Backup (git-ignored)**:
  - `checkpoints/phase1_5_modern_base/best_inference.pt` (`37.4 MB`, FP16 weights, verified identical full-split val/test metrics to FP32 `best.pt`)
  - `checkpoints/phase1_5_modern_base/metrics.jsonl` (Stage 1: steps 1–3,600)
  - `checkpoints/phase1_5_modern_base/stage2_metrics.jsonl` (Stage 2: steps 1–1,000, cumulative 3,501–4,500)

## Architecture & Data Pipeline Diff vs Phase 1

| Component | Phase 1 (`base`) | Phase 1.5 (`modern_base`) |
| --- | --- | --- |
| Parameters | `19,565,568` (`19,041,280` excl. pos emb) | **`19,434,496`** (no learned pos table) |
| Depth / Width / Heads | `6L / 512D / 8H` | `6L / 512D / 8H` |
| Feed-Forward | GELU (`d_ff = 2048`, 2 projections) | **SwiGLU** (`d_ff = 1408`, 3 projections, Tensor-Core aligned) |
| Positional Encoding | Learned absolute (`max_seq_len = 1024`) | **RoPE** (`rope_theta = 10000.0`, `max_seq_len = 2048`) |
| Normalization | `LayerNorm` (`bias = False`) | **RMSNorm** (fp32 variance/rsqrt) |
| Context Window | `1,024` tokens (~20–35s) | **`2,048` tokens (~40–70s)** |
| Train Sampling | Fixed stride-1024 chunks (`26,871` chunks) | **Random-offset cropping** (`random_crop=True`, `bos_sample_prob=0.10`, `13,676` chunk slots) |
| Pitch Augmentation | Train-only `±6` semitones | Train-only `±6` semitones |
| Inference Export | Full `224 MB` training checkpoint | Atomic FP16 **`37.4 MB`** `best_inference.pt` (**5.96x smaller**) |

## Hardware & Runtime Environment

| Component | Details |
| --- | --- |
| Remote Host | Google Colab (`rexec` node `colab`, Linux `6.6.159+`, x86_64) |
| GPU | NVIDIA Tesla T4 (`15,360 MiB` VRAM, driver `580.82.07`) |
| Python / PyTorch | Python `3.13.18`, PyTorch `2.14.1+cu130` (CUDA enabled) |
| Precision | Mixed precision `float16` with `GradScaler` (`--precision fp16`) |
| Training Peak VRAM | `3,358.8 MiB` (PyTorch allocated) / `3,571 MiB` (`nvidia-smi` total, `batch_size=8, ctx=2048`) |
| Eval Peak VRAM | `374.1 MiB` (`best.pt`) / `374.4 MiB` (`best_inference.pt`) |

## Two-Stage Pretraining Schedule (Resilient Across Ephemeral Colab Sessions)

Because ephemeral Colab GPU sessions have ~2-hour runtime quotas, training was executed cleanly in two stages using the compact FP16 `best_inference.pt` backup:

1. **Stage 1 (Steps 1–3,500, `229.4M` tokens)**:
   - From scratch (`seed=42`), `batch_size=8 x grad_accum_steps=4` (`65,536` tokens/step), `lr=6e-4 -> 6e-5` (200-step linear warmup + cosine decay over 4,500-step schedule), `weight_decay=0.1`, `grad_clip=1.0`.
   - Reached `val_loss=1.9846` (`val_ppl=7.28`) at Step 3,500 (`~1h 39m` wall-clock, steady `~40.4k tok/s` at `77°C`), backed up locally to `checkpoints/phase1_5_modern_base/best_inference.pt` before session quota expired.
2. **Stage 2 Cosine Polish (1,000 steps, Cumulative 3,501–4,500, `+65.5M` -> `294.9M` total tokens)**:
   - Warm-started on a fresh Colab T4 from the local Step 3,500 `best_inference.pt` weights (upcast to FP32 with fresh AdamW state), `seed=1042`, `lr=1.5e-4 -> 3e-5` (50-step linear warmup to stabilize AdamW second moments without weight perturbation, followed by 950-step cosine decay).
   - Zero loss or gradient-norm spike on warm-start (`step=1 | loss=1.9512 | grad_norm=0.28`), steady `~42.6k tok/s` (`~26m` wall-clock), reaching periodic `val_loss=1.9621` (`val_ppl=7.11`) at cumulative Step 4,500.

### Reproducible Commands

```bash
# Stage 1 (from scratch)
PYTHONPATH=. python3 scripts/train.py \
  --token-dir data/tokens \
  --output-dir checkpoints/phase1_5_modern_base \
  --preset modern_base \
  --context-length 2048 \
  --random-crop \
  --bos-sample-prob 0.10 \
  --pitch-shift-range 6 \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --max-steps 4500 \
  --lr 6e-4 \
  --min-lr 6e-5 \
  --warmup-steps 200 \
  --weight-decay 0.1 \
  --grad-clip 1.0 \
  --precision fp16 \
  --eval-interval 250 \
  --eval-max-batches 50 \
  --log-interval 50 \
  --save-interval 250 \
  --num-workers 2 \
  --seed 42 \
  --auto-resume

# Stage 2 (1,000-step cosine polish warm-started from Step 3,500 weights)
PYTHONPATH=. python3 scripts/train.py \
  --token-dir data/tokens \
  --output-dir checkpoints/phase1_5_modern_base_stage2 \
  --preset modern_base \
  --context-length 2048 \
  --random-crop \
  --bos-sample-prob 0.10 \
  --pitch-shift-range 6 \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --max-steps 1000 \
  --lr 1.5e-4 \
  --min-lr 3e-5 \
  --warmup-steps 50 \
  --weight-decay 0.1 \
  --grad-clip 1.0 \
  --precision fp16 \
  --eval-interval 200 \
  --eval-max-batches 50 \
  --log-interval 50 \
  --save-interval 200 \
  --num-workers 2 \
  --seed 1042 \
  --resume checkpoints/phase1_5_modern_base_stage2/warmstart_init.pt
```

## Loss Progression (Verified from Raw `metrics.jsonl` Logs)

Periodic validation uses `50` batches (`783,275` non-pad validation tokens at `ctx=2048`, zero augmentation).

| Stage | Cumul. Step | Tokens Seen | LR | Train Loss | Grad Norm | Periodic Val Loss | Periodic Val PPL | Throughput (`tok/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | 1 | `0.07M` | `3.00e-06` | `5.9336` | `15.08` | — | — | `32,480` |
| Stage 1 | 250 | `16.38M` | `6.00e-04` | `2.7843` | `0.57` | `2.7488` | `15.62` | `40,394` |
| Stage 1 | 500 | `32.77M` | `5.94e-04` | `2.4970` | `0.50` | `2.4472` | `11.56` | `40,402` |
| Stage 1 | 750 | `49.15M` | `5.79e-04` | `2.3067` | `0.53` | `2.2974` | `9.95` | `40,519` |
| Stage 1 | 1,000 | `65.54M` | `5.55e-04` | `2.2507` | `0.43` | `2.2214` | `9.22` | `40,415` |
| Stage 1 | 1,250 | `81.92M` | `5.25e-04` | `2.1784` | `0.35` | `2.1648` | `8.71` | `40,489` |
| Stage 1 | 1,500 | `98.30M` | `4.87e-04` | `2.0987` | `0.31` | `2.1256` | `8.38` | `40,410` |
| Stage 1 | 1,750 | `114.69M` | `4.45e-04` | `2.0470` | `0.35` | `2.0944` | `8.12` | `40,462` |
| Stage 1 | 2,000 | `131.07M` | `3.98e-04` | `2.0132` | `0.32` | `2.0720` | `7.94` | `40,391` |
| Stage 1 | 2,250 | `147.46M` | `3.50e-04` | `1.9979` | `0.30` | `2.0490` | `7.76` | `40,402` |
| Stage 1 | 2,500 | `163.84M` | `3.01e-04` | `1.9375` | `0.30` | `2.0304` | `7.62` | `40,380` |
| Stage 1 | 2,750 | `180.22M` | `2.52e-04` | `1.9764` | `0.27` | `2.0171` | `7.52` | `40,404` |
| Stage 1 | 3,000 | `196.61M` | `2.07e-04` | `1.9829` | `0.28` | `2.0034` | `7.41` | `40,622` |
| Stage 1 | 3,250 | `212.99M` | `1.65e-04` | `1.9500` | `0.29` | `1.9942` | `7.35` | `40,390` |
| Stage 1 | 3,500 | `229.38M` | `1.29e-04` | `1.9793` | `0.31` | `1.9846` | `7.28` | `40,414` |
| Stage 2 | 3,700 (+200) | `242.48M` | `1.43e-04` | `1.9391` | `0.29` | `1.9810` | `7.25` | `42,557` |
| Stage 2 | 3,900 (+400) | `255.59M` | `1.14e-04` | `1.9780` | `0.29` | `1.9766` | `7.22` | `42,565` |
| Stage 2 | 4,100 (+600) | `268.70M` | `7.55e-05` | `1.9839` | `0.28` | `1.9698` | `7.17` | `42,553` |
| Stage 2 | 4,300 (+800) | `281.80M` | `4.28e-05` | `1.8815` | `0.28` | `1.9642` | `7.13` | `42,572` |
| Stage 2 | **4,500 (+1000)** | **`294.91M`** | `3.00e-05` | `1.9245` | `0.28` | **`1.9621`** | **`7.11`** | `42,534` |

## Full-Split Evaluation & Phase 1 Comparison

Evaluated over every non-pad token in the official MAESTRO v3.0.0 validation (`3,069,837` tokens) and test (`3,523,470` tokens) splits (`eval_max_batches=None`, zero augmentation):

| Model / Checkpoint | Context | Steps / Tokens | Full Val Loss | Full Val PPL | Full Test Loss | Full Test PPL | Artifact Size |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Phase 1 `base` (`best.pt`) | `1024` | `1,200` / `78.6M` | `2.5026` | `12.21` | `2.4417` | `11.49` | `224 MB` |
| Phase 1.5 `modern_base` (`best.pt`, FP32) | `2048` | `4,500` / `294.9M` | **`1.9801`** | **`7.24`** | **`1.9048`** | **`6.72`** | `223 MB` |
| Phase 1.5 `modern_base` (`best_inference.pt`, FP16) | `2048` | `4,500` / `294.9M` | **`1.9801`** | **`7.24`** | **`1.9048`** | **`6.72`** | **`37.4 MB`** |
| **Delta (Phase 1.5 vs Phase 1)** | **2x** | **3.75x tokens** | **`-0.5225`** | **`-40.7%`** | **`-0.5369`** | **`-41.5%`** | **`-83.3%`** |

## Key Takeaways

1. **Architecture + Random-Crop Efficiency**: Even at identical token budget (`~65–79M` tokens, Step 1,000–1,250), `modern_base` (`val_loss=2.1648–2.2214`) outperformed Phase 1 `base` (`val_loss=2.5026`) by **`~0.30` nats** — confirming strong gains from RoPE, RMSNorm, SwiGLU, `ctx=2048`, and train-time random-offset cropping.
2. **Zero Overfitting Across ~10.9 Epochs**: With random-offset cropping and `±6` semitone pitch transposition, validation loss decreased monotonically at every single evaluation checkpoint through Step 4,500 (`294.9M` tokens), with test loss (`1.9048`) even lower than validation (`1.9801`).
3. **Lossless Compact FP16 Export**: `best_inference.pt` (`37.4 MB`, 5.96x smaller than `best.pt`) reproduced the exact full-split validation (`1.9801`) and test (`1.9048`) losses to 4 decimal places and enabled seamless cross-session recovery when Colab's first 2-hour quota expired.
