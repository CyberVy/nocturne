# Phase 1 Baseline Pretraining Experiment

## Overview

End-to-end Phase 1 baseline pretraining of a transparent, from-scratch PyTorch Decoder-only `PianoTransformer` on the full MAESTRO v3.0.0 solo-piano MIDI corpus.

- **Run Date**: 2026-12-18
- **Remote Checkpoint Directory** (Colab, not committed to git):
  - Best checkpoint: `/content/nocturne/checkpoints/phase1_baseline/best.pt` (224 MB, step 1200)
  - Latest checkpoint: `/content/nocturne/checkpoints/phase1_baseline/latest.pt` (224 MB, step 1200)
  - Raw JSONL log: `/content/nocturne/checkpoints/phase1_baseline/metrics.jsonl`

## Hardware & Runtime Environment

| Component | Details |
| --- | --- |
| Remote Host | Colab (`rexec` node `colab`, Linux `6.6.159+`, x86_64) |
| GPU | NVIDIA Tesla T4 (15,360 MiB VRAM, driver `580.82.07`) |
| Python / PyTorch | Python `3.13.18`, PyTorch `2.14.1+cu130` (CUDA enabled) |
| Precision | Mixed precision `float16` with `GradScaler` (`--precision fp16`) |
| Attention | PyTorch `F.scaled_dot_product_attention(..., is_causal=True)` |

## Dataset & Tokenizer

- **Dataset**: MAESTRO v3.0.0 (MIDI-only archive, official train/validation/test splits)
- **Tokenizer**: `PianoTokenizer` (`version=v1`, `vocab_size=313`)
  - Special tokens: `PAD=0`, `BOS=1`, `EOS=2`
  - 88 piano keys (`NOTE_ON` / `NOTE_OFF`, MIDI 21–108)
  - 32 quantized velocity bins
  - 100 time-shift bins (`10ms`–`1000ms` at `10ms` resolution)
  - 2 sustain pedal events (`PEDAL_OFF`, `PEDAL_ON` from CC64 >= 64)
- **Tokenized Shard Location**: `/content/nocturne/data/tokens` (`uint16` memmap, 65 MB total)

| Split | Tracks | Total Tokens | Avg Tokens / Track | Chunks (`ctx=1024`) |
| --- | ---: | ---: | ---: | ---: |
| `train` | 962 | 27,023,935 | 28,091.41 | 26,871 |
| `validation` | 137 | 3,069,974 | 22,408.57 | 3,069 |
| `test` | 177 | 3,523,647 | 19,907.61 | 3,526 |
| **Total** | **1,276** | **33,617,556** | **26,346.05** | **33,466** |

## Model & Training Configuration

- **Model Preset**: `base` (`19,565,568` trainable parameters; `19,041,280` excluding positional embeddings; tied token embedding & LM head)
  - `n_layers = 6`, `n_heads = 8`, `d_model = 512`, `d_ff = 2048`, `max_seq_len = 1024`, `dropout = 0.1`, `bias = False`
- **Optimization & Schedule**:
  - Optimizer: Fused `AdamW` (`lr = 6e-4`, `min_lr = 6e-5`, `betas = (0.9, 0.95)`, `weight_decay = 0.1` on 2D+ params only)
  - Schedule: 100-step linear warmup + cosine decay across `1,200` total optimizer steps
  - Batching: `batch_size = 16`, `grad_accum_steps = 4` -> effective batch = `64` sequences (`65,536` tokens/step)
  - Total tokens seen: `78.64M` tokens (~`2.86` epochs over `train`)
  - Gradient clipping: `1.0`
  - Augmentation: Train-only range-safe pitch transposition `±6` semitones (`pitch_shift_range = 6`; disabled on `validation` and `test`)
  - Seed: `42`

### Reproducible Command

```bash
PYTHONPATH=. python3 scripts/train.py \
  --token-dir data/tokens \
  --output-dir checkpoints/phase1_baseline \
  --preset base \
  --context-length 1024 \
  --pitch-shift-range 6 \
  --batch-size 16 \
  --grad-accum-steps 4 \
  --max-steps 1200 \
  --lr 6e-4 \
  --min-lr 6e-5 \
  --warmup-steps 100 \
  --weight-decay 0.1 \
  --grad-clip 1.0 \
  --precision fp16 \
  --eval-interval 150 \
  --eval-max-batches 50 \
  --log-interval 50 \
  --save-interval 150 \
  --num-workers 2 \
  --seed 42
```

## Throughput & Loss Progression

- **Wall-Clock Duration**: `~19m 55s` for `1,200` steps + `8` periodic validation evaluations
- **Sustained Throughput**: `~66,000–88,000 tokens/s` (peaked at `88,287 tok/s` during early steps, settled around `~66,300 tok/s` steady state under Colab T4 thermal pacing; ~`0.97s/step` effective including gradient accumulation)
- **Eval Peak VRAM**: `355.4 MiB` (inference/eval pass; training fits comfortably within 15 GiB T4 VRAM)

| Step | LR | Train Loss | Grad Norm | Periodic Val Loss (50 batches) | Periodic Val PPL | Throughput (`tok/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `6.00e-06` | `5.9190` | `10.80` | — | — | 52,113 |
| 50 | `3.00e-04` | `3.8914` | `0.52` | — | — | 88,287 |
| 100 | `6.00e-04` | `3.6242` | `0.39` | — | — | 81,259 |
| 150 | `5.97e-04` | `3.4772` | `0.58` | `3.4809` | `32.49` | 79,574 |
| 300 | `5.58e-04` | `3.1484` | `0.55` | `3.0861` | `21.89` | 65,525 |
| 450 | `4.77e-04` | `3.0129` | `0.68` | `2.9010` | `18.19` | 66,280 |
| 600 | `3.69e-04` | `2.8437` | `0.68` | `2.7497` | `15.64` | 66,336 |
| 750 | `2.55e-04` | `2.7406` | `0.73` | `2.6423` | `14.05` | 66,203 |
| 900 | `1.54e-04` | `2.6527` | `0.60` | `2.5647` | `13.00` | 66,193 |
| 1050 | `8.47e-05` | `2.5391` | `0.63` | `2.5149` | `12.37` | 66,529 |
| 1200 | `6.00e-05` | `2.5289` | `0.68` | `2.4853` | `12.00` | 66,189 |

### Full-Split Evaluation (`best.pt`, Step 1200)

Evaluated over every non-pad token in the official MAESTRO v3.0.0 validation and test splits (`eval_max_batches=None`, no augmentation):

| Split | Non-Pad Tokens | Cross-Entropy Loss | Perplexity |
| --- | ---: | ---: | ---: |
| `validation` | 3,069,837 | **2.5026** | **12.21** |
| `test` | 3,523,470 | **2.4417** | **11.49** |

## Observations & Next Steps

1. **Healthy Convergence & Generalization**: Loss dropped monotonically from random initialization (`5.9190` ≈ `ln(313) = 5.75`) to `2.5289` train / `2.5026` full validation / `2.4417` full test with stable gradient norms (`0.39–0.81`) and zero NaN/GradScaler instabilities.
2. **Undertrained Regime — Clear Room to Scale**: Validation loss improved at every single checkpoint through step `1,200` (`2.5647 -> 2.5149 -> 2.4853`) with virtually zero train/val gap. Extending pretraining to `4,000–8,000` steps (or using `medium` ~29M params with `stride=512` overlapping train chunks) should push perplexity substantially lower.
3. **Long-Range Phrasing**: At `~30–50 tokens/s`, `context_length = 1024` covers roughly `20–35` seconds of solo piano performance. Moving to `context_length = 2048` (or relative/RoPE positional encoding in Phase 2) will improve longer phrase and thematic recall.
4. **Immediate Next Step (T4.2)**: Generate unconditional and MAESTRO motif-conditioned MIDI previews from `best.pt`, render them to WAV via FluidSynth (`FluidR3_GM.sf2`), and pull the first listening batch locally for musical evaluation.
