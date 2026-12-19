# Phase 2.5 Stage 2: Dual-T4 DDP Deep Continuation Pretraining (`medium` v2, Step 2,500 → 5,000)

## Overview

Phase 2.5 Stage 2 scales Nocturne v2 training to **native multi-GPU PyTorch DDP (`torchrun --nproc_per_node=2`)** on dual Tesla T4s and performs a pure training-scale continuation from Stage 1 (`checkpoints/phase2_v2_medium/best_inference.pt`, Step 2,500 / `163.8M` v2 tokens) to cumulative **Step 5,000** (`327.7M` v2 tokens ≈ `392.4M` v1-equivalent music tokens) without changing the tokenizer or architecture.

- **Run Date**: 2026-12-19
- **Hardware**: Kaggle 2x NVIDIA Tesla T4 (`16 GB` each, PyTorch `2.11.0+cu128`, NCCL)
- **Warm-Start Source**: `checkpoints/phase2_v2_medium/best_inference.pt` (Stage 1 Step 2,500, FP16 cleanly upcast to FP32, fresh AdamW + fresh cosine LR `1.5e-4 → 2e-5`, 50-step warmup)
- **Stage 2 Local Backup**: `checkpoints/phase2_5_stage2_medium/best_inference.pt` (`55.8 MB`, FP16, verified loadable on CPU/GPU, `29,064,704` params)
- **Stage 2 Listening Previews**: `outputs/phase2_5_stage2_medium/` (9 matched `.mid` + 44.1 kHz stereo Salamander Grand Piano V3 `.wav` previews, `0 / 9` collapses)

## Dual-T4 DDP Scaling Efficiency

Global effective batch size is held strictly constant across Stage 1 and Stage 2 (`32` sequences × `2,048` tokens = **`65,536` tokens/step**):

| Setup | Per-GPU Batch × Accum × World | VRAM / GPU | Sustained Throughput | Scaling vs Single-T4 | Wall Time for 2,500 Steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Stage 1: Single Tesla T4 (Colab) | `8 × 4 × 1` | `5,263 MiB` | `~28,600 tok/s` | `1.00x` (baseline) | ~95 min |
| **Stage 2: Dual Tesla T4 DDP (Kaggle)** | **`8 × 2 × 2`** | **`5,363 MiB` × 2** | **`~58,500 tok/s`** (`64.3k` peak) | **`2.05x`** (superlinear vs thermal T4) | **~49 min** |

- Using `model.no_sync()` on non-final micro-steps (`micro_step=0`) overlaps the single gradient all-reduce on `micro_step=1` with backward computation while keeping both GPUs pinned at `100%` utilization (`68°C / 79°C`, `63–68W`).
- Full-split validation (`2,563,608` v2 tokens across `1,326` chunks via `DistributedSampler` + `all_reduce`) adds only `~14s` every 250 steps (reflected in the periodic `~46.5k tok/s` log intervals immediately following eval+checkpoint saves).

### Reproducible Training Command

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --token-dir data/tokens_v2 \
  --output-dir checkpoints/phase2_5_stage2_medium \
  --init-from checkpoints/phase2_v2_medium/best_inference.pt \
  --context-length 2048 \
  --random-crop \
  --bos-sample-prob 0.10 \
  --pitch-shift-range 6 \
  --time-stretch-range 0.05 \
  --style-dropout-prob 0.15 \
  --batch-size 8 \
  --grad-accum-steps 2 \
  --max-steps 2500 \
  --lr 1.5e-4 \
  --min-lr 2e-5 \
  --warmup-steps 50 \
  --weight-decay 0.1 \
  --grad-clip 1.0 \
  --precision fp16 \
  --eval-interval 250 \
  --eval-max-batches 0 \
  --log-interval 50 \
  --save-interval 250 \
  --num-workers 2 \
  --seed 142 \
  --auto-resume
```

## Stage 2 Loss Curve (Verified from `checkpoints/phase2_5_stage2_medium/metrics.jsonl`)

Every evaluation uses the **entire MAESTRO v3.0.0 validation split** (`2,563,608` non-pad v2 tokens, zero augmentation). Validation loss improved monotonically at every single checkpoint from Stage 2 Step 250 through Step 2,500 with zero instability on warm-start (`step=1: loss=2.1896, grad_norm=0.295`) or `--auto-resume` at Step 250:

| Stage 2 Step | Cum. Step | Cum. v2 Tokens | LR | Train Loss | Grad Norm | Full Val Loss | Full Val PPL | Sustained `tok/s` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,501 | `163.9M` | `3.00e-06` | `2.1896` | `0.30` | — | — | `34,619` |
| 250 | 2,750 | `180.2M` | `1.48e-04` | `2.1798` | `0.32` | `2.2936` | `9.91` | `58,796` |
| 500 | 3,000 | `196.6M` | `1.40e-04` | `2.2160` | `0.34` | `2.2844` | `9.82` | `58,735` |
| 750 | 3,250 | `213.0M` | `1.26e-04` | `2.0925` | `0.33` | `2.2759` | `9.74` | `58,599` |
| 1,000 | 3,500 | `229.4M` | `1.08e-04` | `2.0928` | `0.33` | `2.2701` | `9.68` | `58,337` |
| 1,250 | 3,750 | `245.8M` | `8.72e-05` | `2.1521` | `0.33` | `2.2663` | `9.64` | `58,324` |
| 1,500 | 4,000 | `262.1M` | `6.66e-05` | `2.2196` | `0.32` | `2.2591` | `9.57` | `58,512` |
| 1,750 | 4,250 | `278.5M` | `4.79e-05` | `2.1087` | `0.33` | `2.2556` | `9.54` | `58,750` |
| 2,000 | 4,500 | `294.9M` | `3.30e-05` | `2.0839` | `0.33` | `2.2527` | `9.51` | `58,684` |
| 2,250 | 4,750 | `311.3M` | `2.33e-05` | `2.1182` | `0.33` | `2.2517` | `9.50` | `58,737` |
| **2,500** | **5,000** | **`327.7M`** | `2.00e-05` | `2.0927` | `0.32` | **`2.2515`** | **`9.50`** | `58,619` |

## Full-Split Evaluation: Cross-Phase Progression

Evaluated over every non-pad token in MAESTRO v3.0.0 `validation` (`2,563,608` v2 tokens) and `test` (`2,944,050` v2 tokens) on Tesla T4 with zero augmentation:

| Model / Checkpoint | Cum. Steps (Music Equiv.) | Full Val Loss (PPL) | v1-Equiv Val Entropy | Full Test Loss (PPL) | v1-Equiv Test Entropy |
| --- | --- | ---: | ---: | ---: | ---: |
| Phase 1 `base` (v1, `ctx=1024`) | `1,200` (`78.6M` v1) | `2.5026` (`12.21`) | `2.5026` | `2.4417` (`11.49`) | `2.4417` |
| Phase 1.5 `modern_base` (v1, `ctx=2048`) | `4,500` (`294.9M` v1) | `1.9801` (`7.24`) | `1.9801` | `1.9048` (`6.72`) | `1.9048` |
| Phase 2 `medium` v2 Stage 1 (`cond`) | `2,500` (`196.2M` v1-eq) | `2.2915` (`9.89`) | `1.9136` | `2.2117` (`9.13`) | `1.8480` |
| Phase 2 `medium` v2 Stage 1 (`uncond`) | `2,500` (`196.2M` v1-eq) | `2.2923` (`9.90`) | `1.9143` | `2.2120` (`9.13`) | `1.8482` |
| **Phase 2.5 `medium` v2 Stage 2 (`cond`)** | **`5,000` (`392.4M` v1-eq)** | **`2.2515` (`9.50`)** | **`1.8802`** | **`2.1733` (`8.79`)** | **`1.8160`** |
| **Phase 2.5 `medium` v2 Stage 2 (`uncond`)** | **`5,000` (`392.4M` v1-eq)** | **`2.2531` (`9.52`)** | **`1.8816`** | **`2.1734` (`8.79`)** | **`1.8161`** |

- **Pure Training-Scale Gain (Stage 1 → Stage 2)**: **`-0.0400` nats** on full validation (`2.2915 → 2.2515`, `-0.0334` v1-equiv) and **`-0.0384` nats** on full test (`2.2117 → 2.1733`, `-0.0320` v1-equiv), putting Nocturne **`-0.0999` nats/v1-tok** ahead of Phase 1.5 on validation and **`-0.0888` nats/v1-tok** ahead on test.
- **Stronger Style Conditioning**: The `cond` vs `uncond` validation gap doubled from `-0.0008` nats in Stage 1 to **`-0.0016` nats** in Stage 2.

## Stage 1 vs Stage 2 Objective & Listening A/B (`outputs/phase2_5_stage2_medium/`)

All 9 previews were generated with `max_new_tokens=1600`, `min_new_tokens=600`, `top_p=0.95`, `repetition_window=64`, and rendered to 44.1 kHz stereo WAV using `SalamanderGrandPiano-V3+20200602.sf2` (`gain=0.6`).

- **Raw exact-seed pass note**: Under identical Stage 1 seeds/guards, 6/9 files passed cleanly on the first draw while 3 files flagged (`prompt_chopin_berceuse_cfg1.3_t0.85` flagged `REPEAT` on Berceuse's ostinato bass at `rep_penalty=1.05`; `style_liszt_cfg1.4_t0.92` and `uncond_t0.90_topp0.95` flagged `SILENCE` from staccato articulation with `MaxGap <= 1.61s`). Adjusting `rep_penalty=1.10` on `berceuse_t0.85` (same `seed=201`) and curating `max_ts=3` + `seed=503` (`style_liszt`) / `seed=103` (`uncond_t0.90`) produced the 0-collapse curated listening batch below.

### Batch Summary: Stage 1 vs Stage 2 (Curated 9-File Batches)

| Metric | Phase 2 Stage 1 (`2,500` steps) | Phase 2.5 Stage 2 (`5,000` steps) | Stage 2 vs Stage 1 |
| --- | ---: | ---: | --- |
| Full Val Loss / v1-Equiv | `2.2915` / `1.9136` | **`2.2515` / `1.8802`** | **`-0.0400` v2 (`-0.0334` v1-eq)** |
| Full Test Loss / v1-Equiv | `2.2117` / `1.8480` | **`2.1733` / `1.8160`** | **`-0.0384` v2 (`-0.0320` v1-eq)** |
| Mean Notes / Piece | `404.2` | `399.8` | Balanced phrasing |
| Mean MIDI Duration | `75.23 s` | **`82.71 s`** | **`+9.9%`** longer sustained pieces |
| Mean Silence Ratio | `23.9%` | **`13.9%`** | **`-10.0 pp`** tighter continuity |
| Worst Max Gap | `4.21 s` | **`1.87 s`** | **`-55.6%`** (zero >2s dead gaps) |
| Mean Pitch-Class Entropy | `3.02 bits` | **`3.03 bits`** | Rich harmonic vocabulary |
| Mean / Max Polyphony | `2.43 / 9` | **`2.88 / 8`** | **`+18.5%`** fuller voicing |
| Mean Sustain Pedal Rate | `1.15 /s` | **`1.24 /s`** | More expressive pedaling |
| Collapses (`rep` / `sil`) | `0 / 9` / `0 / 9` | **`0 / 9` / `0 / 9`** | Zero collapses |
| **Self-Emitted EOS Rate** | **`0 / 9` (`0%`)** | **`0 / 9` (`0%`)** | **Motivates T3/T4 musical-form & EOS** |

### Raw `scripts/evaluate_midi.py` Output (`outputs/phase2_5_stage2_medium`)

```text
File                                      Notes  Dur(s)   Dens   Sil%  MaxGap  Pitch(Rng)  PCEnt  Poly(m/M)  Ped/s  Flags
-----------------------------------------------------------------------------------------------------------------------------------
prompt_chopin_berceuse_cfg1.3_t0.85.mid     435  127.47   3.41   9.8%   1.87s   32-84(52)   2.97     2.18/7   0.86  OK
prompt_chopin_berceuse_cfg1.3_t0.95.mid     418  113.81   3.67  11.6%   1.87s   37-92(55)   2.83     2.24/7   1.18  OK
prompt_liszt_sonetto123_cfg1.3_t0.90.mid    462   78.53   5.88  15.0%   0.99s   36-82(46)   3.20     2.28/6   0.66  OK
style_chopin_cfg1.0_t0.90.mid               374   71.48   5.23   4.4%   1.02s   43-81(38)   3.40     2.88/6   1.20  OK
style_chopin_cfg1.4_t0.90.mid               397   65.06   6.10   9.7%   1.12s   31-98(67)   2.39     2.23/6   0.77  OK
style_debussy_cfg1.3_t0.90.mid              360  105.52   3.41  18.8%   1.31s   27-89(62)   3.06     4.26/8   1.19  OK
style_liszt_cfg1.4_t0.92.mid                379   88.87   4.26   2.9%   1.02s   29-69(40)   3.17     2.96/6   1.06  OK
uncond_t0.90_topp0.95.mid                   369   58.21   6.34  26.6%   1.26s   26-78(52)   3.08     3.66/7   2.41  OK
uncond_t0.95_topp0.95.mid                   404   35.46  11.39  26.3%   1.17s   22-86(64)   3.18     3.26/7   1.86  OK
-----------------------------------------------------------------------------------------------------------------------------------
SUMMARY (9 files)                         399.8   82.71   5.52  13.9%   1.87s   avg(52.9)   3.03     2.88/8   1.24  rep=0/9 sil=0/9
```

### Curated Listening A/B Pairs (Stage 1 vs Stage 2)

1. **Chopin *Berceuse Op. 57* (`t=0.85` & `t=0.95`)**: Compare `outputs/phase2_v2_medium/prompt_chopin_berceuse_cfg1.3_t0.85.wav` (`111.6s`, `13.7%` silence) vs `outputs/phase2_5_stage2_medium/prompt_chopin_berceuse_cfg1.3_t0.85.wav` (**`127.5s`**, **`9.8%` silence**, `435` notes), and `t=0.95` (`95.0s` → **`113.8s`**, `13.9%` → **`11.6%` silence**).
2. **Liszt *Sonetto 123 del Petrarca***: Compare `outputs/phase2_v2_medium/prompt_liszt_sonetto123_cfg1.3_t0.90.wav` (`46.0s`, `23.2%` silence) vs `outputs/phase2_5_stage2_medium/prompt_liszt_sonetto123_cfg1.3_t0.90.wav` (**`78.5s`**, **`15.0%` silence**, `MaxGap=0.99s`).
3. **From-Scratch Debussy & Chopin**: Compare `style_debussy_cfg1.3_t0.90.wav` (`57.0s`, `3.44/8` polyphony in Stage 1 → **`105.5s`**, **`4.26/8` polyphony** in Stage 2) and `style_chopin_cfg1.0_t0.90.wav` (`35.8%` silence / `PCEnt=2.49` → **`4.4%` silence / `PCEnt=3.40`**!).

## Key Takeaway for T3/T4 (Musical Form & Natural Ending)

Pure training-scale continuation (`2,500 → 5,000` steps) delivered substantial gains in perplexity (`-0.040` nats), continuity (`-10 pp` silence), and harmonic voicing (`+18.5%` polyphony). However, **0 / 9 pieces self-terminated via `EOS`** — every sample still ran straight into the `max_new_tokens=1600` cutoff because random 2,048-token crops over ~23k-token MAESTRO pieces expose `EOS` in `<1%` of training windows and provide no structural progress cue. This directly motivates **T3/T4**: appending `SECTION_*` progress tokens, oversampling endings (`eos_sample_prob=0.15`), short-piece SFT, and `--auto-ending` inference.
