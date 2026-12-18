# Phase 2 Pretraining Experiment (`medium` v2, Duration + Style, ctx=2048)

## Overview

Phase 2 upgrades Nocturne to a clean **v2 architecture** (dropping v1 backward compatibility):

1. **Duration + Style v2 Tokenizer (`vocab_size = 300`)**: Replaces all 88 `NOTE_OFF` tokens with 64 non-linear `DURATION` bins (`20ms–4000ms`), adds 11 composer/style prefix control tokens (`STYLE_UNCOND`, 9 named MAESTRO composers, `COMPOSER_OTHER`), eliminates 100% of dangling note-offs, and compresses full MAESTRO v3.0.0 by **`-16.51%`** (`+19.77%` longer musical horizon per `ctx=2048` window).
2. **Slimmed Pure-Modern `medium` Transformer (`29.06M` params)**: Pure **RoPE + RMSNorm + SwiGLU + incremental KV Cache** (`9L / 512D / 8H / 1408FF`, `ctx=2048`), scaled 1.5x deeper than Phase 1.5 `modern_base` (`19.43M`, 6L) with optional per-block `gradient_checkpointing`.
3. **v2 Augmentation & CFG Training**: Train-only random-offset cropping (`bos_sample_prob=0.10`), `±6` semitone pitch transposition, uniform `±5%` time-stretch (`TIME_SHIFT` + `DURATION`), and `15%` style prefix dropout (`STYLE_UNCOND`) for Classifier-Free Guidance (CFG).

- **Run Date**: 2026-12-19
- **Stage 1 Checkpoint (Backed Up & Evaluated)**: `checkpoints/phase2_v2_medium/best_inference.pt` (`55.8 MB`, FP16 weights, **Step 2,500 / `163.8M` v2 tokens ≈ `196.2M` v1-equivalent music tokens**; Colab T4 quota expired cleanly between Step 2,600 and 3,000 while periodic backups preserved Step 2,500 weights and `metrics.jsonl`).
- **Full-Split Evaluation (`best_inference.pt`)**:
  - **Full Validation (`2,563,608` v2 tokens)**: Conditional `val_loss = 2.2915` (`ppl = 9.89`) / Unconditional `2.2923` (`ppl = 9.90`). Normalized to v1 token length (`× 0.8351`), this equals **`1.9136` nats/v1-tok** (**`-0.0665` nats better than Phase 1.5's 4,500-step `1.9801`** at just 2,500 steps!).
  - **Full Test (`2,944,050` v2 tokens)**: Conditional `test_loss = 2.2117` (`ppl = 9.13`) / Unconditional `2.2120` (`ppl = 9.13`). Normalized to v1 token length (`× 0.8356`), this equals **`1.8480` nats/v1-tok** (**`-0.0568` nats better than Phase 1.5's 4,500-step `1.9048`**).

## MAESTRO v3.0.0 Tokenization: v1 vs v2 Compression

Tokenized all 1,276 official MAESTRO v3.0.0 MIDI files into v2 `uint16` shards (`data/tokens_v2/`, `53.6 MB` backed up locally):

| Split | Sequences | v1 Tokens (`vocab=313`) | v2 Tokens (`vocab=300`) | Total Reduction | Horizon Gain (`ctx=2048`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | `962` | `27,023,935` | **`22,560,968`** | `-16.51%` | `+19.78%` |
| `validation` | `137` | `3,069,974` | **`2,563,608`** | `-16.49%` | `+19.75%` |
| `test` | `177` | `3,523,647` | **`2,944,050`** | `-16.45%` | `+19.69%` |
| **Total** | **`1,276`** | **`33,617,556`** | **`28,068,626`** | **`-16.51%`** | **`+19.77%`** |

- **Why `-16.51%` total (`-43.4%` `TIME_SHIFT`)**: Under explicit `(optional TIME_SHIFT, optional VELOCITY, NOTE_ON, DURATION)`, `DURATION` replaces `NOTE_OFF` 1-for-1 while eliminating all interstitial `TIME_SHIFT` tokens that previously existed solely to advance time to a `NOTE_OFF` event (theoretical total ceiling `<25%`; measured `-43.4%` `TIME_SHIFT` reduction on Phase 1.5 MIDIs).
- **Composer Prefix Coverage (`train`, 962 tracks)**: `81.1%` (`780 / 962`) map to a named composer token (`SCHUBERT=166, CHOPIN=145, BACH=125, BEETHOVEN=110, LISZT=97, RACHMANINOFF=38, DEBUSSY=37, SCHUMANN=34, MOZART=28`), with `182` (`18.9%`) mapped to `COMPOSER_OTHER`.

## Architecture & Training Configuration

| Component | Phase 1.5 (`modern_base`, v1) | Phase 2 (`medium`, v2) |
| --- | --- | --- |
| Parameters | `19,434,496` (`6L / 512D / 8H`) | **`29,064,704`** (`9L / 512D / 8H`) |
| Feed-Forward | SwiGLU (`d_ff = 1408`) | SwiGLU (`d_ff = 1408`) |
| Tokenizer / Vocab | v1 `NOTE_ON`/`NOTE_OFF` (`313`) | **v2 Duration + Style (`300`)** |
| Context Window | `2,048` v1 tokens (~40–70s) | **`2,048` v2 tokens (~50–85s)** |
| Prefix Conditioning | None (`BOS` only) | **`[STYLE_TOKEN, ...]` at pos 0 (`15%` CFG dropout)** |
| Augmentations | `random_crop` (`bos=0.10`), `±6` semitones | `+ time_stretch=±5%` on `DURATION` & `TIME_SHIFT` |
| Batch / LR Schedule | `8 × 4` (`65,536` tok/step), `6e-4 → 6e-5` | `8 × 4` (`65,536` tok/step), `5e-4 → 5e-5` (`warmup=200`, `max_steps=3000` adjusted at Step 750) |
| Precision / Grad Ckpt | `fp16` (`GradScaler`), `grad_ckpt=False` | `fp16` (`GradScaler`), `grad_ckpt=False` (`5,263 MiB` VRAM) |
| Compact Backup | `37.4 MB` FP16 | **`55.8 MB` FP16** (`6.0x` smaller than `333 MB` `best.pt`) |

### T4 VRAM & Throughput Benchmark (`medium`, `29.06M`, `ctx=2048`, `fp16`)

| Setting | Peak Allocated VRAM | Cold Benchmark `tok/s` | Sustained Thermal `tok/s` (`77°C`, `65W`) |
| --- | ---: | ---: | ---: |
| `bs=8 x accum=4`, `grad_ckpt=False` (used) | `4,927.4 MiB` (`5,263 MiB` smi) | `34,016` | **`~28,600`** (`~34.3k` v1-equiv) |
| `bs=8 x accum=4`, `grad_ckpt=True` | **`1,340.1 MiB`** (`3.7x` lower) | `25,346` | — |
| `bs=16 x accum=2`, `grad_ckpt=False` | `9,309.5 MiB` | `33,218` | — |

### Reproducible Training Command

```bash
PYTHONPATH=. python3 scripts/train.py \
  --token-dir data/tokens_v2 \
  --output-dir checkpoints/phase2_v2_medium \
  --preset medium \
  --context-length 2048 \
  --random-crop \
  --bos-sample-prob 0.10 \
  --pitch-shift-range 6 \
  --time-stretch-range 0.05 \
  --style-dropout-prob 0.15 \
  --batch-size 8 \
  --grad-accum-steps 4 \
  --max-steps 3000 \
  --lr 5e-4 \
  --min-lr 5e-5 \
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
```

## Loss Progression (Verified from `checkpoints/phase2_v2_medium/metrics.jsonl`)

Periodic validation uses `50` batches (`762,242` non-pad v2 validation tokens, zero augmentation). At Step 750, `max_steps` was cleanly adjusted from `4800` to `3000` via `--auto-resume` to fit the remaining Colab T4 quota (`0` spike on resume).

| Step | v2 Tokens Seen | LR | Train Loss | Grad Norm | Periodic Val Loss | Periodic Val PPL | Throughput (`tok/s`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.07M` | `2.50e-06` | `5.8076` | `8.26` | — | — | `23,811` |
| 250 | `16.38M` | `5.00e-04` | `2.9698` | `0.63` | `2.9857` | `19.80` | `28,507` |
| 500 | `32.77M` | `4.95e-04` | `2.6810` | `0.38` | `2.7512` | `15.66` | `28,831` |
| 750 | `49.15M` | `4.84e-04` | `2.5210` | `0.38` | `2.5880` | `13.30` | `28,400` |
| 1,000 | `65.54M` | `4.15e-04` | `2.4456` | `0.33` | `2.4874` | `12.03` | `28,806` |
| 1,250 | `81.92M` | `3.61e-04` | `2.3566` | `0.33` | `2.4228` | `11.28` | `28,739` |
| 1,500 | `98.30M` | `3.00e-04` | `2.3786` | `0.33` | `2.3725` | `10.72` | `28,347` |
| 1,750 | `114.69M` | `2.38e-04` | `2.2426` | `0.30` | `2.3360` | `10.34` | `28,701` |
| 2,000 | `131.07M` | `1.78e-04` | `2.2534` | `0.30` | `2.3122` | `10.10` | `28,584` |
| 2,250 | `147.46M` | `1.25e-04` | `2.2126` | `0.29` | `2.2929` | `9.90` | `28,245` |
| **2,500** | **`163.84M`** | `8.46e-05` | `2.1993` | `0.30` | **`2.2792`** | **`9.77`** | `28,405` |
| 2,600 | `170.39M` | `7.24e-05` | `2.2007` | `0.30` | — | — | `28,700` |

## Full-Split Evaluation & Cross-Phase Comparison

Evaluated over every non-pad token in MAESTRO v3.0.0 `validation` (`2,563,608` v2 tokens) and `test` (`2,944,050` v2 tokens) on Tesla T4 (`430.5 MiB` peak eval VRAM, zero augmentation):

| Model / Checkpoint | Vocab / Tok | Steps (Music Equiv.) | Raw Full Val Loss (PPL) | v1-Equiv Val Entropy | Raw Full Test Loss (PPL) | v1-Equiv Test Entropy |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Phase 1 `base` (`ctx=1024`) | `313` (v1) | `1,200` (`78.6M` v1) | `2.5026` (`12.21`) | `2.5026` | `2.4417` (`11.49`) | `2.4417` |
| Phase 1.5 `modern_base` (`ctx=2048`) | `313` (v1) | `4,500` (`294.9M` v1) | `1.9801` (`7.24`) | `1.9801` | `1.9048` (`6.72`) | `1.9048` |
| Phase 2 `medium` v2 (Stage 1, `cond`) | **`300` (v2)** | **`2,500` (`196.2M` v1-eq)** | **`2.2915` (`9.89`)** | **`1.9136`** | **`2.2117` (`9.13`)** | **`1.8480`** |
| Phase 2 `medium` v2 (Stage 1, `uncond`) | `300` (v2) | `2,500` (`196.2M` v1-eq) | `2.2923` (`9.90`) | `1.9143` | `2.2120` (`9.13`) | `1.8482` |

*Note: v1-equivalent entropy multiplies raw v2 cross-entropy by `N_v2 / N_v1` (`0.8351` on val, `0.8356` on test), comparing total nats per identical piece of music across tokenizers.*

## Key Takeaways & Next-Session Stage 2 Plan

1. **Stronger Musical Modeling in Fewer Tokens**: Even at Stage 1 Step 2,500 (`163.8M` v2 tokens ≈ `196.2M` v1-equiv, two-thirds of Phase 1.5's music budget), Phase 2 `medium` already surpasses Phase 1.5's 4,500-step total musical cross-entropy by **`-0.0665` nats/v1-tok on validation** and **`-0.0568` nats/v1-tok on test** — with zero overfitting (loss decreased monotonically at every single eval).
2. **Ready for Stage 2 Polish/Continuation**: `checkpoints/phase2_v2_medium/best_inference.pt` (`55.8 MB`) and `data/tokens_v2/` (`53.6 MB`) are backed up locally and verified loadable on CPU/GPU. A subsequent Stage 2 run (+2,000–3,000 steps from `best_inference.pt` with cosine decay `1.5e-4 → 2e-5`) can push this `29.1M` model substantially further without repeating tokenization or Stage 1.
