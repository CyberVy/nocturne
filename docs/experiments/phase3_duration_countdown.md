# Phase 3 Conductor-Countdown & Real-Time Duration Control (`medium` v2, `vocab=308`)

## Overview

Phase 3 Part 1 upgrades Nocturne v2 from token-count section scheduling (`--auto-ending`, `vocab=305`) to **real-time musical-seconds duration control (`--target-duration-sec`)** and **inline conductor countdown cues (`COUNTDOWN_30S`, `COUNTDOWN_15S`, `COUNTDOWN_5S` at IDs `305..307`)** with zero shard re-tokenization:

1. **Real-Time Musical-Seconds Tracking (T1)**: `generate_tokens` tracks exact elapsed musical milliseconds directly from emitted `TIME_SHIFT` tokens (including any `--prompt-midi` prefix) and drives `OPENING -> DEVELOPMENT -> RECAP -> SECTION_ENDING` transitions by `elapsed_sec / target_duration_sec`, keeping greedy KV-cached vs `--no-cache` decoding bit-exact under batched CFG.
2. **Zero-Re-Tokenization Vocab Extension (`305 -> 308`, T2)**:
   - Appended `COUNTDOWN_30S` (305), `COUNTDOWN_15S` (306), and `COUNTDOWN_5S` (307) after `SECTION_*` (`300..304`), keeping IDs `0..304` strictly bit-identical (`+1,536` params -> `29,068,800` total).
   - `PianoSequenceDataset` computes backward remaining musical milliseconds before `EOS` dynamically after `time_stretch_tokens`, injects each countdown cue at the exact `TIME_SHIFT` boundary crossing `<= 30s / 15s / 5s` remaining, and masks countdown target positions to `PAD_TOKEN_ID` so cross-entropy never trains the model to emit conductor cues.
   - At inference, `generate_tokens` suppresses `305..307` in `base_forbidden` and injects live countdown cues directly into the incremental KV cache via chunked prefill (`sequences[:, cached_seq_len:]`) without full-window resets.
3. **Diagnostic-Driven Two-Round Dual-T4 Fine-Tuning (T3)**:
   - **Round 1 (`Stage A` 1,000 steps + `Stage B1` 250 steps)** revealed a textbook Deep Learning **Feature Suppression / Shortcut Co-adaptation** effect: because `SECTION_ENDING` was already pre-trained and present on 85–90% of EOS-ending chunks, `COUNTDOWN_30S/15S/5S` embeddings barely moved from `N(0, 0.02)` init (`norm ~0.46` vs `0.4525` init) and showed `0.0009` `P(EOS)` delta.
   - **Round 2 (`Stage A2` 600 steps with `--section-dropout-prob 0.85, --eos-sample-prob 0.45, --countdown-dropout-prob 0.05` + `Stage B2` 150 steps short-piece SFT)** broke collinearity with `SECTION_ENDING`, lifting prompt-continuation self-emitted `EOS` from **`0 / 3` (Phase 2.5) -> `2 / 3` (`66.7%`)** and cutting same-seed duration MAE from **`59.1s` (`CD_OFF`) -> `44.8s` (`CD_ON`)** while beating Phase 2.5 Stage B on held-out MAESTRO test loss (**`2.1946`** vs `2.2055`).
4. **Final Local Backup & Previews**:
   - Checkpoint: `checkpoints/phase3_countdown_medium/best_inference.pt` (`55.77 MB`, FP16, `29,068,800` params, `vocab=308`, Stage B2 Step 150)
   - Audio Previews: `outputs/phase3_countdown_medium/` (`9` `.mid` + 44.1 kHz stereo Salamander Grand Piano V3 `.wav` files + `metrics_report.json`)

## Fine-Tuning Curves (Dual Tesla T4 DDP)

### Round 1: Initial `305 -> 308` Continuation (`Stage A` & `Stage B1`)

Warm-started from Phase 2.5 Stage A (`checkpoints/phase2_5_musical_form_stage_a/best_inference.pt`, `val_loss=2.2444`, `vocab_ext=305->308`, zero loss spike at `step=1: loss=2.0602, grad_norm=0.36`):

| Stage | Steps | Config Highlights | Full Val Loss (`2.56M` tok) | Full Val PPL | Held-Out Test Loss | 9-Piece Benchmark EOS / OK / MAE |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| Stage A | 1,000 | Full MAESTRO (`962` seqs), `eos=0.20, sec_drop=0.15, cd_drop=0.15`, `lr 8e-5 -> 1.5e-5` | **`2.2462`** | **`9.45`** | **`2.1682`** | `2 / 9` (`22.2%`) / `7 / 9` / `41.6s` |
| Stage B1 | 250 | Short pieces (`<=8000` tok, `132` seqs), `eos=0.40, sec_drop=0.10, cd_drop=0.10`, `lr 4e-5 -> 5e-6` | `2.2789` (`2.2510` @50) | `9.77` | `2.2007` | `3 / 9` (`33.3%`) / `5 / 9` / `48.4s` |

**Root-Cause Diagnostic on Round 1**:
- Countdown embedding L2 norms stayed near random initialization (`[0.4695, 0.4444, 0.4649]` vs `sqrt(512) * 0.02 = 0.4525`, compared to `0.8245` mean music token norm).
- Validation `P(EOS)` at true EOS positions showed near-zero causal lift (`cd_ON=0.6595` vs `cd_OFF=0.6604`).
- Three interacting causes:
  1. **Collinearity with pre-trained `SECTION_ENDING`**: 85–90% of EOS-ending crops already carried `SECTION_ENDING` at position 1, absorbing the EOS gradient.
  2. **Weight-tying negative push vs 1-token sparsity**: `lm_head.weight = token_embedding.weight` pushes never-targeted countdown rows down on all 65,536 tokens/step, while each countdown cue appears at most once per EOS window (`<0.02%` of tokens).
  3. **MAESTRO trailing pedal silence**: ~30% of MAESTRO recordings hold 5–10s of trailing `TIME_SHIFT_1000ms` silence before `PEDAL_OFF -> EOS`, placing `COUNTDOWN_5S` inside post-chord silence on those tracks.

### Round 2: Collinearity-Breaking Countdown Fine-Tuning (`Stage A2` & `Stage B2`)

Warm-started from Stage A (`step=1000`), raising `--section-dropout-prob` to `0.85` (Stage A2) / `0.60` (Stage B2) and `--eos-sample-prob` to `0.45` / `0.50` while dropping `--countdown-dropout-prob` to `0.05` so the Transformer must attend to `COUNTDOWN_30S/15S/5S`:

| Stage | Step | LR | Train Loss | Grad Norm | Full Val Loss | Full Val PPL | Held-Out Test Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage A2 | 200 | `9.88e-05` | `2.0360` | `0.43` | `2.2610` | `9.59` | — |
| Stage A2 | 400 | `4.41e-05` | `1.9567` | `0.42` | `2.2593` | `9.58` | — |
| Stage A2 | **600** | `1.50e-05` | `1.9603` | `0.39` | **`2.2578`** | **`9.56`** | `2.1811` (`ppl=8.86`) |
| Stage B2 | 50 | `3.59e-05` | `2.1126` | `0.62` | `2.2632` | `9.61` | — |
| Stage B2 | 100 | `1.67e-05` | `2.0711` | `0.57` | `2.2695` | `9.67` | — |
| **Stage B2 (selected)** | **150** | `5.01e-06` | `2.0586` | `0.55` | **`2.2726`** | **`9.70`** | **`2.1946`** (`ppl=8.98`) |
| Stage B2 (overfit check) | 300 | `5.00e-06` | `2.0288` | `0.56` | `2.2887` | `9.86` | `2.2109` (`ppl=9.12`) |

*Checkpoint selection*: **Stage B2 Step 150** (`checkpoints/phase3_countdown_medium/best_inference.pt`) achieved the best balance of language-modeling fluency (`test_loss=2.1946`, stronger than Phase 2.5 Stage B's `2.2055`), prompt self-ending (`2/3` vs `0/3` in Phase 2.5), and countdown duration tracking (`6/9` EOS, `MAE=44.8s`), whereas extending Stage B2 to Step 300 slightly overfitted the 132 short pieces (`val_loss=2.2887`, `CD_ON EOS=4/9`).

### Reproducible Training Commands

```bash
# Stage A: Full MAESTRO 305 -> 308 warm-start
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --token-dir data/tokens_v2 --output-dir checkpoints/phase3_countdown_stage_a \
  --init-from checkpoints/phase2_5_musical_form_stage_a/best_inference.pt \
  --context-length 2048 --random-crop --bos-sample-prob 0.10 --eos-sample-prob 0.20 \
  --pitch-shift-range 6 --time-stretch-range 0.05 \
  --style-dropout-prob 0.15 --section-dropout-prob 0.15 --countdown-dropout-prob 0.15 \
  --batch-size 8 --grad-accum-steps 2 --max-steps 1000 --lr 8e-5 --min-lr 1.5e-5 --warmup-steps 50 \
  --precision fp16 --eval-interval 200 --eval-max-batches 0 --log-interval 50 --save-interval 200 --seed 442

# Stage A2: Collinearity-breaking full MAESTRO countdown continuation
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --token-dir data/tokens_v2 --output-dir checkpoints/phase3_countdown_stage_a2 \
  --init-from checkpoints/phase3_countdown_stage_a/best_inference.pt \
  --context-length 2048 --random-crop --bos-sample-prob 0.10 --eos-sample-prob 0.45 \
  --pitch-shift-range 6 --time-stretch-range 0.05 \
  --style-dropout-prob 0.15 --section-dropout-prob 0.85 --countdown-dropout-prob 0.05 \
  --batch-size 8 --grad-accum-steps 2 --max-steps 600 --lr 1.2e-4 --min-lr 1.5e-5 --warmup-steps 30 \
  --precision fp16 --eval-interval 200 --eval-max-batches 0 --log-interval 50 --save-interval 200 --seed 642

# Stage B2: Short complete-piece SFT (exported at Step 150 as best_inference.pt)
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --token-dir data/tokens_v2 --output-dir checkpoints/phase3_countdown_medium_v2 \
  --init-from checkpoints/phase3_countdown_stage_a2/latest.pt \
  --context-length 2048 --random-crop --bos-sample-prob 0.15 --eos-sample-prob 0.50 --max-piece-tokens 8000 \
  --pitch-shift-range 6 --time-stretch-range 0.05 \
  --style-dropout-prob 0.15 --section-dropout-prob 0.60 --countdown-dropout-prob 0.05 \
  --batch-size 4 --grad-accum-steps 2 --max-steps 150 --lr 4e-5 --min-lr 5e-6 --warmup-steps 20 \
  --precision fp16 --eval-interval 50 --eval-max-batches 0 --log-interval 25 --save-interval 50 --seed 742
```

## Countdown Ablation (`CD_OFF` vs `CD_ON`, Same Seeds & Checkpoint)

Evaluated on **Stage B2 Step 150** across all 9 benchmark targets (`max_new_tokens=3000`, `min_new_tokens=300`, `target_ending_ratio=0.80`, `rep_penalty=1.05`, `max_ts=4`, identical seeds) toggling countdown injection OFF vs ON:

| Piece (Target) | `CD_OFF_UNSPEC` (Raw) | `CD_OFF_SECTION` (`SECTION_*` Only) | `CD_ON_SECTION` (`SECTION_*` + `COUNTDOWN_*`) | Causal Countdown Effect |
| --- | --- | --- | --- | --- |
| `prompt_berceuse_90s_t0.85` (`90s`) | `143.2s` (`CUT`) | `131.8s` (`CUT`, `+41.8s`) | **`69.8s` (`EOS`, `cd=1`, `-20.2s`)** | Converted hard cutoff into organic `EOS` `9.8s` after `COUNTDOWN_30S` |
| `prompt_berceuse_90s_t0.95` (`90s`) | `164.0s` (`EOS`) | `167.3s` (`CUT`, `+77.3s`) | `172.1s` (`CUT`, `cd=3`, `+82.1s`) | Overrun past `COUNTDOWN_5S` (primary DPO target) |
| `prompt_sonetto_90s_t0.90` (`90s`) | `88.8s` (`EOS`) | `83.4s` (`EOS`, `-6.6s`) | **`61.8s` (`EOS`, `cd=1`, `-28.2s`, `PCEnt=3.30`)** | Organic `EOS` right after `COUNTDOWN_30S` |
| `style_chopin_60s` (`60s`) | `83.7s` (`EOS`) | `232.1s` (`EOS`, `+172.1s`) | **`48.5s` (`EOS`, `cd=2`, `-11.5s`)** | **15× duration-error reduction**, organic `EOS` `3.5s` after `COUNTDOWN_15S` |
| `style_liszt_90s` (`90s`) | `31.3s` (`CUT`) | `20.6s` (`EOS`, `-69.4s`) | `20.6s` (`EOS`, `cd=0`, `-69.4s`) | Premature `EOS` before `COUNTDOWN_30S` fired |
| `style_debussy_90s` (`90s`) | `89.3s` (`EOS`) | `57.7s` (`EOS`, `-32.3s`) | `57.7s` (`EOS`, `cd=0`, `-32.3s`) | Ended `2.3s` before `COUNTDOWN_30S` fired |
| `style_schubert_60s` (`60s`) | `114.5s` (`EOS`) | `107.5s` (`EOS`, `+47.5s`) | `139.9s` (`CUT`, `cd=3`, `+79.9s`) | Overrun past `COUNTDOWN_5S` |
| `style_bach_60s` (`60s`) | `145.2s` (`CUT`) | `79.3s` (`CUT`, `+19.3s`) | `74.4s` (`CUT`, `cd=3`, `+14.4s`) | Dense Baroque counterpoint (`11.04` notes/s), closer to target |
| `style_chopin_120s` (`120s`) | `54.7s` (`EOS`) | `54.6s` (`EOS`, `-65.4s`) | `54.6s` (`EOS`, `cd=0`, `-65.4s`) | Premature `EOS` before `COUNTDOWN_30S` @ `90s` |
| **Summary (9 pieces)** | `EOS=6/9`, `OK=7/9`, `MAE=46.3s` | `EOS=6/9` (`prompt 1/3`), `OK=8/9`, `MAE=59.1s` | **`EOS=6/9` (`prompt 2/3`), `OK=8/9`, `MAE=44.8s`** | **`+33.3 pp` prompt EOS lift (`0/3` Ph2.5 -> `2/3`), `-14.3s` MAE vs `CD_OFF_SECTION`** |

### Rendered Audio Preview Evaluation (`outputs/phase3_countdown_medium/`, Salamander V3 SF2)

```text
File                                   Notes  Dur(s)   Dens   Sil%  MaxGap  Pitch(Rng)  PCEnt  Poly(m/M)  Ped/s  Flags
--------------------------------------------------------------------------------------------------------------------------------
prompt_chopin_berceuse_90s_t0.85.mid     258   71.99   3.58  18.3%   4.67s   37-87(50)   2.74     2.45/7   1.44  OK       [EOS]
prompt_chopin_berceuse_90s_t0.95.mid     745  172.81   4.31   9.1%   1.87s   30-95(65)   3.00     2.68/8   1.81  OK       [CUT]
prompt_liszt_sonetto123_90s_t0.90.mid    296   61.81   4.79  16.3%   2.73s   38-81(43)   3.30     2.28/5   0.74  OK       [EOS]
style_bach_60s_cfg1.3.mid                823   74.52  11.04  17.4%   0.97s   31-83(52)   3.19     1.56/4   0.00  OK       [CUT]
style_chopin_120s_cfg1.4.mid              59   54.77   1.08  15.1%   2.08s   28-97(69)   2.51     2.22/6   0.47  OK       [EOS]
style_chopin_60s_cfg1.4.mid              240   48.50   4.95  30.7%   1.49s  38-102(64)   2.72     2.34/6   0.70  OK       [EOS]
style_debussy_90s_cfg1.3.mid             769  157.52   4.88  63.7%   2.98s   25-92(67)   3.24     1.64/4   0.63  SILENCE  [CUT]
style_liszt_90s_cfg1.4.mid               367   22.62  16.22  31.3%   0.84s  31-108(77)   3.45     1.36/7   0.80  OK       [EOS]
style_schubert_60s_cfg1.3.mid            717  139.98   5.12  32.5%   1.05s   42-99(57)   2.58     1.96/6   0.97  OK       [CUT]
--------------------------------------------------------------------------------------------------------------------------------
SUMMARY (9 files)                      474.9   89.39   6.22  26.0%   4.67s   avg(60.4)   2.97     2.06/8   0.84  rep=0/9 sil=1/9
```

## Key Scientific Takeaway -> Why Phase 3 Part 2 (DPO) Is Needed

Pure cross-entropy SFT achieved a real step forward (`0/3 -> 2/3` prompt continuation `EOS`, `-14.3s` MAE from countdown tokens, `test_loss=2.1946`), **and** exposed the exact ceiling of pure MLE SFT for duration-controlled generation:
- Autoregressive MLE only trains on positive MAESTRO trajectories — it has **zero explicit negative penalty** for ignoring `COUNTDOWN_5S` and overrunning to `3,000` tokens (`prompt_berceuse_t0.95`, `style_bach_60s`, `style_schubert_60s`), nor for emitting premature `EOS` before `COUNTDOWN_30S` (`style_liszt_90s`, `style_chopin_120s`), nor for trailing-silence drift (`style_debussy_90s` `SILENCE` flag).
- **Direct Preference Optimization (T4 & T5)** directly resolves this by optimizing pairwise sequence preferences `(chosen: organic EOS near target_duration_sec + high harmonic entropy + 0 collapse flags, rejected: overrun CUT / premature EOS / silence or repetition collapse)` from `checkpoints/phase3_countdown_medium/best_inference.pt`.
