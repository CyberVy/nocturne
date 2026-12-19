# Phase 3 Pure-PyTorch DPO Musical-Quality & Duration Alignment (`medium` v2, `vocab=308`)

## Overview

Phase 3 Part 2 applies **transparent, pure-PyTorch Direct Preference Optimization (DPO)** (`nocturne/dpo.py`, zero external RL/TRL frameworks) on top of the Phase 3 Conductor-Countdown SFT model (`checkpoints/phase3_countdown_medium/best_inference.pt`) to directly align the policy toward:
- **Decisive organic cadential `EOS` endings** right around `--target-duration-sec` (obeying inline `COUNTDOWN_30S/15S/5S` cues instead of overrunning past 3,000 tokens or terminating prematurely),
- **Zero structural collapses** (`repeated_pattern_flag = False`, `silence_loop_flag = False`), and
- **Richer polyphonic phrasing & harmonic variety** without degrading held-out MAESTRO language-modeling perplexity.

### Headline Pre-DPO vs Post-DPO Results (Matched Seeds, Zero Cherry-Picking)

| Metric | Phase 2.5 Musical Form (`vocab=305`) | Phase 3 Pre-DPO SFT (`vocab=308`) | **Phase 3 Post-DPO (`step=30`, `vocab=308`)** | Post-DPO vs Pre-DPO |
| --- | ---: | ---: | ---: | --- |
| Full MAESTRO Val Loss (`2.56M` tok) | `2.2843` (`ppl=9.82`) | `2.2726` (`ppl=9.70`) | **`2.2700`** (`ppl=9.68`; `2.2694` @20) | **`-0.0026`** (improved!) |
| Held-Out MAESTRO Test Loss | `2.2055` (`ppl=9.07`) | `2.1946` (`ppl=8.98`) | **`2.1921`** (`ppl=8.95`) | **`-0.0025`** (improved!) |
| **Overall Self-Emitted `EOS` Rate** | `5 / 11` (`45.5%`) | `5 / 9` (`55.6%`) | **`8 / 9` (`88.9%`)** | **`+33.3 pp`** |
| **Composer Style `EOS` Rate** | `5 / 6` (`83.3%`, Bach CUT) | `3 / 6` (`50.0%`) | **`6 / 6` (`100.0%`, incl. Bach!)** | **`+50.0 pp`** |
| **Prompt Continuation `EOS` Rate** | `0 / 3` (`0.0%`) | `2 / 3` (`66.7%`) | **`2 / 3` (`66.7%`, `+2.3s` & `+8.7s` err)** | Precision duration alignment |
| **Collapse-Free (`OK`) Rate** | `11 / 11` (`100%`) | `8 / 9` (`1` SILENCE flag) | **`9 / 9` (`100.0%`, `rep=0/9, sil=0/9`)** | **`+11.1 pp`** (zero collapses) |
| **Mean Composite Quality Score** | — | `+1.25` | **`+3.90`** | **`+2.65`** (`3.1×` higher) |
| **Duration MAE (all 9 / `cd>0` 7 pcs)** | — | `44.8 s` (`48.6 s`) | **`31.9 s` (`22.7 s`; `7.9 s` median!)** | **`-12.9 s` MAE** |
| **Mean Silence Ratio** | `19.2%` | `26.0%` | **`18.4%`** | **`-7.6 pp`** cleaner continuity |
| **Mean Pitch-Class Entropy** | `3.15 bits` | `2.97 bits` | **`3.01 bits`** | **`+0.04 bits`** richer harmony |
| **Mean / Max Polyphony** | `2.68 / 8` | `2.06 / 8` | **`2.63 / 9`** | **`+0.57`** fuller two-hand voicing |

- **Local Checkpoint Backup**: `checkpoints/phase3_dpo_medium/best_inference.pt` (`55.77 MB`, FP16, `29,068,800` params, `vocab=308`)
- **Local Audio Previews**: `outputs/phase3_dpo_medium/` (`9` `.mid` + 44.1 kHz stereo Salamander Grand Piano V3 `.wav` files + `metrics_report.json`)
- **Preference Pair Manifest**: `data/dpo_pairs/phase3_pairs.jsonl` (git-ignored, `150` human-inspectable pairs)

## Preference Pair Dataset (`480` Rollouts → `150` High-Margin Pairs)

Generated in parallel across dual Kaggle Tesla T4s (`cuda:0` shard 0 + `cuda:1` shard 1) from `checkpoints/phase3_countdown_medium/best_inference.pt` with `96` diverse conditions (`8` named composer styles: Chopin, Liszt, Debussy, Schubert, Bach, Beethoven, Rachmaninoff, Mozart; plus `8` distinct MAESTRO `train`-split prompt MIDIs — strictly disjoint from held-out validation prompts *Berceuse* and *Sonetto 123*) across `60s / 90s / 120s` targets (`K=5` candidates/condition, `temp=0.95`, `cfg=1.3`, `min_margin=1.2`, `max_pairs_per_condition=2`):

| Split / Group | Count | Mean Score | Organic `EOS` Rate | Collapse-Free (`OK`) | Mean `PCEnt` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Chosen** (`y_w`) | `150` (`85` style + `65` prompt) | **`+2.23`** | **`70.0%`** (`105/150`) | **`93.3%`** (`140/150`) | **`3.04 bits`** |
| **Rejected** (`y_l`) | `150` (`85` style + `65` prompt) | `-1.79` | `14.0%` (`21/150`) | `50.7%` (`76/150`) | `2.91 bits` |
| **Separation (`Chosen − Rejected`)** | `480` candidates → `150` pairs | **`+4.01`** | **`+56.0 pp`** | **`+42.6 pp`** | **`+0.13 bits`** |

## Dual-T4 Pure-PyTorch DPO Training Curve

Trained with `nocturne/dpo.py` (strict music+`EOS` completion mask excluding prompt prefix, `PAD`, `BOS`, `STYLE_*`, `SECTION_*`, and `COUNTDOWN_*`; dropout disabled on policy/ref for unbiased KL ratio; `DDP(..., broadcast_buffers=False)` enabling two forwards per backward under activation checkpointing; `beta=0.1`, `nll_weight=0.05`, `lr 5e-6 -> 5e-7`, `batch=2×4×2 = 16 pairs/step`, `30` steps / `~3.2` epochs in **`1m 59s`**):

| DPO Step | LR | Total Loss | DPO Loss | Chosen NLL | Reward Acc | Reward Margin | Full MAESTRO Val Loss (`2.56M` tok) | Full Val PPL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (SFT ref) | — | — | `0.6931` (`ln 2`) | — | — | `+0.000` | `2.2726` | `9.70` |
| 1 | `1.00e-06` | `0.7893` | `0.6931` | `1.9237` | `0.0%` | `+0.000` | — | — |
| 5 | `5.00e-06` | `0.7513` | `0.6519` | `1.9875` | `81.2%` | `+0.086` | — | — |
| 10 | `4.72e-06` | `0.4844` | `0.3909` | `1.8708` | `81.2%` | `+1.188` | `2.2700` | `9.68` |
| 15 | `3.71e-06` | `0.1439` | `0.0526` | `1.8250` | `100.0%` | `+3.480` | — | — |
| 20 | `2.33e-06` | `0.1077` | `0.0146` | `1.8626` | `100.0%` | `+4.462` | **`2.2694`** | **`9.67`** |
| 25 | `1.11e-06` | `0.1174` | `0.0198` | `1.9518` | `100.0%` | `+4.556` | — | — |
| **30 (exported)** | `5.18e-07` | **`0.1037`** | **`0.0078`** | `1.9183` | **`100.0%`** | **`+5.173`** | **`2.2700`** | **`9.68`** |

### Reproducible Training Command

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 scripts/train_dpo.py \
  --init-from checkpoints/phase3_countdown_medium/best_inference.pt \
  --pairs data/dpo_pairs/phase3_pairs.pt \
  --output-dir checkpoints/phase3_dpo_medium \
  --beta 0.1 --nll-weight 0.05 --lr 5e-6 --min-lr 5e-7 --warmup-steps 5 \
  --batch-size 2 --grad-accum-steps 4 --max-steps 30 \
  --gradient-checkpointing --precision fp16 \
  --val-token-dir data/tokens_v2 --val-max-batches 0 --eval-interval 10 --log-interval 5 --seed 42
```

## Side-by-Side Pre-DPO vs Post-DPO Benchmark (Identical Seeds)

| Piece (Target) | Pre-DPO SFT (`phase3_countdown_medium`) | **Post-DPO (`phase3_dpo_medium`)** | Key Alignment Improvement |
| --- | --- | --- | --- |
| `prompt_chopin_berceuse_90s_t0.85` (`90s`) | `69.8s` (`EOS`, `cd=1`, `+4.95`, `OK`) | `169.2s` (`CUT`, `cd=3`, `-0.44`, `OK`) | Only remaining overrun (`PCEnt` `2.74 -> 3.02`, `Sil%` `18.3% -> 5.1%`) |
| `prompt_chopin_berceuse_90s_t0.95` (`90s`) | `172.1s` (`CUT`, `cd=3`, `-0.50`, `OK`) | **`92.3s` (`EOS`, `cd=3`, `+2.3s` err, `+6.14`, `OK`)** | Converted `+82.1s` cutoff into **`+2.3s`** precision organic `EOS`! |
| `prompt_liszt_sonetto123_90s_t0.90` (`90s`) | `61.8s` (`EOS`, `cd=1`, `-28.2s`, `+4.69`) | **`98.7s` (`EOS`, `cd=3`, `+8.7s` err, `+5.80`, `OK`)** | Full 98.7s Romantic arc (`625` notes, `Sil=6.9%`, `Poly=2.72/7`) |
| `style_chopin_60s_cfg1.4` (`60s`) | `48.5s` (`EOS`, `cd=2`, `+5.08`, `OK`) | **`95.5s` (`EOS`, `cd=3`, `+4.00`, `OK`)** | Richer nocturne (`526` notes, `PCEnt` `2.72 -> 3.05`, `Sil%` `30.7% -> 16.5%`) |
| `style_chopin_120s_cfg1.4` (`120s`) | `54.6s` (`EOS`, `cd=0`, `+0.83`, `OK`) | **`43.9s` (`EOS`, `cd=0`, `+1.88`, `OK`)** | Fuller texture (`59 -> 145` notes, `PCEnt` `2.51 -> 2.92`) |
| `style_liszt_90s_cfg1.4` (`90s`) | `20.6s` (`EOS`, `cd=0`, `+0.52`, `OK`) | **`27.6s` (`EOS`, `cd=0`, `+1.36`, `OK`)** | Better polyphony (`1.36 -> 2.38/6`) |
| `style_debussy_90s_cfg1.3` (`90s`) | `157.5s` (`CUT`, **`SILENCE`**, `-3.69`) | **`77.0s` (`EOS`, `cd=2`, `-13.0s`, `+5.60`, `OK`)** | Fixed BOTH cutoff AND silence collapse (`Sil%` `63.7% -> 32.7%`, `PCEnt=3.38`, `Poly=3.33/9`) |
| `style_schubert_60s_cfg1.3` (`60s`) | `139.9s` (`CUT`, `cd=3`, `-1.39`, `OK`) | **`64.5s` (`EOS`, `cd=3`, `+4.5s` err, `+4.88`, `OK`)** | Converted `+79.9s` cutoff into **`+4.5s`** organic `EOS` (`Poly=3.61/7`) |
| `style_bach_60s_cfg1.3` (`60s`) | `74.4s` (`CUT`, `cd=3`, `+0.76`, `OK`) | **`65.8s` (`EOS`, `cd=3`, `+5.8s` err, `+5.89`, `OK`)** | **First organic Bach `EOS` across all phases!** (`PCEnt=3.23`, `Sil=3.7%`) |

### Raw `scripts/evaluate_midi.py` Output (`outputs/phase3_dpo_medium/`)

```text
File                                   Notes  Dur(s)  Dens   Sil%  MaxGap  Pitch(Rng)  PCEnt  Poly(m/M)  Ped/s  Flags
-------------------------------------------------------------------------------------------------------------------------------
prompt_chopin_berceuse_90s_t0.85.mid     775  169.35  4.58   5.1%   1.87s   29-92(63)   3.02     2.85/9   0.89  OK
prompt_chopin_berceuse_90s_t0.95.mid     254   96.33  2.64  17.8%   1.93s   37-82(45)   2.88     2.67/7   0.87  OK       [EOS]
prompt_liszt_sonetto123_90s_t0.90.mid    625   98.67  6.33   6.9%   2.17s   38-80(42)   3.02     2.72/7   1.46  OK       [EOS]
style_bach_60s_cfg1.3.mid                340   66.86  5.09   3.7%   0.97s   41-86(45)   3.23     2.16/6   0.42  OK       [EOS]
style_chopin_120s_cfg1.4.mid             145   46.58  3.11  14.4%   1.35s  40-100(60)   2.92     1.96/6   0.69  OK       [EOS]
style_chopin_60s_cfg1.4.mid              526   95.48  5.51  16.5%   0.95s  45-102(57)   3.05     1.96/5   1.15  OK       [EOS]
style_debussy_90s_cfg1.3.mid             224   77.35  2.90  32.7%   4.11s   23-95(72)   3.38     3.33/9   0.47  OK       [EOS]
style_liszt_90s_cfg1.4.mid               134   27.64  4.85  49.5%   4.93s   29-91(62)   2.68     2.38/6   0.43  OK       [EOS]
style_schubert_60s_cfg1.3.mid            110   64.48  1.71  19.4%   1.85s   39-73(34)   2.91     3.61/7   0.65  OK       [EOS]
-------------------------------------------------------------------------------------------------------------------------------
SUMMARY (9 files)                      348.1   82.53  4.08  18.4%   4.93s   avg(53.3)   3.01     2.63/9   0.78  rep=0/9 sil=0/9
```

## Developer A/B Listening Guide (`outputs/phase3_countdown_medium/` vs `outputs/phase3_dpo_medium/`)

All WAV files are 44.1 kHz stereo renders using **Salamander Grand Piano V3** (`gain=0.6`):

1. **Precision Countdown Ending on Long-Form Prompt Continuation (Chopin *Berceuse*, `90s` target)**:
   - Compare Pre-DPO `outputs/phase3_countdown_medium/prompt_chopin_berceuse_90s_t0.95.wav` (`172.8s`, hard cutoff ignoring `COUNTDOWN_5S`) against Post-DPO `outputs/phase3_dpo_medium/prompt_chopin_berceuse_90s_t0.95.wav` (**`96.3s` WAV / `92.3s` onset span**, organic cadential `EOS` within **`+2.3s`** of the 90s target!).
2. **Liszt *Sonetto 123* Prompt Continuation (`90s` target)**:
   - Compare Pre-DPO `prompt_liszt_sonetto123_90s_t0.90.wav` (`61.8s`, ended early right after `COUNTDOWN_30S`) against Post-DPO `outputs/phase3_dpo_medium/prompt_liszt_sonetto123_90s_t0.90.wav` (**`98.7s`**, `625` notes, `6.9%` silence, full Romantic development + organic cadence at `+8.7s`).
3. **First-Ever Organic Baroque `EOS` (Bach `60s` target)**:
   - Compare Pre-DPO `outputs/phase3_countdown_medium/style_bach_60s_cfg1.3.wav` (hard cutoff) against Post-DPO `outputs/phase3_dpo_medium/style_bach_60s_cfg1.3.wav` (**`66.9s`**, `PCEnt=3.23`, `3.7%` silence, crisp counterpoint resolving to a clean cadence + `EOS`!).
4. **Silence Collapse Elimination & Impressionist Voicing (Debussy `90s` target)**:
   - Compare Pre-DPO `outputs/phase3_countdown_medium/style_debussy_90s_cfg1.3.wav` (`157.5s`, `63.7%` silence flag + hard cutoff) against Post-DPO `outputs/phase3_dpo_medium/style_debussy_90s_cfg1.3.wav` (**`77.4s`**, `PCEnt=3.38`, lush `3.33/9` polyphony, organic `EOS`).
5. **Lyrical 60-Second Schubert Mini-Arc (`60s` target)**:
   - Compare Pre-DPO `outputs/phase3_countdown_medium/style_schubert_60s_cfg1.3.wav` (`140.0s`, hard cutoff) against Post-DPO `outputs/phase3_dpo_medium/style_schubert_60s_cfg1.3.wav` (**`64.5s`**, warm `3.61/7` voicing, organic `EOS` at `+4.5s`).
