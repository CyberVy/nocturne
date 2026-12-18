# Phase 2 Listening & Objective MIDI A/B Evaluation (`medium` v2, Stage 1)

## Overview

Curated Phase 2 audio preview batch generated from the compact FP16 `medium` v2 inference checkpoint (`checkpoints/phase2_v2_medium/best_inference.pt`, `55.8 MB`, `29.06M` params, Stage 1 Step 2,500 / `163.8M` v2 tokens, full `val_loss=2.2915` / v1-equiv `1.9136`, full `test_loss=2.2117` / v1-equiv `1.8480`) and rendered to 44.1 kHz stereo WAV using the upgraded **Salamander Grand Piano V3** concert grand SoundFont (`SalamanderGrandPiano-V3+20200602.sf2`, 16 velocity layers, `gain=0.6`).

All `.mid` and `.wav` previews are stored locally in git-ignored `outputs/phase2_v2_medium/`, alongside:
- `outputs/phase1_baseline/` (Phase 1 baseline, FluidR3_GM)
- `outputs/phase1_5_modern_base/` (Phase 1.5 `modern_base`, FluidR3_GM)
- `outputs/phase1_5_modern_base_hq/` (exact Phase 1.5 MIDIs re-rendered with Salamander Grand Piano V3 SF2 for apples-to-apples acoustic vs MIDI comparison)

## KV-Cache & Batched CFG Inference Benchmark (Tesla T4)

Measured on Tesla T4 generating `1,024` greedy tokens (`--temperature 0.0 --no-eos`) from `best_inference.pt` (`medium`, `29.06M` params, `9L/512D`, `ctx=2048`):

| Mode | Tokens Generated | Wall Time | Throughput | Speedup | Greedy Cached == Uncached |
| --- | ---: | ---: | ---: | ---: | --- |
| `uncond` (`cfg=1.0`, `use_cache=True`) | `1,024` | **`7.46 s`** | **`137.2 tok/s`** | **`1.73x`** | **YES** |
| `uncond` (`cfg=1.0`, `use_cache=False`) | `1,024` | `12.94 s` | `79.1 tok/s` | Baseline | — |
| `chopin` (`cfg=1.4`, batched `[cond; uncond]`, `use_cache=True`) | `1,024` | **`7.63 s`** | **`134.1 tok/s`** | **`3.13x`** | **YES** |
| `chopin` (`cfg=1.4`, batched `[cond; uncond]`, `use_cache=False`) | `1,024` | `23.88 s` | `42.9 tok/s` | Baseline | — |

Because incremental single-token KV-cached decoding at `batch=1` is memory-bandwidth bound on Tesla T4, batching `[cond; uncond]` (`batch=2`) for Classifier-Free Guidance runs at **`134.1 tok/s`** — within **2.3%** of unguided single-stream speed! Across the full `1,600`-token listening batch with sampling guards, generation ran at **`112.1–119.7 tok/s`** (`13.4–14.3 s` per 45–115 s piece).

## Curated Phase 2 Listening Batch (`outputs/phase2_v2_medium/`)

Every piece uses `--max-new-tokens 1600 --min-new-tokens 600 --repetition-penalty 1.05 --repetition-window 64` and `--max-consecutive-time-shifts 4` (`3` on `style_debussy_cfg1.3_t0.90`).

| File | Mode & Prompt | Sampling & CFG Settings | WAV Duration | Size |
| --- | --- | --- | ---: | ---: |
| `prompt_chopin_berceuse_cfg1.3_t0.85.wav` | Continuation — Chopin *Berceuse Op. 57* (`256` prompt tok, matched) | `style=chopin, cfg=1.3, temp=0.85, top_p=0.95, seed=201` | **`114.64 s`** | `19.28 MB` |
| `prompt_chopin_berceuse_cfg1.3_t0.95.wav` | Continuation — Chopin *Berceuse Op. 57* (`256` prompt tok, matched) | `style=chopin, cfg=1.3, temp=0.95, top_p=0.95, seed=202` | **`98.00 s`** | `16.49 MB` |
| `prompt_liszt_sonetto123_cfg1.3_t0.90.wav` | Continuation — Liszt *Sonetto 123 del Petrarca* (`256` prompt tok, matched) | `style=liszt, cfg=1.3, temp=0.90, top_p=0.95, seed=301` | `48.99 s` | `8.24 MB` |
| `style_chopin_cfg1.0_t0.90.wav` | From-scratch — `COMPOSER_CHOPIN` (`cfg=1.0`, same seed as CFG 1.4) | `style=chopin, cfg=1.0, temp=0.90, top_p=0.95, seed=401` | `62.80 s` | `10.57 MB` |
| `style_chopin_cfg1.4_t0.90.wav` | From-scratch — `COMPOSER_CHOPIN` (`cfg=1.4`, same seed as CFG 1.0) | `style=chopin, cfg=1.4, temp=0.90, top_p=0.95, seed=401` | `93.65 s` | `15.75 MB` |
| `style_liszt_cfg1.4_t0.92.wav` | From-scratch — `COMPOSER_LISZT` | `style=liszt, cfg=1.4, temp=0.92, top_p=0.95, seed=501` | `78.07 s` | `13.13 MB` |
| `style_debussy_cfg1.3_t0.90.wav` | From-scratch — `COMPOSER_DEBUSSY` | `style=debussy, cfg=1.3, temp=0.90, top_p=0.95, seed=603` | `64.04 s` | `10.77 MB` |
| `uncond_t0.90_topp0.95.wav` | Unconditional — `STYLE_UNCOND` | `style=uncond, cfg=1.0, temp=0.90, top_p=0.95, seed=101` | `44.65 s` | `7.51 MB` |
| `uncond_t0.95_topp0.95.wav` | Unconditional — `STYLE_UNCOND` | `style=uncond, cfg=1.0, temp=0.95, top_p=0.95, seed=104` | **`108.60 s`** | `18.27 MB` |

## Side-by-Side Objective Progression (`scripts/evaluate_midi.py`)

### Batch Summary: Phase 1 vs Phase 1.5 vs Phase 2

| Metric | Phase 1 `base` (`5` files) | Phase 1.5 `modern_base` (`6` files) | Phase 2 `medium` v2 (`9` files) | Phase 2 vs Phase 1.5 |
| --- | ---: | ---: | ---: | --- |
| Full Val Entropy (v1-equiv) | `2.5026` | `1.9801` | **`1.9136`** (`2.2915` v2) | **`-0.0665` nats** |
| Full Test Entropy (v1-equiv) | `2.4417` | `1.9048` | **`1.8480`** (`2.2117` v2) | **`-0.0568` nats** |
| Mean Notes / Piece | `214.4` | `272.7` | **`404.2`** | **`+48.2%`** fuller pieces |
| Mean MIDI Duration | `27.01 s` | `50.05 s` | **`75.23 s`** | **`+50.3%`** longer sustained forms |
| Mean Note Density | `9.00 notes/s` | `6.38 notes/s` | **`6.13 notes/s`** | Natural Classical/Romantic pacing |
| Mean Silence Ratio | `30.8%` | `25.9%` | **`23.9%`** | **`-2.0` pp** cleaner continuity |
| Mean Pitch-Class Entropy | `1.99 bits` | `2.94 bits` | **`3.02 bits`** | **`+0.08 bits`** richer harmony |
| Mean / Max Polyphony | `2.63 / 9` | `2.24 / 11` | **`2.43 / 9`** | Richer balanced voicing |
| Mean Sustain Pedal Rate | `1.78 /s` | `0.90 /s` | **`1.15 /s`** | More expressive pedaling |
| Repeated-Pattern Collapses | `1 / 5` (`20%`) | `0 / 6` (`0%`) | **`0 / 9` (`0%`)** | Zero collapses |
| Silence-Loop Collapses | `1 / 5` (`20%`) | `0 / 6` (`0%`) | **`0 / 9` (`0%`)** | Zero collapses |

### Raw `scripts/evaluate_midi.py` Output (`outputs/phase2_v2_medium`)

```text
File                                      Notes  Dur(s)   Dens   Sil%  MaxGap  Pitch(Rng)  PCEnt  Poly(m/M)  Ped/s  Flags
-----------------------------------------------------------------------------------------------------------------------------------
prompt_chopin_berceuse_cfg1.3_t0.85.mid     388  111.63   3.48  13.7%   1.87s   37-82(45)   3.12     2.30/7   1.74  OK
prompt_chopin_berceuse_cfg1.3_t0.95.mid     435   94.99   4.58  13.9%   1.87s   30-88(58)   3.15     2.31/7   1.07  OK
prompt_liszt_sonetto123_cfg1.3_t0.90.mid    496   45.99  10.78  23.2%   0.99s   34-85(51)   3.26     2.37/7   1.22  OK
style_chopin_cfg1.0_t0.90.mid               398   57.76   6.89  35.8%   3.67s  34-106(72)   2.49     2.79/8   0.52  OK
style_chopin_cfg1.4_t0.90.mid               389   87.39   4.45  48.1%   4.21s  38-107(69)   2.93     2.59/9   0.64  OK
style_debussy_cfg1.3_t0.90.mid              364   57.04   6.38  17.7%   0.95s   29-93(64)   3.34     3.44/8   2.21  OK
style_liszt_cfg1.4_t0.92.mid                368   75.06   4.90  10.2%   0.98s   41-72(31)   3.00     1.74/5   1.28  OK
uncond_t0.90_topp0.95.mid                   420   41.65  10.08  38.6%   1.10s   33-87(54)   3.01     2.61/5   0.86  OK
uncond_t0.95_topp0.95.mid                   380  105.60   3.60  13.4%   1.87s   33-98(65)   2.91     1.72/8   0.85  OK
-----------------------------------------------------------------------------------------------------------------------------------
SUMMARY (9 files)                         404.2   75.23   6.13  23.9%   4.21s   avg(56.6)   3.02     2.43/9   1.15  rep=0/9 sil=0/9
```

## Developer A/B Listening Guide

1. **Acoustic Isolation A/B (Same MIDI, Upgraded SoundFont)**:
   - Compare `outputs/phase1_5_modern_base/prompt_chopin_berceuse_t0.85.wav` (`FluidR3_GM.sf2`) vs `outputs/phase1_5_modern_base_hq/prompt_chopin_berceuse_t0.85.wav` (`SalamanderGrandPiano-V3`). This isolates acoustic piano resonance & velocity layering from MIDI composition quality.
2. **Matched Chopin *Berceuse Op. 57* Continuation (Phase 1.5 HQ vs Phase 2)**:
   - Compare `outputs/phase1_5_modern_base_hq/prompt_chopin_berceuse_t0.85.wav` (`88.95s`, `267` notes, `25.6%` silence, `PCEnt=2.78`) vs `outputs/phase2_v2_medium/prompt_chopin_berceuse_cfg1.3_t0.85.wav` (**`111.63s`**, **`388` notes**, **`13.7%` silence**, **`PCEnt=3.12`**, `1.74` pedal/s).
   - Also compare `t0.95`: `38.51s` / `33.7%` silence in Phase 1.5 vs **`94.99s`** / **`13.9%` silence** / **`PCEnt=3.15`** in Phase 2!
3. **Matched Liszt *Sonetto 123* Continuation (Phase 1.5 HQ vs Phase 2)**:
   - Compare `outputs/phase1_5_modern_base_hq/prompt_liszt_sonetto123_t0.90.wav` (`312` notes, `PCEnt=2.56`, `0.31` pedal/s) vs `outputs/phase2_v2_medium/prompt_liszt_sonetto123_cfg1.3_t0.90.wav` (**`496` notes**, **`PCEnt=3.26`**, `1.22` pedal/s, `max_gap=0.99s`).
4. **Composer Conditioning & CFG A/B**:
   - **Same-seed CFG comparison**: `style_chopin_cfg1.0_t0.90.wav` (`PCEnt=2.49`, `57.8s`) vs `style_chopin_cfg1.4_t0.90.wav` (`PCEnt=2.93`, `87.4s`).
   - **Cross-composer contrast**: compare `style_debussy_cfg1.3_t0.90.wav` (`PCEnt=3.34`, lush `3.44/8` polyphony & `2.21` pedal/s) against `style_liszt_cfg1.4_t0.92.wav` (`75.1s`, only `10.2%` silence, `max_gap=0.98s`).
   - Note on CFG tuning for rarer composers (`DEBUSSY` has 37 train tracks vs 145 for `CHOPIN`): moderate `cfg_scale=1.25–1.35` with `max_consecutive_time_shifts=3` avoids over-sharpening while preserving distinct harmonic color.
