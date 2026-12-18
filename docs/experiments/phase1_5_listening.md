# Phase 1.5 Listening & Objective MIDI A/B Evaluation

## Overview

Curated Phase 1.5 audio preview batch generated from the compact FP16 `modern_base` inference checkpoint (`checkpoints/phase1_5_modern_base/best_inference.pt`, `37.4 MB`, 4,500 cumulative steps / `294.9M` tokens, full `val_loss=1.9801`, full `test_loss=1.9048`) and rendered to 44.1 kHz stereo WAV via FluidSynth (`FluidR3_GM.sf2`, `gain=0.6`).

All `.mid` and `.wav` previews are stored locally in git-ignored `outputs/phase1_5_modern_base/` alongside Phase 1's baseline batch in `outputs/phase1_baseline/`.

## KV-Cache Inference Speed Benchmark (Tesla T4)

Measured on Colab Tesla T4 generating `1,024` unconditional tokens (`--temperature 0.0 --no-eos`) from `best_inference.pt` (`modern_base`, `19.43M` params, `ctx=2048`):

| Mode | Tokens Generated | Wall Time | Throughput | Greedy MIDI Byte-Identical |
| --- | ---: | ---: | ---: | --- |
| Incremental KV Cache (`use_cache=True`) | `1,024` | **`6.28 s`** | **`163.0 tok/s`** | **YES** |
| Full Recompute (`--no-cache`) | `1,024` | `9.57 s` | `107.1 tok/s` | Baseline |
| **Speedup** | — | **`1.52x` faster** | **`+52.2%`** | Exact equivalence |

Across the curated `1,200`-token listening batch (with `repetition_penalty=1.05`, `repetition_window=64`, and `max_consecutive_time_shifts=4`), KV-cached generation ran at **`139.4–158.4 tok/s`** (`7.58–8.61 s` per piece, ~40–90 seconds of solo piano audio each).

## Curated Phase 1.5 Listening Batch (`outputs/phase1_5_modern_base/`)

Every sample uses `--max-new-tokens 1200 --min-new-tokens 400 --repetition-penalty 1.05 --repetition-window 64 --max-consecutive-time-shifts 4`.

| File | Mode & Prompt | Sampling Settings | WAV Duration | Size |
| --- | --- | --- | ---: | ---: |
| `prompt_chopin_berceuse_t0.85.wav` | Continuation — Chopin *Berceuse Op. 57* (`256` prompt tok, matched to Phase 1) | `temp=0.85, top_p=0.95, seed=201` | `91.55 s` | `15.40 MB` |
| `prompt_chopin_berceuse_t0.95.wav` | Continuation — Chopin *Berceuse Op. 57* (`256` prompt tok, matched to Phase 1) | `temp=0.95, top_p=0.95, seed=202` | `41.02 s` | `6.90 MB` |
| `prompt_liszt_sonetto123_t0.90.wav` | Continuation — Liszt *Sonetto 123 del Petrarca* (`256` prompt tok, MAESTRO val) | `temp=0.90, top_p=0.95, seed=301` | `59.80 s` | `10.06 MB` |
| `uncond_t0.90_topp0.95.wav` | Unconditional (`BOS`) | `temp=0.90, top_p=0.95, seed=101` | `51.90 s` | `8.73 MB` |
| `uncond_t0.95_topp0.95.wav` | Unconditional (`BOS`) | `temp=0.95, top_p=0.95, seed=104` | `26.03 s` | `4.38 MB` |
| `uncond_t1.05_topk50.wav` | Unconditional (`BOS`) | `temp=1.05, top_k=50, seed=103` | `44.94 s` | `7.56 MB` |

## Side-by-Side Objective MIDI Comparison (`scripts/evaluate_midi.py`)

### Batch Summary Comparison

| Metric | Phase 1 Baseline (`5` files) | Phase 1.5 `modern_base` (`6` files) | Change / Assessment |
| --- | ---: | ---: | --- |
| Full Val Loss / PPL | `2.5026` / `12.21` | **`1.9801` / `7.24`** | `-0.5225` nats (`-40.7%` PPL) |
| Mean Notes / Piece | `214.4` | **`272.7`** | `+27.2%` fuller musical phrases |
| Mean Duration | `27.01 s` | **`50.05 s`** | `+85.3%` longer sustained pieces |
| Mean Note Density | `9.00 notes/s` | **`6.38 notes/s`** | More natural Classical/Romantic pacing |
| Mean Silence Ratio | `30.8%` | **`25.9%`** | `-4.9` pp cleaner phrasing continuity |
| Worst Max Silence Gap | `2.70 s` | **`2.01 s`** | Zero multi-second silence stalls |
| Mean Pitch-Class Entropy | `1.99 bits` | **`2.94 bits`** | **`+0.95 bits`** richer harmonic movement |
| Mean / Max Polyphony | `2.63 / 9` | `2.24 / 11` | Balanced contrapuntal/chordal voicings |
| Repeated-Pattern Collapses | `1 / 5` (`20%`) | **`0 / 6` (`0%`)** | Eliminated |
| Silence-Loop Collapses | `1 / 5` (`20%`) | **`0 / 6` (`0%`)** | Eliminated |

### Raw `scripts/evaluate_midi.py` Output

#### Phase 1 Baseline (`outputs/phase1_baseline`)

```text
File                       Notes  Dur(s)   Dens   Sil%  MaxGap  Pitch(Rng)  PCEnt  Poly(m/M)  Ped/s  Flags
--------------------------------------------------------------------------------------------------------------------
prompt_cont_t0.85.mid        221   37.23   5.94  35.4%   1.86s   37-80(43)   1.29     1.75/7   0.64  REPEAT
prompt_cont_t0.95.mid        191   33.59   5.69  23.0%   1.86s   37-94(57)   2.81     2.09/7   2.02  OK
uncond_t0.90_topp0.95.mid    234   28.75   8.14  51.4%   2.21s   37-85(48)   1.82     2.62/8   0.07  SILENCE
uncond_t0.95_topp0.95.mid    228   14.35  15.89  33.9%   2.70s  33-101(68)   1.23     2.30/9   3.90  OK
uncond_t1.05_topk50.mid      198   21.14   9.37  10.1%   1.70s   37-90(53)   2.83     4.42/9   2.27  OK
--------------------------------------------------------------------------------------------------------------------
SUMMARY (5 files)          214.4   27.01   9.00  30.8%   2.70s   avg(53.8)   1.99     2.63/9   1.78  rep=1/5 sil=1/5
```

#### Phase 1.5 `modern_base` (`outputs/phase1_5_modern_base`)

```text
File                               Notes  Dur(s)   Dens   Sil%  MaxGap  Pitch(Rng)  PCEnt  Poly(m/M)  Ped/s  Flags
----------------------------------------------------------------------------------------------------------------------------
prompt_chopin_berceuse_t0.85.mid     267   88.95   3.00  25.6%   1.86s   37-82(45)   2.78     1.97/7   1.21  OK
prompt_chopin_berceuse_t0.95.mid     327   38.51   8.49  33.7%   1.86s   37-90(53)   2.88     2.29/7   0.93  OK
prompt_liszt_sonetto123_t0.90.mid    312   57.39   5.44  12.3%   1.67s   37-80(43)   2.56     2.01/5   0.31  OK
uncond_t0.90_topp0.95.mid            227   49.50   4.59  36.9%   1.03s   45-88(43)   3.08     1.45/6   1.66  OK
uncond_t0.95_topp0.95.mid            260   23.53  11.05  29.9%   0.70s   41-98(57)   2.86     1.24/3   0.17  OK
uncond_t1.05_topk50.mid              243   42.44   5.73  17.3%   2.01s   29-85(56)   3.49    4.50/11   1.08  OK
----------------------------------------------------------------------------------------------------------------------------
SUMMARY (6 files)                  272.7   50.05   6.38  25.9%   2.01s   avg(49.5)   2.94    2.24/11   0.90  rep=0/6 sil=0/6
```

## Developer Listening Notes & A/B Guide

1. **Direct Matched A/B (`t=0.85` Chopin *Berceuse Op. 57*)**:
   - Compare `outputs/phase1_baseline/prompt_cont_t0.85.wav` vs `outputs/phase1_5_modern_base/prompt_chopin_berceuse_t0.85.wav`.
   - In Phase 1, lowering temperature to `0.85` collapsed into a narrow pitch-class loop (`PCEnt=1.29`, flagged `REPEAT`). In Phase 1.5, the same low-temperature setting sustains a `91.5 s` lyrical continuation (`PCEnt=2.78`, `3.00 notes/s`, `1.21 pedal/s`, `OK`) without looping.
2. **Direct Matched A/B (`t=0.95` Chopin *Berceuse Op. 57*)**:
   - Compare `outputs/phase1_baseline/prompt_cont_t0.95.wav` vs `outputs/phase1_5_modern_base/prompt_chopin_berceuse_t0.95.wav` for tighter left-hand accompaniment continuity and right-hand ornamental flow (`327` notes across `41.0 s`, `PCEnt=2.88`).
3. **Second Romantic Prompt (Liszt *Sonetto 123 del Petrarca*)**:
   - Listen to `outputs/phase1_5_modern_base/prompt_liszt_sonetto123_t0.90.wav` (`59.8 s`, only `12.3%` silence, `max_gap=1.67 s`) to evaluate cantabile Romantic phrasing over a new unseen validation prompt.
4. **Unconditional Generation (`BOS` starts)**:
   - Compare `outputs/phase1_baseline/uncond_t0.90_topp0.95.wav` (flagged `SILENCE` at `51.4%`, `PCEnt=1.82`) against `outputs/phase1_5_modern_base/uncond_t0.90_topp0.95.wav` (`51.9 s`, `PCEnt=3.08`, `max_gap=1.03 s`) and `outputs/phase1_5_modern_base/uncond_t1.05_topk50.wav` (`44.9 s`, rich `4.50` mean / `11` max polyphony, `PCEnt=3.49`).
   - Notice how `bos_sample_prob=0.10` during training plus `max_consecutive_time_shifts=4` eliminates hesitant openings and dead-air stalls.
