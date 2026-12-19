# Phase 2.5 Musical-Form & Natural-Ending Fine-Tuning (`medium` v2 + `SECTION_*`, `vocab=305`)

## Overview

Phase 2.5's second milestone solves the structural ending limitation observed across Phase 1, Phase 1.5, Phase 2 Stage 1, and Phase 2.5 Stage 2 (`0 / 9` self-emitted `EOS` under random-crop pretraining) by adding **musical-form progress conditioning** (`SECTION_*` tokens), **EOS tail oversampling** (`eos_sample_prob`), **short complete-piece SFT** (`--max-piece-tokens`), and **`--auto-ending` inference**:

1. **Backward-Compatible Vocab Extension (`300 → 305`)**: Appended 5 section control tokens (`SECTION_UNSPEC`, `SECTION_OPENING`, `SECTION_DEVELOPMENT`, `SECTION_RECAP`, `SECTION_ENDING`) at IDs `300..304`, keeping IDs `0..299` bit-identical so existing v2 token shards (`data/tokens_v2/`) need zero re-tokenization and Stage 2's 300-vocab checkpoint warm-starts smoothly (`token_embedding` rows `0..299` copied verbatim in FP32, rows `300..304` initialized `N(0, 0.02)`, weight tying preserved; `+2,560` params → `29,067,264` total).
2. **2-Token Conditioning Prefix (`[STYLE, SECTION, ...]`)**: `PianoSequenceDataset` computes each window's relative position within its piece (`<0.25` opening, `0.25–0.60` development, `0.60–0.85` recap, `>=0.85` / piece tail ending), masks `target_ids[0] = PAD_TOKEN_ID` so cross-entropy evaluates purely on music tokens, and applies train-only `section_dropout_prob` (`SECTION_UNSPEC`) + `eos_sample_prob` tail oversampling (varied tail length `512..2046` anchored to `seq_end` so `EOS` appears across realistic ending runway positions).
3. **Two-Stage Dual-T4 Fine-Tuning**:
   - **Stage A (Full MAESTRO Musical-Form Continue Pretraining)**: `1,200` steps (`78.6M` v2 tokens) on all `962` MAESTRO train pieces (`bos=0.10, eos=0.15, sec_drop=0.15`, `lr 1.0e-4 → 2e-5`). Full validation loss improved further past Stage 2 (`2.2515 → 2.2444`, `test_loss = 2.1661` / v1-equiv **`1.8100`**!), confirming `SECTION_*` carries real predictive musical-form signal.
   - **Stage B (Short Complete-Piece SFT)**: `300` steps (`9.8M` v2 tokens) on the `132` shortest complete MAESTRO pieces (`--max-piece-tokens 8000`, `765,873` tokens, `bos=0.15, eos=0.35, sec_drop=0.10`, `lr 4e-5 → 5e-6`), teaching complete piece arcs and decisive cadential `SECTION_ENDING → EOS` resolution.
4. **Final Local Backup & Previews**:
   - Checkpoint: `checkpoints/phase2_5_musical_form/best_inference.pt` (`55.76 MB`, FP16, `29,067,264` params, `vocab=305`, verified loadable on CPU/GPU)
   - Audio Previews: `outputs/phase2_5_musical_form/` (`11` `.mid` + 44.1 kHz stereo Salamander Grand Piano V3 `.wav` files, **`0 / 11` collapses**, **`5 / 6` (`83.3%`) composer-conditioned from-scratch self-emitted `EOS` rate**)

## Fine-Tuning Curves (Dual Tesla T4 DDP)

### Stage A: Full MAESTRO Musical-Form Continue Pretraining (`962` seqs, `11,500` chunks, `batch=8×2×2`)

Warm-started from `checkpoints/phase2_5_stage2_medium/best_inference.pt` (`vocab_ext=300->305`) with zero initial loss spike (`step=1: loss=2.1297, grad_norm=0.34`, sustained `~55.4k tok/s`):

| Stage A Step | LR | Train Loss | Grad Norm | Full Val Loss (`2.56M` tok) | Full Val PPL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `2.00e-06` | `2.1297` | `0.34` | — | — |
| 200 | `9.67e-05` | `2.0861` | `0.38` | `2.2586` | `9.57` |
| 400 | `8.32e-05` | `2.1017` | `0.36` | `2.2572` | `9.56` |
| 600 | `6.28e-05` | `2.0020` | `0.36` | `2.2522` | `9.51` |
| 800 | `4.17e-05` | `2.0415` | `0.36` | `2.2520` | `9.51` |
| 1,000 | `2.59e-05` | `2.0822` | `0.34` | `2.2465` | `9.45` |
| **1,200** | `2.00e-05` | `2.0759` | `0.35` | **`2.2444`** | **`9.43`** |

### Stage B: Short Complete-Piece SFT (`--max-piece-tokens 8000`, `132` seqs, `438` chunks, `batch=4×2×2`)

Inspecting MAESTRO v3.0.0 train piece lengths showed only `3` pieces fit `<= 2048` tokens (`12` at `<= 4000`, `68` at `<= 6000`, and **`132` complete short pieces / `765,873` tokens at `<= 8000`**), making `--max-piece-tokens 8000` the sweet spot to learn complete short-piece arcs without memorizing a handful of tracks:

| Stage B Step | LR | Train Loss | Grad Norm | Full Val Loss (All MAESTRO) | 6-Sample `--auto-ending` EOS / OK |
| ---: | ---: | ---: | ---: | ---: | --- |
| 50 | `3.96e-05` | `2.2451` | `0.56` | `2.2548` (`ppl=9.53`) | `1 / 6` EOS (`5 / 6` OK) |
| 100 | `3.47e-05` | `2.2528` | `0.52` | `2.2635` (`ppl=9.62`) | — |
| 150 | `2.57e-05` | `2.1125` | `0.59` | `2.2742` (`ppl=9.72`) | — |
| 200 | `1.58e-05` | `2.0327` | `0.54` | `2.2779` (`ppl=9.76`) | — |
| 250 | `7.99e-06` | `2.1187` | `0.52` | `2.2811` (`ppl=9.79`) | — |
| **300 (exported)** | `5.00e-06` | `2.0375` | `0.54` | `2.2843` (`ppl=9.82`, test `2.2055`) | **`2 / 6` @1600 / `4 / 9` (`9/9` OK) @2000** |

*Checkpoint selection note*: Stage B Step 300 traded a tiny `+0.030` nats on long-piece MAESTRO validation (still better than Phase 2 Stage 1's `2.2915` / `2.2117`!) for dramatically stronger musical form, **`100%` collapse-free generation (`9 / 9` and `11 / 11` OK on the first uncurated draw)**, richer harmonic entropy (`3.15` vs `2.86` bits), and decisively higher self-emitted `EOS` completion.

### Reproducible Training Commands

```bash
# Stage A: Full MAESTRO musical-form continuation (300 -> 305 vocab extension)
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --token-dir data/tokens_v2 \
  --output-dir checkpoints/phase2_5_musical_form_stage_a \
  --init-from checkpoints/phase2_5_stage2_medium/best_inference.pt \
  --context-length 2048 --random-crop --bos-sample-prob 0.10 --eos-sample-prob 0.15 \
  --pitch-shift-range 6 --time-stretch-range 0.05 --style-dropout-prob 0.15 --section-dropout-prob 0.15 \
  --batch-size 8 --grad-accum-steps 2 --max-steps 1200 --lr 1.0e-4 --min-lr 2e-5 --warmup-steps 50 \
  --precision fp16 --eval-interval 200 --eval-max-batches 0 --log-interval 50 --save-interval 200 --seed 242

# Stage B: Short complete-piece SFT (132 MAESTRO pieces <= 8,000 tokens)
PYTHONPATH=. OMP_NUM_THREADS=2 torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --token-dir data/tokens_v2 \
  --output-dir checkpoints/phase2_5_musical_form \
  --init-from checkpoints/phase2_5_musical_form_stage_a/best_inference.pt \
  --context-length 2048 --random-crop --bos-sample-prob 0.15 --eos-sample-prob 0.35 --max-piece-tokens 8000 \
  --pitch-shift-range 6 --time-stretch-range 0.05 --style-dropout-prob 0.15 --section-dropout-prob 0.10 \
  --batch-size 4 --grad-accum-steps 2 --max-steps 300 --lr 4e-5 --min-lr 5e-6 --warmup-steps 30 \
  --precision fp16 --eval-interval 50 --eval-max-batches 0 --log-interval 25 --save-interval 100 --seed 342
```

## Self-Emitted EOS Completion & `--auto-ending` Ablation

Testing all 6 composer-conditioned from-scratch pieces (`max_new_tokens=2000`, `min_new_tokens=600`, identical seeds/CFG/guards) with **`--auto-ending --target-ending-ratio 0.60`** (`AUTO_ARC`: `OPENING → DEVELOPMENT → RECAP → SECTION_ENDING` at step `1,200`) vs **`--section unspec`** (auto-ending disabled):

| Piece | `--section unspec` (OFF) | `--auto-ending` (ON, `SECTION_ENDING`@1200) | Causal Musical-Form Effect |
| --- | --- | --- | --- |
| `style_chopin_cfg1.0` | `650` tok (`EOS`) | **`642` tok (`EOS`, `93.2s`)** | Complete short Chopin nocturne arc |
| `style_chopin_cfg1.4` | `614` tok (`EOS`, early) | **`1,255` tok (`EOS`, `61.4s`)** | `OPENING→DEV→RECAP` sustains form until `SECTION_ENDING`@1200, resolves 52 tok later |
| `style_liszt_cfg1.4` | `715` tok (`EOS`, early) | **`1,218` tok (`EOS`, `111.2s`)** | Develops full 111s piece through arc, cadences 15 tok after `SECTION_ENDING`@1200 |
| `style_debussy_cfg1.3` | `2,003` tok (`cutoff`) | **`1,621` tok (`EOS`, `106.3s`)** | Converted hard cutoff into organic cadential `EOS` |
| `style_schubert_cfg1.3` | `2,003` tok (`cutoff`) | **`610` tok (`EOS`, `67.5s`)** | Converted hard cutoff into complete short lyrical piece (`PCEnt=3.36`) |
| `style_bach_cfg1.3` | `2,003` tok (`cutoff`) | `2,003` tok (`cutoff`, `47.4s`) | Dense dry Baroque counterpoint (`11.12` notes/s, `0.13` ped/s) |
| **Composer Self-Ending Rate** | `3 / 6` (`50.0%`) | **`5 / 6` (`83.3%`)** | **`+33.3 pp` EOS rate + controlled piece length & non-premature development** |

- Across the full 11-piece batch (including 3 long-form prompt continuations of Chopin *Berceuse* / Liszt *Sonetto 123* and 2 `STYLE_UNCOND` tracks), **`5 / 11` (`45.5%`)** overall and **`5 / 6` (`83.3%`)** of composer-styled pieces self-terminated organically via `EOS` — up from **`0 / 9` (`0%`)** in Phase 2 Stage 1 and **`0 / 9` (`0%`)** in Phase 2.5 Stage 2!

## Cross-Phase Progression Summary

| Metric | Phase 1 `base` | Phase 1.5 `modern_base` | Phase 2 Stage 1 (`2.5k`) | Phase 2.5 Stage 2 (`5k` DDP) | **Phase 2.5 Musical Form (`Stage A` / `Stage B`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Val Loss (v1-equiv) | `2.5026` | `1.9801` | `2.2915` (`1.9136`) | `2.2515` (`1.8802`) | **`2.2444` (`1.8743`)** / `2.2843` (`1.9076`) |
| Full Test Loss (v1-equiv) | `2.4417` | `1.9048` | `2.2117` (`1.8480`) | `2.1733` (`1.8160`) | **`2.1661` (`1.8100`)** / `2.2055` (`1.8429`) |
| Mean MIDI Duration | `27.01 s` | `50.05 s` | `75.23 s` | `82.71 s` | **`98.59 s`** (`11` files) |
| Mean Pitch-Class Entropy | `1.99 bits` | `2.94 bits` | `3.02 bits` | `3.03 bits` | **`3.15 bits`** (highest yet) |
| Mean / Max Polyphony | `2.63 / 9` | `2.24 / 11` | `2.43 / 9` | `2.88 / 8` | **`2.68 / 8`** |
| Collapses (`rep` / `sil`) | `1/5` / `1/5` | `0/6` / `0/6` | `0/9` / `0/9` | `0/9` / `0/9` | **`0/11` / `0/11`** (zero seed cherry-picking!) |
| Composer Self-Ending (`EOS`) | `0%` | `0%` | `0%` (`0/4`) | `0%` (`0/4`) | **`83.3%` (`5/6`; `4/4` on matched styles!)** |

### Raw `scripts/evaluate_midi.py` Output (`outputs/phase2_5_musical_form`)

```text
File                                      Notes  Dur(s)   Dens   Sil%  MaxGap  Pitch(Rng)  PCEnt  Poly(m/M)  Ped/s  Flags
-------------------------------------------------------------------------------------------------------------------------------------
prompt_chopin_berceuse_cfg1.3_t0.85.mid     528  110.82   4.76  12.5%   1.87s   32-87(55)   3.17     2.24/7   1.08  OK
prompt_chopin_berceuse_cfg1.3_t0.95.mid     501  119.35   4.20  11.5%   1.87s   37-92(55)   3.05     2.49/7   1.39  OK
prompt_liszt_sonetto123_cfg1.3_t0.90.mid    564   81.34   6.93  11.0%   0.99s   35-85(50)   3.22     2.62/7   0.84  OK
style_bach_cfg1.3_t0.90.mid                 527   47.40  11.12   5.0%   1.05s   28-91(63)   3.15     1.81/5   0.13  OK
style_chopin_cfg1.0_t0.90.mid               141   93.21   1.51  27.2%   4.17s   29-95(66)   3.27     3.27/7   0.32  OK   [EOS]
style_chopin_cfg1.4_t0.90.mid               307   61.42   5.00  28.2%   2.25s   29-95(66)   3.18     2.75/6   0.62  OK   [EOS]
style_debussy_cfg1.3_t0.90.mid              376  106.29   3.54  38.0%   4.82s   33-86(53)   3.03     3.11/7   0.90  OK   [EOS]
style_liszt_cfg1.4_t0.92.mid                272  111.21   2.45  27.9%   2.96s   29-86(57)   2.92     3.37/8   0.72  OK   [EOS]
style_schubert_cfg1.3_t0.90.mid             133   67.52   1.97  45.8%   3.83s   29-69(40)   3.36     3.70/8   0.62  OK   [EOS]
uncond_t0.90_topp0.95.mid                   499  103.06   4.84   1.2%   1.03s   37-85(48)   3.18     2.73/6   0.49  OK
uncond_t0.95_topp0.95.mid                   518  182.85   2.83   2.9%   1.17s  35-108(73)   3.09     1.40/6   0.22  OK
-------------------------------------------------------------------------------------------------------------------------------------
SUMMARY (11 files)                        396.9   98.59   4.47  19.2%   4.82s   avg(56.9)   3.15     2.68/8   0.67  rep=0/11 sil=0/11
```

## Final A/B Listening Guide (`outputs/phase2_5_musical_form/`)

1. **Natural Cadential Ending A/B (Hard Cutoff vs Self-Emitted `EOS`)**:
   - **Chopin (`cfg=1.4`)**: Compare Stage 2's hard-cut `outputs/phase2_5_stage2_medium/style_chopin_cfg1.4_t0.90.wav` (`68.1s`, cut mid-phrase) against `outputs/phase2_5_musical_form/style_chopin_cfg1.4_t0.90.wav` (`64.4s`, transitions to `SECTION_ENDING` at token 1,200 and resolves cleanly to `EOS` at 1,255!).
   - **Liszt (`cfg=1.4`)**: Compare Stage 2's `style_liszt_cfg1.4_t0.92.wav` (`91.9s`, hard cutoff) vs Musical-Form's `style_liszt_cfg1.4_t0.92.wav` (`114.2s`, full development + organic `EOS` at token 1,218!).
   - **Debussy (`cfg=1.3`)**: Listen to `outputs/phase2_5_musical_form/style_debussy_cfg1.3_t0.90.wav` (`109.3s`, `3.11/7` polyphony, organic `EOS` at token 1,621!).
2. **New Composer Showcase (Baroque vs Romantic Contrast)**:
   - Compare `outputs/phase2_5_musical_form/style_bach_cfg1.3_t0.90.wav` (`11.12` notes/s, crisp `0.13` pedal/s Baroque counterpoint) against `outputs/phase2_5_musical_form/style_schubert_cfg1.3_t0.90.wav` (`70.5s`, warm `3.70/8` chordal voicing, `PCEnt=3.36`, self-emitted `EOS`).
3. **Matched Prompt Continuations (Stage 1 → Stage 2 → Musical Form)**:
   - Compare `prompt_chopin_berceuse_cfg1.3_t0.85.wav` (`PCEnt`: `3.12 → 2.97 → 3.17`, `528` notes) and `prompt_liszt_sonetto123_cfg1.3_t0.90.wav` (`PCEnt=3.22`, `564` notes, `11.0%` silence, `MaxGap=0.99s`).
