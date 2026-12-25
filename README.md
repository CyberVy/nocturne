# Nocturne

Autoregressive solo-piano MIDI generation model implemented in pure PyTorch.

- **Pretrained Weights**: [huggingface.co/eramth/nocturne](https://huggingface.co/eramth/nocturne)
- **Tokenized Corpus**: [huggingface.co/eramth/nocturne-dataset](https://huggingface.co/eramth/nocturne-dataset)

## Overview

### Model (`PianoTransformer`)

Pre-Norm decoder-only Transformer with RoPE, RMSNorm, SwiGLU, PyTorch SDPA, tied input/output embeddings, gradient checkpointing, native PyTorch DDP, and incremental KV caching.

| Preset | Layers | Heads | `d_model` | `d_ff` | Context | Params |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 6 | 6 | 384 | 1024 | 2048 | ~10.7M |
| `base` | 6 | 8 | 512 | 1408 | 2048 | ~19.4M |
| `medium` | 9 | 8 | 512 | 1408 | 2048 | ~29.1M |
| `large` | 12 | 8 | 512 | 1408 | 2048 | ~38.7M |

### Tokenizer (`v3`, 262 tokens)

| Group | Count | IDs | Notes |
| --- | ---: | --- | --- |
| Special | 3 | `0..2` | `PAD`, `BOS`, `EOS` |
| Style / Composer | 81 | `3..83` | `STYLE_UNCOND` + Top-80 canonical piano composers (with transliteration normalization) |
| `NOTE_ON` | 88 | `84..171` | Piano pitches `A0..C8` (MIDI `21..108`) |
| `DURATION` | 32 | `172..203` | Log-spaced 10ms-grid bins (`20ms..4000ms`) |
| `VELOCITY` | 16 | `204..219` | Evenly spaced centers across MIDI velocity `16..112` |
| `TIME_SHIFT` | 35 | `220..254` | Piecewise 10ms-grid bins (`10ms..2000ms`) |
| `PEDAL` | 2 | `255..256` | Sustain pedal (`CC64`) `OFF` / `ON` |
| `LENGTH_*` | 5 | `257..261` | Optional static duration bucket (`UNSPEC`, `SHORT <3m`, `MEDIUM 3-6m`, `LONG 6-10m`, `EPIC >=10m`) |

### Released Checkpoint (`large-s1-ctx2048`)

- **Corpus**: 31,688 deduplicated, quality-filtered solo-piano training pieces combined from MAESTRO v3, ATEPP 1.1/1.2, and Aria-MIDI v1 unique (leak-free MAESTRO validation/test splits).
- **Training**: `large` (38.7M params), `ctx=2048`, 15,000 steps (~1.97B tokens) on 2x Tesla T4 DDP.
- **Validation**: `val_loss = 1.8422` (`val_ppl = 6.31` on 1.54M validation tokens).
- **Eval Suite (12 samples, step 15k)**: `0%` repetition collapse, `0%` silence loops, mean pitch-class entropy `3.07`, mean polyphony `3.88`, mean pitch range `53.7` semitones.

## Installation

Requires Python >= 3.10.

```bash
uv sync
# or
pip install -e .
```

Optional system tools for audio rendering (`scripts/render.py`): `fluidsynth` and `ffmpeg` (for `--mp3`).

## Quick Start

### 1. Download Pretrained Weights

```bash
python3 scripts/hf_sync.py pull-ckpt \
  --repo eramth/nocturne \
  --path-in-repo large-s1-ctx2048 \
  --run-dir checkpoints/v3_large_s1_ctx2048
```

Pass `--include-latest` if you also want the full optimizer/resume checkpoint (`latest.pt`).

### 2. Generate Piano MIDI

Composer-conditioned generation with prefix-decaying CFG:

```bash
python3 scripts/generate.py \
  --checkpoint checkpoints/v3_large_s1_ctx2048/best_inference.pt \
  --style chopin \
  --length medium \
  --max-new-tokens 2040 \
  --temperature 0.92 \
  --top-p 0.95 \
  --repetition-penalty 1.05 \
  --cfg-scale 1.3 \
  --cfg-max-tokens 256 \
  --max-consecutive-time-shifts 4 \
  --output outputs/chopin_sample.mid
```

Useful sampling flags:
- `--style <name>`: `uncond` or any of the 80 supported composers (e.g. `bach`, `beethoven`, `chopin`, `debussy`, `liszt`, `rachmaninoff`, `ravel`, `prokofiev`, `shostakovich`, `yoshimatsu`).
- `--prompt-midi seed.mid`: continue from a seed MIDI motif (optionally trim with `--prompt-max-tokens`).
- `--dry-multiplier 0.8`: enable sequence-level DRY anti-loop sampling (`--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`).
- `--target-duration-sec 180`: stop once elapsed musical time reaches the target duration.
- `--num-samples 4 --seed 42`: generate multiple reproducible samples.

### 3. Render Audio Preview

Download the open-license Salamander Grand Piano SoundFont once and render `.mid` to `.wav` or `.mp3`:

```bash
python3 scripts/render.py --download-soundfont
python3 scripts/render.py outputs/chopin_sample.mid --mp3
```

You can also pass a directory to batch-render all MIDI files inside it, or override the SoundFont via `--soundfont` / `NOCTURNE_SOUNDFONT`.

## Data & Local Training

### Prepare Dataset

Option A — pull pre-tokenized `v3` shards directly from Hugging Face:

```bash
python3 scripts/hf_sync.py pull-data \
  --repo eramth/nocturne-dataset \
  --local-dir data/tokens_v3_multi
```

Option B — download raw corpora (MAESTRO v3 + ATEPP + Aria-MIDI) and tokenize locally:

```bash
python3 scripts/download_corpora.py --raw-dir data/raw
python3 scripts/prepare_corpus.py \
  --maestro-dir data/raw/maestro/maestro-v3.0.0 \
  --atepp-dir data/raw/atepp \
  --aria-dir data/raw/aria \
  --output-dir data/tokens_v3_multi
```

### Train

Single GPU:

```bash
python3 scripts/train.py \
  --token-dir data/tokens_v3_multi \
  --output-dir checkpoints/v3_large_s1_ctx2048 \
  --preset large \
  --context-length 2048 \
  --random-crop --bos-sample-prob 0.15 --eos-sample-prob 0.15 \
  --batch-size 8 --grad-accum-steps 4 --max-steps 15000 \
  --lr 4e-4 --min-lr 3e-5 --warmup-steps 500
```

Multi-GPU DDP (e.g. 2 GPUs):

```bash
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --token-dir data/tokens_v3_multi \
  --output-dir checkpoints/v3_large_s1_ctx2048 \
  --preset large \
  --context-length 2048 \
  --random-crop --bos-sample-prob 0.15 --eos-sample-prob 0.15 \
  --batch-size 8 --grad-accum-steps 4 --max-steps 15000 \
  --lr 4e-4 --min-lr 3e-5 --warmup-steps 500
```

Resume or warm-start:
- `--resume checkpoints/.../latest.pt`: exact state resume (model, optimizer, scaler, step).
- `--init-from checkpoints/.../best_inference.pt`: load weights only with fresh optimizer and step 0 (useful for context extension with `--context-length 4096 --rope-theta 50000 --gradient-checkpointing`).

### Evaluate & DPO Alignment

Run the 12-sample generation + symbolic quality metrics suite:

```bash
python3 scripts/eval_suite.py \
  --checkpoint checkpoints/v3_large_s1_ctx2048/best_inference.pt \
  --output-dir outputs/eval_s1_step15000 \
  --max-new-tokens 2040 \
  --render-mp3
```

Build preference pairs and run pure-PyTorch DPO fine-tuning:

```bash
python3 scripts/build_dpo_pairs.py \
  --checkpoint checkpoints/v3_large_s1_ctx2048/best_inference.pt \
  --output data/dpo_pairs/pairs.pt

python3 scripts/train_dpo.py \
  --init-from checkpoints/v3_large_s1_ctx2048/best_inference.pt \
  --pairs data/dpo_pairs/pairs.pt \
  --output-dir checkpoints/v3_dpo
```

## Remote GPU Workflow (`rexec`)

For ephemeral remote GPU instances (Kaggle / Colab / cloud VMs) controlled via `rexec`, `scripts/remote_run.py` and `scripts/remote_sync.py` automate code sync, HF dataset/checkpoint transfers, detached multi-GPU training, backup watching, and remote sampling/rendering.

Verify connectivity first:

```bash
rexec status
```

### Sync Code & Launch Detached Training

Pulls tokenized shards and any existing `latest.pt` directly from Hugging Face onto the GPU host, auto-detects visible GPUs for `torchrun` DDP, and pushes checkpoints back to HF when finished:

```bash
python3 scripts/remote_run.py launch \
  --train \
  --token-dir data/tokens_v3_multi \
  --run-dir checkpoints/v3_large_s1_ctx2048 \
  --preset large --context-length 2048 \
  --batch-size 8 --grad-accum-steps 4 --max-steps 15000 \
  --lr 4e-4 --min-lr 3e-5 --warmup-steps 500 \
  --hf-data-repo eramth/nocturne-dataset \
  --hf-model-repo eramth/nocturne \
  --hf-ckpt-subpath large-s1-ctx2048 \
  --hf-push-after
```

Add `--prepare` to build shards from raw corpora on the remote host instead of pulling from HF.

Monitor detached tasks with `rexec`:

```bash
rexec task list
rexec task logs -f <task_id>
rexec task status <task_id>
```

### Watch & Back Up Checkpoints

Continuously watch a running remote job and sync whenever `latest.pt` or `best_inference.pt` updates (either directly via `rexec pull`, or routed through Hugging Face with `--hf-repo`):

```bash
python3 scripts/remote_sync.py \
  --run-dir checkpoints/v3_large_s1_ctx2048 \
  --task-id <task_id> \
  --include-latest --watch --on-ckpt-change \
  --hf-repo eramth/nocturne --hf-subpath large-s1-ctx2048
```

### Remote Sampling, Audio Setup & Evaluation

Install FluidSynth, ffmpeg, and Salamander Grand SF2 on the remote host once:

```bash
python3 scripts/remote_run.py setup-audio
```

Generate composer sample(s) on the remote host, render Salamander MP3s, and pull them back locally:

```bash
python3 scripts/remote_run.py sample \
  --checkpoint checkpoints/v3_large_s1_ctx2048/best_inference.pt \
  --output-dir outputs/sample_chopin \
  --style chopin,debussy,rachmaninoff \
  --length medium --num-samples 1
```

Pass `--device cpu` to sample without interfering with an active GPU training job.

Run the full multi-GPU evaluation suite + MP3 rendering remotely and pull results:

```bash
python3 scripts/remote_run.py eval \
  --checkpoint checkpoints/v3_large_s1_ctx2048/best_inference.pt \
  --output-dir outputs/eval_s1_step15000
```

Direct remote Hugging Face transfers (`scripts/remote_run.py`):
- `hf-pull-data` / `hf-push-data` — pull or push token shards directly on the GPU host.
- `hf-pull-ckpt` / `hf-push-ckpt` — pull or push run checkpoints directly on the GPU host.
- `sync` / `pull-tokens` / `push-tokens` / `push-ckpt` — direct `rexec` transfers between local and remote.

Override the remote workspace directory via `--remote-dir` or `NOCTURNE_REMOTE_DIR` (defaults to `<remote pwd>/nocturne`).

## Repository Layout

- `nocturne/`: Core package (`tokenizer.py`, `model.py`, `train.py`, `generate.py`, `dpo.py`, `metrics.py`, `render.py`, `data/`).
- `scripts/`: CLI entry points for corpus download/prep, training, generation, rendering, evaluation, DPO, HF Hub sync, and `rexec` orchestration.
- `e2e/`: CPU-runnable end-to-end tests (`pytest`).

## Tests

```bash
pytest
```
