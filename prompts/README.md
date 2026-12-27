# Evaluation Prompt Library (`prompts/`)

Curated, lightweight `.mid` opening motifs for consistent subjective and objective evaluation across checkpoints (style transfer, harmonic development, and musical form).

All prompts in this directory should be clean, short (~5–15s), and sourced from held-out splits or external unseen MIDI files to avoid training memorization.

## Catalog

| File | Original Work | Category | Source | Duration | Tokens | Texture Profile | Best Used To Test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `mozart_rondo_k511_10s.mid` | Wolfgang Amadeus Mozart — *Rondo in A Minor*, K. 511 | Neutral classical motif | MAESTRO v3.0.0 `test` (`idx=170`, 2011) | 9.69s | 185 | 47 notes, `A3–A5` (24 st), polyphony `2.49` (max `5`), 4 pedal events | Cross-style transfer (Classical / Romantic / Impressionist / Modern / Jazz) & large-scale form development |
| `debussy_suite_bergamasque_l75_10s.mid` | Claude Debussy — *Suite bergamasque*, L. 75 (Prélude) | Open chordal / wide-span motif | MAESTRO v3.0.0 `test` (`idx=13`, 2006) | 9.57s | 207 | 55 notes, `F1–Bb5` (53 st), polyphony `3.72` (max `8`), 10 pedal events | Cross-style reinterpretation from a bold wide-register opening & stress-testing repeat/silence resistance |
| `schubert_sonata_d784_8s.mid` | Franz Schubert — *Sonata in A Minor*, D. 784 | Sparse unison / dramatic motif | MAESTRO v3.0.0 `test` (`idx=64`, 2018) | 7.94s | 112 | 22 notes, `A2–E5` (31 st), polyphony `1.86` (max `4`), 18 pedal events | Minimalist thematic development, harmonic completion from a stark opening, & silence/repeat stress testing |

## Usage Example

```bash
uv run python scripts/generate.py \
  --checkpoint checkpoints/large_s2_ctx4096/best_inference.pt \
  --prompt-midi prompts/mozart_rondo_k511_10s.mid \
  --style ravel \
  --length long \
  --max-new-tokens 4090 \
  --temperature 0.95 \
  --top-p 0.95 \
  --dry-multiplier 0.8 \
  --dry-penalty-last-n 4096 \
  --max-consecutive-time-shifts 4 \
  --seed 42 \
  --output outputs/prompt_eval/mozart_to_ravel.mid
```
