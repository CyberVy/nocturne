# Nocturne

Personalized Classical & Romantic solo piano MIDI generation built to learn modern Deep Learning from first principles and express personal aesthetics through model training.

## Roadmap

- **Phase 1 (Foundation)**: Remote GPU workflow (`rexec`), MAESTRO dataset & MIDI tokenization, minimal PyTorch Decoder-only Piano Transformer trained from scratch, and FluidSynth preview rendering.
- **Phase 2 (Adaptation & Control)**: Larger/pretrained symbolic piano backbones, LoRA fine-tuning, and motif-conditioned continuation.
- **Phase 3 (Aesthetic RL)**: Pairwise preference collection, DPO alignment, and hybrid rule + aesthetic reward GRPO.

## Workflow

Manage heavy multi-phase tasks via the local plan CLI:

```bash
npm run plan -- list
```
