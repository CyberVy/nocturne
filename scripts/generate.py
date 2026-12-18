"""Generate solo piano MIDI files from a trained PianoTransformer checkpoint."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from nocturne.generate import (
    GenerationConfig,
    encode_prompt_midi,
    generate_tokens,
    load_checkpoint_for_generation,
    resolve_device,
)


def resolve_output_paths(output: Path, num_samples: int) -> list[Path]:
    """Resolve output .mid file path(s) from a file path or target directory."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if output.suffix.lower() in {".mid", ".midi"}:
        if num_samples == 1:
            return [output]
        return [output.with_name(f"{output.stem}_{idx:03d}{output.suffix}") for idx in range(num_samples)]
    return [output / f"sample_{idx:03d}.mid" for idx in range(num_samples)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Autoregressively sample solo piano MIDI files from a PianoTransformer checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a PianoTransformer checkpoint (.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/generated.mid"),
        help="Output .mid file path or directory (default: outputs/generated.mid).",
    )
    parser.add_argument(
        "--prompt-midi",
        type=Path,
        default=None,
        help="Optional seed MIDI file to continue from.",
    )
    parser.add_argument(
        "--prompt-max-tokens",
        type=int,
        default=None,
        help="Optional maximum number of prompt tokens to keep from --prompt-midi.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum number of new tokens to generate per sample (default: 512).",
    )
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=0,
        help="Minimum new tokens before EOS is permitted (default: 0).",
    )
    parser.add_argument(
        "--no-eos",
        action="store_true",
        help="Suppress EOS so generation always runs for --max-new-tokens steps.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (0.0 for greedy decoding; default: 1.0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional top-k filtering cutoff.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional nucleus (top-p) cumulative probability threshold in (0, 1].",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of MIDI samples to generate (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for deterministic generation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cpu, cuda, or mps (default: auto).",
    )
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    model, tokenizer = load_checkpoint_for_generation(args.checkpoint, device=device)

    prompt_tokens: list[int] | None = None
    if args.prompt_midi is not None:
        prompt_tokens = encode_prompt_midi(
            args.prompt_midi,
            tokenizer,
            max_tokens=args.prompt_max_tokens,
        )

    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        allow_eos=not args.no_eos,
        eos_token_id=tokenizer.eos_id,
        pad_token_id=tokenizer.pad_id,
    )

    output_paths = resolve_output_paths(args.output, args.num_samples)
    prompt_desc = (
        f"prompt={args.prompt_midi} ({len(prompt_tokens)} tokens)"
        if prompt_tokens is not None
        else "unconditional (BOS)"
    )
    print(
        f"Generating {args.num_samples} sample(s) on {device} | {prompt_desc} | "
        f"max_new_tokens={config.max_new_tokens}, temp={config.temperature}, "
        f"top_k={config.top_k}, top_p={config.top_p}, seed={config.seed}",
        flush=True,
    )

    start = time.perf_counter()
    sequences = generate_tokens(
        model,
        prompt_tokens=prompt_tokens,
        config=config,
        num_samples=args.num_samples,
        device=device,
    )
    elapsed = time.perf_counter() - start

    for idx, (tokens, dest) in enumerate(zip(sequences, output_paths)):
        saved_path = tokenizer.decode_to_file(tokens, dest)
        print(f"  [{idx + 1}/{len(sequences)}] {len(tokens)} tokens -> {saved_path}", flush=True)

    print(f"Done in {elapsed:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
