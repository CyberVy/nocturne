"""Generate solo piano MIDI files from a trained PianoTransformer checkpoint."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from nocturne.generate import (
    GenerationConfig,
    compute_sequence_duration_sec,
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
        return [
            output.with_name(f"{output.stem}_{idx:03d}{output.suffix}")
            for idx in range(num_samples)
        ]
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
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="CTRL repetition penalty (>= 1.0; 1.0 disables; default: 1.0).",
    )
    parser.add_argument(
        "--repetition-window",
        type=int,
        default=64,
        help="Number of recent tokens inspected by --repetition-penalty (default: 64).",
    )
    parser.add_argument(
        "--dry-multiplier",
        type=float,
        default=0.0,
        help="Sequence-level DRY anti-loop multiplier (>= 0.0; 0.0 disables; default: 0.0).",
    )
    parser.add_argument(
        "--dry-base",
        type=float,
        default=1.75,
        help="Exponential base for DRY penalty growth (>= 1.0; default: 1.75).",
    )
    parser.add_argument(
        "--dry-allowed-length",
        type=int,
        default=8,
        help=(
            "Allowed repeated suffix length (raw tokens or NOTE_ON pitches) before "
            "DRY penalizes (default: 8)."
        ),
    )
    parser.add_argument(
        "--dry-penalty-last-n",
        type=int,
        default=2048,
        help="Number of recent tokens inspected by DRY anti-loop sampling (default: 2048).",
    )
    parser.add_argument(
        "--max-consecutive-time-shifts",
        type=int,
        default=None,
        help="Optional cap on consecutive TIME_SHIFT tokens (e.g., 4 caps silence at <=4s).",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="uncond",
        help=(
            "Composer/style conditioning prefix (e.g. 'uncond', 'chopin', 'liszt', "
            "'debussy', 'rachmaninoff', 'beethoven', 'bach', 'schubert', 'schumann', "
            "'mozart', 'other', or a full MAESTRO composer name; default: uncond)."
        ),
    )
    parser.add_argument(
        "--section",
        type=str,
        default=None,
        help=(
            "Musical-form section prefix (unspec, opening, development, recap, ending). "
            "Defaults to an automatic musical arc when --auto-ending is set, else unspec."
        ),
    )
    parser.add_argument(
        "--length",
        type=str,
        default=None,
        help=(
            "Static global piece-length conditioning prefix (unspec, short <3m, "
            "medium 3-6m, long 6-10m, epic >=10m). Requires a checkpoint trained with "
            "LENGTH_* tokens."
        ),
    )
    parser.add_argument(
        "--auto-ending",
        action="store_true",
        help=(
            "Transition the section prefix to SECTION_ENDING near --target-ending-ratio "
            "so generated pieces conclude naturally with a cadence and EOS."
        ),
    )
    parser.add_argument(
        "--target-ending-ratio",
        type=float,
        default=0.80,
        help=(
            "Fraction of --max-new-tokens (or --target-duration-sec when set) at which "
            "section conditioning switches to SECTION_ENDING (default: 0.80)."
        ),
    )
    parser.add_argument(
        "--target-duration-sec",
        type=float,
        default=None,
        help=(
            "Target total musical duration in seconds. Tracks actual elapsed TIME_SHIFT "
            "milliseconds (including any --prompt-midi) and drives section transitions "
            "from elapsed_sec / target_duration_sec."
        ),
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=1.0,
        help="Classifier-Free Guidance scale (>= 1.0; 1.0 disables CFG; default: 1.0).",
    )
    parser.add_argument(
        "--cfg-max-tokens",
        type=int,
        default=None,
        help=(
            "Optional number of initial generated steps over which --cfg-scale linearly "
            "decays to 1.0 (dropping the uncond branch thereafter to avoid long-sequence "
            "CFG repetition loops and speed up decoding)."
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental KV cache (full-window forward pass; for debugging/benchmarking).",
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

    prefix_len = 1 + int(tokenizer.has_section_tokens) + int(tokenizer.has_length_tokens)
    prompt_tokens: list[int] | None = None
    if args.prompt_midi is not None:
        if args.prompt_max_tokens is not None and args.prompt_max_tokens < 1:
            raise ValueError(f"prompt_max_tokens must be >= 1, got {args.prompt_max_tokens}")
        max_prompt_body = max(1, model.config.max_seq_len - prefix_len)
        effective_max_tokens = (
            min(args.prompt_max_tokens, max_prompt_body)
            if args.prompt_max_tokens is not None
            else max_prompt_body
        )
        prompt_tokens = encode_prompt_midi(
            args.prompt_midi,
            tokenizer,
            max_tokens=effective_max_tokens,
        )

    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        dry_multiplier=args.dry_multiplier,
        dry_base=args.dry_base,
        dry_allowed_length=args.dry_allowed_length,
        dry_penalty_last_n=args.dry_penalty_last_n,
        max_consecutive_time_shifts=args.max_consecutive_time_shifts,
        style=args.style,
        section=args.section,
        length=args.length,
        auto_ending=args.auto_ending,
        target_ending_ratio=args.target_ending_ratio,
        target_duration_sec=args.target_duration_sec,
        cfg_scale=args.cfg_scale,
        cfg_max_tokens=args.cfg_max_tokens,
        use_cache=not args.no_cache,
        seed=args.seed,
        allow_eos=not args.no_eos,
        eos_token_id=tokenizer.eos_id,
        pad_token_id=tokenizer.pad_id,
    )

    output_paths = resolve_output_paths(args.output, args.num_samples)
    resolved_style = tokenizer.composer_to_style_name(config.style)
    effective_auto_ending = config.auto_ending or (
        tokenizer.has_section_tokens and config.target_duration_sec is not None
    )
    section_desc = ""
    if tokenizer.has_section_tokens:
        if config.section is None and effective_auto_ending:
            section_desc = f", section=AUTO_ARC->ENDING@{config.target_ending_ratio:.2f}"
        else:
            sec_name = tokenizer.section_to_name(config.section or "unspec")
            ending_note = (
                f"->ENDING@{config.target_ending_ratio:.2f}" if effective_auto_ending else ""
            )
            section_desc = f", section={sec_name}{ending_note}"
    if config.target_duration_sec is not None:
        cd_note = "+countdown" if tokenizer.has_countdown_tokens else ""
        section_desc += f", target_duration_sec={config.target_duration_sec:.1f}{cd_note}"
    if tokenizer.has_length_tokens:
        len_name = tokenizer.length_to_name(config.length)
        section_desc += f", length={len_name}"

    cfg_desc = (
        f"cfg_scale={config.cfg_scale}->{1.0}@{config.cfg_max_tokens}"
        if (config.cfg_scale > 1.0 and config.cfg_max_tokens is not None)
        else f"cfg_scale={config.cfg_scale}"
    )

    dry_desc = (
        f", dry={config.dry_multiplier}@{config.dry_base}^{config.dry_allowed_length}"
        f"/{config.dry_penalty_last_n}"
        if config.dry_multiplier > 0.0
        else ""
    )

    prompt_len = (len(prompt_tokens) + prefix_len) if prompt_tokens is not None else prefix_len + 1
    prompt_desc = (
        f"prompt={args.prompt_midi} ({prompt_len} tokens)"
        if prompt_tokens is not None
        else f"from-scratch ({resolved_style}+BOS)"
    )
    print(
        f"Generating {args.num_samples} sample(s) on {device} | {prompt_desc} | "
        f"style={resolved_style}{section_desc}, {cfg_desc}, "
        f"max_new_tokens={config.max_new_tokens}, temp={config.temperature}, "
        f"top_k={config.top_k}, top_p={config.top_p}, "
        f"rep_penalty={config.repetition_penalty}{dry_desc}, "
        f"max_ts={config.max_consecutive_time_shifts}, "
        f"use_cache={config.use_cache}, seed={config.seed}",
        flush=True,
    )

    start = time.perf_counter()
    sequences = generate_tokens(
        model,
        prompt_tokens=prompt_tokens,
        config=config,
        num_samples=args.num_samples,
        device=device,
        tokenizer=tokenizer,
    )
    elapsed = time.perf_counter() - start

    for idx, (tokens, dest) in enumerate(zip(sequences, output_paths)):
        saved_path = tokenizer.decode_to_file(tokens, dest)
        stop_reason = "EOS" if (tokens and tokens[-1] == tokenizer.eos_id) else "cutoff"
        dur_sec = compute_sequence_duration_sec(tokens, tokenizer)
        cd_count = sum(1 for tok in tokens if tokenizer.is_countdown_token(tok))
        cd_desc = f", cd={cd_count}" if cd_count > 0 else ""
        print(
            f"  [{idx + 1}/{len(sequences)}] {len(tokens)} tokens, {dur_sec:.1f}s{cd_desc} "
            f"({stop_reason}) -> {saved_path}",
            flush=True,
        )

    total_new_tokens = sum(max(0, len(tokens) - prompt_len) for tokens in sequences)
    tok_per_sec = total_new_tokens / elapsed if elapsed > 0.0 else 0.0
    print(f"Done in {elapsed:.2f}s ({tok_per_sec:.1f} tok/s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
