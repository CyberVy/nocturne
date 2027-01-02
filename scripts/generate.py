"""Generate solo piano MIDI files from a trained PianoTransformer checkpoint."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from nocturne.generate import (
    INFERENCE_PRECISIONS,
    GenerationConfig,
    compute_sequence_duration_sec,
    encode_prompt_midi,
    generate_tokens,
    load_checkpoint_for_generation,
    parse_style_schedule,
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
        help="Optional cap on consecutive TIME_SHIFT tokens (e.g., 2 caps silence at <=4s, 4 at <=8s).",
    )
    parser.add_argument(
        "--max-silence-sec",
        type=float,
        default=None,
        help=(
            "Optional cap on true acoustic silence (seconds after the last sounding note ends) "
            "before blocking TIME_SHIFT/PEDAL tokens (e.g., 6.0)."
        ),
    )
    parser.add_argument(
        "--max-silent-pedals",
        type=int,
        default=None,
        help=(
            "Optional cap on sustain pedal events without an intervening NOTE_ON (e.g., 2); "
            "also suppresses redundant same-state pedal tokens."
        ),
    )
    parser.add_argument(
        "--style",
        type=str,
        default="uncond",
        help=(
            "Composer/style conditioning specification: a single style (e.g. 'chopin', "
            "'uncond', or full composer name/transliteration), a static multi-style blend "
            "(e.g. 'ravel:0.5,chopin:0.5' or 'ravel,chopin,debussy'), or a time-varying "
            "keyframe curve in real musical seconds (e.g. "
            "'0s=chopin:0.9,debussy:0.1; 90s=chopin:0.1,debussy:0.9; "
            "180s=chopin:0.9,debussy:0.1'). Default: uncond."
        ),
    )
    parser.add_argument(
        "--style-curve",
        type=str,
        default=None,
        help=(
            "Optional preset morphing curve or interpolation mode for multi-style --style: "
            "'constant' (default), 'arch[:<sec>s][:<interp>]' (2-style A->B->A'), "
            "'fade[:<sec>s][:<interp>]' (2-style A->B), 'cycle[:<sec>s][:<interp>]' "
            "(N-style A->B->...->A), or an interpolation name ('cosine', 'linear', 'step') "
            "when using custom keyframes."
        ),
    )
    parser.add_argument(
        "--style-blend",
        choices=("poe", "moe"),
        default="poe",
        help=(
            "Multi-style logit blending algorithm: 'poe' (log-probability geometric mean, "
            "default) or 'moe' (probability arithmetic mixture)."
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
        "--pace",
        type=str,
        default=None,
        help=(
            "Optional musical pace profile conditioning (unspec, slow, moderate, fast). "
            "Requires a checkpoint trained with profile tokens."
        ),
    )
    parser.add_argument(
        "--texture",
        type=str,
        default=None,
        help=(
            "Optional musical texture profile conditioning (unspec, linear, balanced, "
            "chordal). Requires a checkpoint trained with profile tokens."
        ),
    )
    parser.add_argument(
        "--voicing",
        type=str,
        default=None,
        help=(
            "Optional musical voicing profile conditioning (unspec, blended, balanced, "
            "cantabile). Requires a checkpoint trained with profile tokens."
        ),
    )
    parser.add_argument(
        "--dynamics",
        type=str,
        default=None,
        help=(
            "Optional musical dynamics profile conditioning (unspec, soft, moderate, "
            "bold). Requires a checkpoint trained with profile tokens."
        ),
    )
    parser.add_argument(
        "--harmony",
        type=str,
        default=None,
        help=(
            "Optional musical harmony profile conditioning (unspec, diatonic, colorful, "
            "chromatic). Requires a checkpoint trained with profile tokens."
        ),
    )
    parser.add_argument(
        "--energy",
        type=str,
        default=None,
        help=(
            "Optional musical energy-arc profile conditioning (unspec, steady, arch, "
            "valley, rise, fade). Requires a checkpoint trained with profile tokens."
        ),
    )
    parser.add_argument(
        "--target-duration-sec",
        type=float,
        default=None,
        help=(
            "Optional target total musical duration in seconds. Tracks actual elapsed "
            "TIME_SHIFT milliseconds (including any --prompt-midi), infers --length "
            "when unset, and stops generation once target duration is reached."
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
    parser.add_argument(
        "--precision",
        choices=INFERENCE_PRECISIONS,
        default="auto",
        help=(
            "Inference precision: auto (bf16/fp16 on CUDA, fp16 on MPS, fp32 on CPU), "
            "fp32, fp16, or bf16 (default: auto)."
        ),
    )
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    model, tokenizer = load_checkpoint_for_generation(
        args.checkpoint,
        device=device,
        precision=args.precision,
    )

    prefix_len = tokenizer.prefix_length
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
        max_silence_sec=args.max_silence_sec,
        max_silent_pedals=args.max_silent_pedals,
        style=args.style,
        style_curve=args.style_curve,
        style_blend=args.style_blend,
        length=args.length,
        pace=args.pace,
        texture=args.texture,
        voicing=args.voicing,
        dynamics=args.dynamics,
        harmony=args.harmony,
        energy=args.energy,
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
    style_schedule = parse_style_schedule(
        config.style,
        tokenizer,
        style_curve=config.style_curve,
        style_blend=config.style_blend,
        target_duration_sec=config.target_duration_sec,
    )
    resolved_style = style_schedule.describe()
    cond_desc = ""
    if tokenizer.has_length_tokens:
        if config.length is not None:
            len_name = tokenizer.length_to_name(config.length)
        elif config.target_duration_sec is not None:
            len_name = tokenizer.token_to_name(
                tokenizer.duration_ms_to_length_token(config.target_duration_sec * 1000.0)
            )
        else:
            len_name = tokenizer.length_to_name(None)
        cond_desc += f", length={len_name}"
    profile_values = config.profile_values()
    specified_profiles = {g: v for g, v in profile_values.items() if v is not None}
    if tokenizer.has_profile_tokens:
        resolved_profile_ids = tokenizer.profiles_to_tokens(profile_values)
        unspec_profile_ids = tokenizer.profile_unspec_tokens()
        active_profile_names = [
            tokenizer.token_to_name(tok_id)
            for tok_id, unspec_id in zip(resolved_profile_ids, unspec_profile_ids)
            if tok_id != unspec_id
        ]
        profile_summary = ",".join(active_profile_names) if active_profile_names else "unspec"
        cond_desc += f", profile={profile_summary}"
    elif specified_profiles:
        flags = ", ".join(f"--{group}" for group in specified_profiles)
        raise ValueError(
            "Checkpoint tokenizer does not include musical profile tokens; "
            f"cannot use profile conditioning ({flags})"
        )
    if config.target_duration_sec is not None:
        cond_desc += f", target_duration_sec={config.target_duration_sec:.1f}"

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

    silence_desc = ""
    if config.max_silence_sec is not None:
        silence_desc += f", max_silence={config.max_silence_sec:g}s"
    if config.max_silent_pedals is not None:
        silence_desc += f", max_silent_pedals={config.max_silent_pedals}"

    prompt_len = (len(prompt_tokens) + prefix_len) if prompt_tokens is not None else prefix_len + 1
    prompt_desc = (
        f"prompt={args.prompt_midi} ({prompt_len} tokens)"
        if prompt_tokens is not None
        else f"from-scratch ({resolved_style}+BOS)"
    )
    precision_label = str(next(model.parameters()).dtype).replace("torch.", "")
    print(
        f"Generating {args.num_samples} sample(s) on {device} ({precision_label}) | "
        f"{prompt_desc} | "
        f"style={resolved_style}{cond_desc}, {cfg_desc}, "
        f"max_new_tokens={config.max_new_tokens}, temp={config.temperature}, "
        f"top_k={config.top_k}, top_p={config.top_p}, "
        f"rep_penalty={config.repetition_penalty}{dry_desc}, "
        f"max_ts={config.max_consecutive_time_shifts}{silence_desc}, "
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
        style_schedule=style_schedule,
    )
    elapsed = time.perf_counter() - start

    for idx, (tokens, dest) in enumerate(zip(sequences, output_paths)):
        saved_path = tokenizer.decode_to_file(tokens, dest)
        stop_reason = "EOS" if (tokens and tokens[-1] == tokenizer.eos_id) else "cutoff"
        dur_sec = compute_sequence_duration_sec(tokens, tokenizer)
        print(
            f"  [{idx + 1}/{len(sequences)}] {len(tokens)} tokens, {dur_sec:.1f}s "
            f"({stop_reason}) -> {saved_path}",
            flush=True,
        )

    total_new_tokens = sum(max(0, len(tokens) - prompt_len) for tokens in sequences)
    tok_per_sec = total_new_tokens / elapsed if elapsed > 0.0 else 0.0
    print(f"Done in {elapsed:.2f}s ({tok_per_sec:.1f} tok/s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
