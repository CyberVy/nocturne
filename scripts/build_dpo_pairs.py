"""Sample K candidate completions per condition and build a DPO preference-pair dataset."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nocturne.dpo import (
    DPOPreferencePair,
    load_dpo_pairs,
    save_dpo_pairs,
    score_candidate_sequence,
)
from nocturne.generate import (
    GenerationConfig,
    encode_prompt_midi,
    generate_tokens,
    load_checkpoint_for_generation,
    resolve_device,
)


@dataclass(frozen=True)
class _ConditionSpec:
    condition_id: str
    style: str
    prompt_midi: Path | None
    target_duration_sec: float | None
    seed_base: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate K candidate piano completions per conditioning spec, score them "
            "with objective musical & duration/EOS metrics, and export high-margin "
            "(chosen, rejected) DPO preference pairs (.pt + .jsonl manifest)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to SFT PianoTransformer checkpoint (.pt) used to sample candidates.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination .pt archive path (also writes a human-readable sibling .jsonl).",
    )
    parser.add_argument(
        "--merge",
        nargs="+",
        type=Path,
        default=None,
        help="Optional list of sharded .pt pair files to merge into --output (skips generation).",
    )
    parser.add_argument(
        "--styles",
        nargs="+",
        default=["chopin", "liszt", "debussy", "schubert", "bach", "beethoven"],
        help="Composer/style names for from-scratch conditions (use --styles none to skip).",
    )
    parser.add_argument(
        "--prompt-midis",
        nargs="*",
        type=Path,
        default=[],
        help="Optional seed MIDI files for prompt-continuation conditions (style:path or path).",
    )
    parser.add_argument(
        "--prompt-styles",
        nargs="*",
        default=[],
        help="Optional composer styles matching --prompt-midis (defaults to 'uncond').",
    )
    parser.add_argument(
        "--target-durations",
        nargs="+",
        type=float,
        default=[60.0, 90.0, 120.0],
        help="Target durations in seconds per condition (default: 60 90 120).",
    )
    parser.add_argument(
        "--repeats-per-condition",
        type=int,
        default=1,
        help="Number of independent seed groups per (style/prompt, target_duration) (default: 1).",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=4,
        help="Number of candidate completions K sampled per condition (default: 4).",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=1.0,
        help="Minimum score difference (chosen - rejected) required to emit a pair (default: 1.0).",
    )
    parser.add_argument(
        "--max-pairs-per-condition",
        type=int,
        default=1,
        help="Maximum (chosen, rejected) pairs extracted per condition (default: 1).",
    )
    parser.add_argument(
        "--prompt-max-tokens",
        type=int,
        default=256,
        help="Maximum prompt tokens encoded from each --prompt-midis file (default: 256).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1900,
        help="Maximum new tokens per candidate completion (default: 1900).",
    )
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=300,
        help="Minimum new tokens before EOS is allowed (default: 300).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.95,
        help="Sampling temperature for diverse candidate rollouts (default: 0.95).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top-p cutoff (default: 0.95).",
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=1.3,
        help="Classifier-Free Guidance scale (default: 1.3).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.05,
        help="CTRL repetition penalty (default: 1.05).",
    )
    parser.add_argument(
        "--repetition-window",
        type=int,
        default=64,
        help="Repetition penalty window size (default: 64).",
    )
    parser.add_argument(
        "--max-consecutive-time-shifts",
        type=int,
        default=4,
        help="Cap on consecutive TIME_SHIFT tokens (default: 4).",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-indexed shard slice for parallel multi-GPU pair generation (default: 0).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of parallel generation shards (default: 1).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42).")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (default: auto).")
    return parser


def _build_conditions(args: argparse.Namespace) -> list[_ConditionSpec]:
    conditions: list[_ConditionSpec] = []
    seed_cursor = int(args.seed) * 1000
    styles = [s for s in args.styles if s.lower() != "none"]

    for style in styles:
        for dur in args.target_durations:
            for rep in range(args.repeats_per_condition):
                conditions.append(
                    _ConditionSpec(
                        condition_id=f"style_{style}_{int(dur)}s_r{rep}",
                        style=style,
                        prompt_midi=None,
                        target_duration_sec=float(dur) if dur > 0 else None,
                        seed_base=seed_cursor,
                    )
                )
                seed_cursor += 100

    prompt_styles = list(args.prompt_styles)
    for idx, prompt_path in enumerate(args.prompt_midis):
        p_style = prompt_styles[idx] if idx < len(prompt_styles) else "uncond"
        stem = prompt_path.stem[:24]
        for dur in args.target_durations:
            for rep in range(args.repeats_per_condition):
                conditions.append(
                    _ConditionSpec(
                        condition_id=f"prompt_{stem}_{p_style}_{int(dur)}s_r{rep}",
                        style=p_style,
                        prompt_midi=prompt_path,
                        target_duration_sec=float(dur) if dur > 0 else None,
                        seed_base=seed_cursor,
                    )
                )
                seed_cursor += 100
    return conditions


def _merge_pair_files(inputs: list[Path], output_path: Path) -> int:
    merged: list[DPOPreferencePair] = []
    tok_cfg = None
    for path in inputs:
        pairs, cfg = load_dpo_pairs(path)
        if tok_cfg is None:
            tok_cfg = cfg
        elif cfg != tok_cfg:
            raise ValueError(f"TokenizerConfig mismatch when merging {path}")
        merged.extend(pairs)
    assert tok_cfg is not None
    pt_path, jsonl_path = save_dpo_pairs(
        output_path,
        merged,
        tok_cfg,
        metadata={"merged_from": [str(p) for p in inputs], "num_pairs": len(merged)},
    )
    print(f"Merged {len(merged)} pairs from {len(inputs)} shards -> {pt_path} (+ {jsonl_path})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.merge:
        return _merge_pair_files(args.merge, args.output)
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --merge is specified")
    if args.num_candidates < 2:
        parser.error("--num-candidates must be >= 2 to form (chosen, rejected) pairs")
    if not (0 <= args.shard_index < args.num_shards):
        parser.error("--shard-index must be in [0, --num-shards)")

    device = resolve_device(args.device)
    model, tokenizer = load_checkpoint_for_generation(args.checkpoint, device=device)
    prefix_len = 1 + int(tokenizer.has_length_tokens)

    all_conditions = _build_conditions(args)
    conditions = [
        cond for idx, cond in enumerate(all_conditions) if idx % args.num_shards == args.shard_index
    ]
    print(
        f"Building DPO pairs on {device} | shard={args.shard_index + 1}/{args.num_shards} | "
        f"conditions={len(conditions)} (K={args.num_candidates} candidates each, "
        f"min_margin={args.min_margin})",
        flush=True,
    )

    prompt_cache: dict[Path, list[int]] = {}
    pairs: list[DPOPreferencePair] = []
    total_candidates = 0
    start = time.perf_counter()

    for cond_idx, cond in enumerate(conditions, start=1):
        prompt_tokens: list[int] | None = None
        if cond.prompt_midi is not None:
            if cond.prompt_midi not in prompt_cache:
                max_prompt_body = max(1, model.config.max_seq_len - prefix_len)
                prompt_cache[cond.prompt_midi] = encode_prompt_midi(
                    cond.prompt_midi,
                    tokenizer,
                    max_tokens=min(args.prompt_max_tokens, max_prompt_body),
                )
            prompt_tokens = prompt_cache[cond.prompt_midi]
        prompt_len = (len(prompt_tokens) + prefix_len) if prompt_tokens is not None else prefix_len + 1

        cond_length = (
            tokenizer.token_to_name(
                tokenizer.duration_ms_to_length_token(cond.target_duration_sec * 1000.0)
            )
            if (tokenizer.has_length_tokens and cond.target_duration_sec is not None)
            else None
        )
        scored: list[tuple[Any, list[int]]] = []
        for cand_idx in range(args.num_candidates):
            gcfg = GenerationConfig(
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                repetition_window=args.repetition_window,
                max_consecutive_time_shifts=args.max_consecutive_time_shifts,
                style=cond.style,
                length=cond_length,
                target_duration_sec=cond.target_duration_sec,
                cfg_scale=args.cfg_scale,
                use_cache=True,
                seed=cond.seed_base + cand_idx,
                allow_eos=True,
                eos_token_id=tokenizer.eos_id,
                pad_token_id=tokenizer.pad_id,
            )
            seq = generate_tokens(
                model,
                prompt_tokens=prompt_tokens,
                config=gcfg,
                num_samples=1,
                device=device,
                tokenizer=tokenizer,
            )[0]
            score = score_candidate_sequence(
                seq,
                tokenizer,
                target_duration_sec=cond.target_duration_sec,
            )
            scored.append((score, seq))
            total_candidates += 1

        scored.sort(key=lambda item: item[0].total, reverse=True)
        emitted = 0
        for pair_offset in range(min(args.max_pairs_per_condition, len(scored) // 2)):
            best_score, best_seq = scored[pair_offset]
            worst_score, worst_seq = scored[-(pair_offset + 1)]
            margin = round(best_score.total - worst_score.total, 4)
            if margin < args.min_margin:
                break
            pairs.append(
                DPOPreferencePair(
                    pair_id=f"{cond.condition_id}_p{pair_offset}",
                    style=tokenizer.composer_to_style_name(cond.style),
                    prompt_midi=str(cond.prompt_midi) if cond.prompt_midi is not None else None,
                    target_duration_sec=cond.target_duration_sec,
                    prompt_len=prompt_len,
                    chosen_tokens=best_seq,
                    rejected_tokens=worst_seq,
                    chosen_score=best_score.total,
                    rejected_score=worst_score.total,
                    score_margin=margin,
                    chosen_meta=best_score.to_dict(),
                    rejected_meta=worst_score.to_dict(),
                )
            )
            emitted += 1

        elapsed = time.perf_counter() - start
        top_s, bot_s = scored[0][0], scored[-1][0]
        print(
            f"  [{cond_idx:3d}/{len(conditions)}] {cond.condition_id:38s} | "
            f"best={top_s.total:+.2f}({top_s.duration_sec:.1f}s,{'EOS' if top_s.ended_with_eos else 'CUT'}) "
            f"worst={bot_s.total:+.2f}({bot_s.duration_sec:.1f}s,{'EOS' if bot_s.ended_with_eos else 'CUT'}) | "
            f"margin={top_s.total - bot_s.total:+.2f} -> +{emitted} pair(s) (total={len(pairs)}, {elapsed:.0f}s)",
            flush=True,
        )

    pt_path, jsonl_path = save_dpo_pairs(
        args.output,
        pairs,
        tokenizer.config,
        metadata={
            "checkpoint": str(args.checkpoint),
            "total_candidates": total_candidates,
            "num_pairs": len(pairs),
            "min_margin": args.min_margin,
        },
    )
    print(
        f"Done! Sampled {total_candidates} candidates -> saved {len(pairs)} pairs to "
        f"{pt_path} (+ {jsonl_path}) in {time.perf_counter() - start:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
