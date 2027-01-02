"""CLI entry point for PianoTransformer mixed-precision training and resume."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from nocturne.data.dataset import load_dataset_metadata
from nocturne.model import MODEL_PRESETS, ModelConfig
from nocturne.tokenizer import PianoTokenizer
from nocturne.train import TrainConfig, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, resume, or warm-start PianoTransformer on tokenized uint16 shards."
    )
    parser.add_argument(
        "--token-dir",
        type=Path,
        default=Path("data/tokens"),
        help="Directory containing tokenized uint16 shards and metadata.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/nocturne"),
        help="Directory for latest.pt, best.pt, best_inference.pt, and metrics.jsonl.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS),
        default="base",
        help="Named model size preset (default: base).",
    )
    parser.add_argument("--d-model", type=int, default=None, help="Override preset d_model.")
    parser.add_argument("--n-heads", type=int, default=None, help="Override preset n_heads.")
    parser.add_argument("--n-layers", type=int, default=None, help="Override preset n_layers.")
    parser.add_argument("--d-ff", type=int, default=None, help="Override preset d_ff.")
    parser.add_argument("--dropout", type=float, default=None, help="Override preset dropout.")
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Sequence context window length in tokens (default: preset max_seq_len).",
    )
    parser.add_argument(
        "--rope-theta",
        type=float,
        default=None,
        help=(
            "Override RoPE base frequency theta (e.g., 50000 for ctx=4096, 300000 for ctx=12288; "
            "default: keep preset or init checkpoint value)."
        ),
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Chunk stride on train split (default: equal to context-length).",
    )
    parser.add_argument(
        "--pitch-shift-range",
        type=int,
        default=6,
        help="Train-only random pitch transposition range in semitones (default: 6).",
    )
    parser.add_argument(
        "--time-stretch-range",
        type=float,
        default=0.05,
        help=(
            "Train-only uniform time-stretch range r scaling durations/shifts in [1-r, 1+r] "
            "(default: 0.05)."
        ),
    )
    parser.add_argument(
        "--style-dropout-prob",
        type=float,
        default=0.15,
        help=(
            "Train-only probability of dropping style prefix to STYLE_UNCOND for CFG "
            "(default: 0.15)."
        ),
    )
    parser.add_argument(
        "--length-dropout-prob",
        type=float,
        default=0.15,
        help=(
            "Train-only probability of dropping static LENGTH_* prefix to LENGTH_UNSPEC "
            "(default: 0.15)."
        ),
    )
    parser.add_argument(
        "--no-length-tokens",
        action="store_true",
        help="Disable static global LENGTH_* prefix tokens.",
    )
    parser.add_argument(
        "--use-profile-tokens",
        action="store_true",
        help="Enable static musical profile prefix tokens (requires length tokens).",
    )
    parser.add_argument(
        "--profile-dropout-prob",
        type=float,
        default=0.25,
        help=(
            "Train-only independent probability of dropping each profile prefix token to "
            "*_UNSPEC (default: 0.25)."
        ),
    )
    parser.add_argument(
        "--all-profile-dropout-prob",
        type=float,
        default=0.10,
        help=(
            "Train-only probability of dropping all profile prefix tokens jointly to "
            "*_UNSPEC (default: 0.10)."
        ),
    )
    parser.add_argument(
        "--piece-sampling",
        choices=("chunk", "balanced"),
        default="chunk",
        help=(
            "Train-only window sampling distribution: 'chunk' (linear in piece length) or "
            "'balanced' (sqrt-weighted per piece so long pieces do not drown out full pieces)."
        ),
    )
    parser.add_argument(
        "--composer-sampling",
        choices=("natural", "balanced"),
        default="natural",
        help=(
            "Train-only composer sampling mode: 'natural' (corpus distribution) or 'balanced' "
            "(equalize present named composers and cap STYLE_UNCOND share)."
        ),
    )
    parser.add_argument(
        "--max-uncond-style-share",
        type=float,
        default=0.25,
        help=(
            "Maximum STYLE_UNCOND chunk share when --composer-sampling balanced is enabled "
            "(default: 0.25)."
        ),
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable activation checkpointing per Transformer block to cut training VRAM.",
    )
    parser.add_argument(
        "--random-crop",
        action="store_true",
        help="Enable train-only random-offset window cropping.",
    )
    parser.add_argument(
        "--bos-sample-prob",
        type=float,
        default=0.0,
        help="Probability of BOS-anchored crop when --random-crop is enabled (default: 0.0).",
    )
    parser.add_argument(
        "--eos-sample-prob",
        type=float,
        default=0.15,
        help="Probability of EOS-anchored tail crop when --random-crop is enabled (default: 0.15).",
    )
    parser.add_argument(
        "--max-piece-tokens",
        type=int,
        default=None,
        help="Optional train-only max sequence length filter for short complete-piece SFT.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size.")
    parser.add_argument(
        "--length-buckets",
        type=str,
        default=None,
        help=(
            "Optional comma-separated dynamic length buckets as 'length:batch_size' pairs "
            "(e.g. '2048:4,4096:2,8192:1'). Enables variable-length bucketed batching with "
            "exact token-normalized gradient accumulation; overrides --batch-size for train "
            "and uses the largest bucket's batch_size for validation."
        ),
    )
    parser.add_argument(
        "--no-bucket-warmup",
        action="store_true",
        help=(
            "Disable the one-time CUDA allocator warmup step for the largest bucket when "
            "--length-buckets is enabled."
        ),
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps per optimizer update.",
    )
    parser.add_argument("--max-steps", type=int, default=3000, help="Total optimizer steps.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate.")
    parser.add_argument("--min-lr", type=float, default=3e-5, help="Final cosine decay LR.")
    parser.add_argument(
        "--new-token-lr-mult",
        type=float,
        default=1.0,
        help="LR multiplier for newly added embedding rows on warm-start (default: 1.0).",
    )
    parser.add_argument("--warmup-steps", type=int, default=200, help="Linear warmup steps.")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="AdamW weight decay.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm.")
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
        help="Mixed-precision mode (default: auto).",
    )
    parser.add_argument("--eval-interval", type=int, default=200, help="Steps between val evals.")
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        default=50,
        help="Max validation batches per eval (0 for full validation split).",
    )
    parser.add_argument("--log-interval", type=int, default=20, help="Steps between train logs.")
    parser.add_argument(
        "--save-interval",
        type=int,
        default=200,
        help="Steps between latest.pt checkpoints.",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, mps, or cpu.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an existing checkpoint (.pt) to resume training from.",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help=(
            "Path to a checkpoint (.pt, including compact FP16 best_inference.pt) to "
            "warm-start model weights from with fresh optimizer state and step=0."
        ),
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Automatically resume from <output-dir>/latest.pt if it exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume is not None and args.init_from is not None:
        parser.error("--resume and --init-from are mutually exclusive")
    if args.use_profile_tokens and args.no_length_tokens:
        parser.error("--use-profile-tokens cannot be combined with --no-length-tokens")

    eval_max_batches = None if args.eval_max_batches == 0 else args.eval_max_batches
    context_length = (
        args.context_length
        if args.context_length is not None
        else int(MODEL_PRESETS[args.preset]["max_seq_len"])
    )
    use_length_tokens = not args.no_length_tokens
    train_config = TrainConfig(
        token_dir=str(args.token_dir),
        output_dir=str(args.output_dir),
        model_preset=args.preset,
        context_length=context_length,
        rope_theta=args.rope_theta,
        stride=args.stride,
        pitch_shift_range=args.pitch_shift_range,
        time_stretch_range=args.time_stretch_range,
        style_dropout_prob=args.style_dropout_prob,
        length_dropout_prob=args.length_dropout_prob,
        profile_dropout_prob=args.profile_dropout_prob,
        all_profile_dropout_prob=args.all_profile_dropout_prob,
        gradient_checkpointing=args.gradient_checkpointing,
        random_crop=args.random_crop,
        bos_sample_prob=args.bos_sample_prob,
        eos_sample_prob=args.eos_sample_prob,
        piece_sampling=args.piece_sampling,
        composer_sampling=args.composer_sampling,
        max_uncond_style_share=args.max_uncond_style_share,
        max_piece_tokens=args.max_piece_tokens,
        use_length_tokens=use_length_tokens,
        use_profile_tokens=args.use_profile_tokens,
        auto_resume=args.auto_resume,
        batch_size=args.batch_size,
        length_buckets=args.length_buckets,
        bucket_warmup=not args.no_bucket_warmup,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        min_lr=args.min_lr,
        new_token_lr_mult=args.new_token_lr_mult,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        precision=args.precision,
        eval_interval=args.eval_interval,
        eval_max_batches=eval_max_batches,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
    )

    will_resume = args.resume is not None or (
        args.auto_resume and (args.output_dir / "latest.pt").is_file()
    )
    model_config: ModelConfig | None = None
    dropout_override: float | None = None
    if not will_resume:
        arch_overrides: dict[str, Any] = {}
        if args.d_model is not None:
            arch_overrides["d_model"] = args.d_model
        if args.n_heads is not None:
            arch_overrides["n_heads"] = args.n_heads
        if args.n_layers is not None:
            arch_overrides["n_layers"] = args.n_layers
        if args.d_ff is not None:
            arch_overrides["d_ff"] = args.d_ff

        if args.init_from is not None and not arch_overrides:
            dropout_override = args.dropout
        elif arch_overrides or args.dropout is not None:
            overrides = dict(arch_overrides)
            if args.dropout is not None:
                overrides["dropout"] = args.dropout
            if args.rope_theta is not None:
                overrides["rope_theta"] = args.rope_theta
            metadata = load_dataset_metadata(args.token_dir)
            effective_tok = PianoTokenizer(
                replace(
                    metadata.tokenizer_config,
                    include_length_tokens=use_length_tokens,
                    include_profile_tokens=args.use_profile_tokens,
                )
            )
            model_config = ModelConfig.from_preset(
                args.preset,
                vocab_size=effective_tok.vocab_size,
                max_seq_len=context_length,
                gradient_checkpointing=args.gradient_checkpointing,
                **overrides,
            )

    result = train(
        train_config,
        model_config=model_config,
        resume_from=args.resume,
        init_from=args.init_from,
        dropout_override=dropout_override,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"Done! final_step={result.final_step} | best_val_loss={result.best_val_loss:.4f} | "
            f"latest={result.latest_checkpoint} | best={result.best_checkpoint} | "
            f"best_inference={result.best_inference_checkpoint}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
