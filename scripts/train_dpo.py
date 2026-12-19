"""CLI entry point for pure-PyTorch DPO alignment (single-GPU and torchrun DDP)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from nocturne.dpo import DPOConfig, train_dpo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Align a trained PianoTransformer with pure-PyTorch Direct Preference "
            "Optimization (DPO) on a (chosen, rejected) preference-pair dataset."
        )
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        required=True,
        help="Path to the SFT PianoTransformer checkpoint (.pt) used for policy init & frozen ref.",
    )
    parser.add_argument(
        "--pairs",
        type=Path,
        required=True,
        help="Path to the preference-pair archive (.pt) produced by scripts/build_dpo_pairs.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/phase3_dpo_medium"),
        help="Output directory for best_inference.pt and metrics.jsonl.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO KL temperature beta (default: 0.1).",
    )
    parser.add_argument(
        "--nll-weight",
        type=float,
        default=0.05,
        help="Weight of chosen-sequence NLL regularizer (default: 0.05; 0 disables).",
    )
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size per rank.")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps per optimizer update (default: 4).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of epochs over the preference pairs when --max-steps is unset (default: 2).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional explicit optimizer step count overriding --epochs.",
    )
    parser.add_argument("--lr", type=float, default=5e-6, help="Peak learning rate (default: 5e-6).")
    parser.add_argument(
        "--min-lr",
        type=float,
        default=5e-7,
        help="Final cosine decay learning rate (default: 5e-7).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=10,
        help="Linear LR warmup steps (default: 10).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW weight decay (default: 0.01).",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Max gradient L2 norm (default: 1.0).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable activation checkpointing on the policy model to save VRAM.",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
        help="Mixed-precision mode (default: auto).",
    )
    parser.add_argument(
        "--val-token-dir",
        type=Path,
        default=None,
        help="Optional tokenized MAESTRO directory to monitor held-out val_loss during DPO.",
    )
    parser.add_argument(
        "--val-max-batches",
        type=int,
        default=50,
        help="Max validation batches per eval (0 for full validation split; default: 50).",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=20,
        help="Optimizer steps between held-out MAESTRO validation checks (default: 20).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=5,
        help="Optimizer steps between training logs (default: 5).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (default: auto).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    val_max_batches = None if args.val_max_batches == 0 else args.val_max_batches
    config = DPOConfig(
        pairs_path=str(args.pairs),
        init_from=str(args.init_from),
        output_dir=str(args.output_dir),
        beta=args.beta,
        nll_weight=args.nll_weight,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        gradient_checkpointing=args.gradient_checkpointing,
        precision=args.precision,
        val_token_dir=str(args.val_token_dir) if args.val_token_dir is not None else None,
        val_max_batches=val_max_batches,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        seed=args.seed,
        device=args.device,
    )

    result = train_dpo(config)
    if int(os.environ.get("RANK", "0")) == 0:
        val_str = f"{result.last_val_loss:.4f}" if result.last_val_loss is not None else "n/a"
        acc_str = (
            f"{result.last_reward_accuracy * 100:.1f}%"
            if result.last_reward_accuracy is not None
            else "n/a"
        )
        print(
            f"Done! final_step={result.final_step} | pairs={result.num_pairs} | "
            f"reward_acc={acc_str} | val_loss={val_str} | "
            f"best_inference={result.best_inference_checkpoint}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
