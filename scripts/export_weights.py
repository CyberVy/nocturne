"""CLI tool to export a compact FP16/BF16/FP32 inference checkpoint from a full checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from nocturne.train import export_inference_checkpoint

DTYPE_MAP: dict[str, torch.dtype] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def resolve_default_output_path(checkpoint_path: Path) -> Path:
    """Derive `<dir>/<stem>_inference.pt` (e.g., `best.pt` -> `best_inference.pt`)."""
    return checkpoint_path.with_name(f"{checkpoint_path.stem}_inference.pt")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a compact weights-only inference checkpoint from a training checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the source training checkpoint (.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination path for the exported checkpoint (default: <dir>/<stem>_inference.pt).",
    )
    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPE_MAP),
        default="fp16",
        help="Target floating-point precision for exported model weights (default: fp16).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_path = (
        args.output if args.output is not None else resolve_default_output_path(args.checkpoint)
    )
    exported_path = export_inference_checkpoint(
        args.checkpoint,
        output_path,
        dtype=DTYPE_MAP[args.dtype],
    )

    src_bytes = args.checkpoint.stat().st_size
    out_bytes = exported_path.stat().st_size
    src_mb = src_bytes / (1024 * 1024)
    out_mb = out_bytes / (1024 * 1024)
    ratio = (src_bytes / out_bytes) if out_bytes > 0 else float("inf")
    print(
        f"Exported {args.checkpoint} -> {exported_path} ({args.dtype}) | "
        f"{src_mb:.2f} MB -> {out_mb:.2f} MB ({ratio:.2f}x smaller)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
