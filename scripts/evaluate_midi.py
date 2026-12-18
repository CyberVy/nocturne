"""CLI entry point for objective symbolic MIDI quality evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from nocturne.metrics import MetricThresholds, evaluate_midi_paths, format_metrics_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one or more MIDI files or directories and report objective "
            "symbolic musical quality metrics."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more .mid/.midi files or directories containing MIDI files.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level .mid/.midi files inside directory inputs.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to write per-file metrics and batch summary as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    thresholds = MetricThresholds()

    per_file, summary = evaluate_midi_paths(
        args.inputs,
        recursive=not args.no_recursive,
        thresholds=thresholds,
    )
    print(format_metrics_table(per_file, summary))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "thresholds": asdict(thresholds),
            "summary": summary.to_dict(),
            "files": [item.to_dict() for item in per_file],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
