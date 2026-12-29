"""CLI entry point for objective symbolic MIDI quality evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from nocturne.metrics import (
    DEFAULT_TIMELINE_SEGMENT_SEC,
    MetricThresholds,
    analyze_midi_file_timeline,
    evaluate_midi_paths,
    format_metrics_table,
    format_tonal_timeline,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one or more MIDI files or directories and report objective "
            "symbolic musical quality metrics (including Krumhansl-Schmuckler key estimation)."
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
        "--timeline",
        action="store_true",
        help="Also print a segmented tonal & dynamic timeline for each MIDI file.",
    )
    parser.add_argument(
        "--segment-sec",
        type=float,
        default=DEFAULT_TIMELINE_SEGMENT_SEC,
        help=(
            "Window duration in seconds for --timeline segmentation "
            f"(default: {DEFAULT_TIMELINE_SEGMENT_SEC:g})."
        ),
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

    timelines_by_path: dict[str, list[dict[str, object]]] = {}
    if args.timeline:
        for item in per_file:
            assert item.path is not None
            segments = analyze_midi_file_timeline(item.path, segment_sec=args.segment_sec)
            timelines_by_path[item.path] = [seg.to_dict() for seg in segments]
            print()
            print(
                format_tonal_timeline(
                    item.name,
                    segments,
                    global_key=item.estimated_key,
                    global_correlation=item.key_correlation,
                )
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        file_entries: list[dict[str, object]] = []
        for item in per_file:
            entry = item.to_dict()
            if item.path is not None and item.path in timelines_by_path:
                entry["timeline"] = timelines_by_path[item.path]
            file_entries.append(entry)
        payload = {
            "thresholds": asdict(thresholds),
            "summary": summary.to_dict(),
            "files": file_entries,
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
