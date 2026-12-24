"""Build leak-free multi-corpus v3 uint16 token shards (MAESTRO + ATEPP + Aria-MIDI)."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

from nocturne.data.corpus import (
    COMPLETE_PIECE_MAX_TOKENS,
    DEDUP_MODES,
    QualityFilterConfig,
    TokenizedPiece,
    apply_train_selection_caps,
    build_reference_dedup_index,
    create_corpus_tokenizer,
    merge_counters,
    process_entries,
    scan_aria_corpus,
    scan_atepp_corpus,
    scan_maestro_corpus,
    summarize_tokenized_split,
    tokenize_reference_split,
)
from nocturne.data.dataset import (
    SplitShardStats,
    save_dataset_metadata,
    write_split_shard,
)


def _default_workers() -> int:
    return max(1, min(os.cpu_count() or 2, 4))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest, quality-filter, deduplicate against MAESTRO val/test, and tokenize "
            "MAESTRO + ATEPP + Aria-MIDI into v3 uint16 shards "
            "(262-token Top-80 composer + LENGTH_* layout)."
        )
    )
    parser.add_argument(
        "--maestro-dir",
        type=Path,
        default=Path("data/maestro"),
        help="Path to MAESTRO v3.0.0 dataset root (default: data/maestro).",
    )
    parser.add_argument(
        "--atepp-dir",
        type=Path,
        default=None,
        help="Optional path to extracted ATEPP v1.2/v1.1 dataset directory.",
    )
    parser.add_argument(
        "--atepp-csv",
        type=Path,
        default=None,
        help="Optional explicit path to ATEPP-metadata-1.2.csv (auto-detected if omitted).",
    )
    parser.add_argument(
        "--aria-dir",
        type=Path,
        default=None,
        help="Optional path to extracted Aria-MIDI v1 unique dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/tokens_multi"),
        help="Destination directory for v3 uint16 shards and metadata.json (default: data/tokens_multi).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Destination JSON path for corpus report (default: <output-dir>/corpus_report.json).",
    )

    # Source-specific metadata filter options.
    parser.add_argument(
        "--atepp-max-per-composition",
        type=int,
        default=5,
        help="Max clean ATEPP performances kept per composition_id (default: 5; <=0 disables).",
    )
    parser.add_argument(
        "--aria-min-audio-score",
        type=float,
        default=0.90,
        help="Minimum Aria-MIDI audio_score to keep (default: 0.90).",
    )
    parser.add_argument(
        "--aria-allow-non-classical",
        action="store_true",
        help="Allow non-classical Aria-MIDI genres (default: classical or missing genre only).",
    )

    # MIDI quality filter thresholds (applied to external train corpora).
    parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=30.0,
        help="Minimum piece duration in seconds for external corpora (default: 30.0).",
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=900.0,
        help="Maximum piece duration in seconds for external corpora (default: 900.0).",
    )
    parser.add_argument(
        "--min-notes",
        type=int,
        default=80,
        help="Minimum note count for external corpora (default: 80).",
    )
    parser.add_argument(
        "--min-note-density",
        type=float,
        default=0.8,
        help="Minimum notes/sec density for external corpora (default: 0.8).",
    )
    parser.add_argument(
        "--max-note-density",
        type=float,
        default=40.0,
        help="Maximum notes/sec density for external corpora (default: 40.0).",
    )
    parser.add_argument(
        "--max-silence-ratio",
        type=float,
        default=0.45,
        help="Maximum silent fraction of piece span for external corpora (default: 0.45).",
    )
    parser.add_argument(
        "--max-silence-gap-sec",
        type=float,
        default=12.0,
        help="Maximum leading/internal/trailing silence gap in seconds (default: 12.0).",
    )
    parser.add_argument(
        "--min-unique-pitches",
        type=int,
        default=12,
        help="Minimum unique piano pitches per piece (default: 12).",
    )
    parser.add_argument(
        "--min-pitch-span",
        type=int,
        default=18,
        help="Minimum pitch range (max_pitch - min_pitch) in semitones (default: 18).",
    )
    parser.add_argument(
        "--max-piece-tokens",
        type=int,
        default=None,
        help="Optional hard maximum token count per external training piece.",
    )
    parser.add_argument(
        "--filter-maestro-train",
        action="store_true",
        help="Also apply quality filtering to MAESTRO train split (default: keep all 962 intact).",
    )

    # Leak-free deduplication options.
    parser.add_argument(
        "--dedup-mode",
        choices=list(DEDUP_MODES),
        default="strict",
        help=(
            "MAESTRO val/test dedup mode: 'strict' (exact + timing + score pitch shingles + "
            "canonical title), 'recording' (exact + timing shingles), or 'off' (default: strict)."
        ),
    )
    parser.add_argument(
        "--no-canonical-title-dedup",
        action="store_true",
        help="Disable canonical (composer, title) blocking even when --dedup-mode=strict.",
    )

    # Optional caps / budgeting.
    parser.add_argument(
        "--max-maestro-tracks",
        type=int,
        default=None,
        help="Optional per-split cap on MAESTRO tracks (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--max-atepp-tracks",
        type=int,
        default=None,
        help="Optional cap on scanned ATEPP tracks before tokenization.",
    )
    parser.add_argument(
        "--max-aria-tracks",
        type=int,
        default=None,
        help="Optional cap on scanned Aria-MIDI tracks before tokenization.",
    )
    parser.add_argument(
        "--max-aria-uncond",
        type=int,
        default=None,
        help="Optional post-filter cap on Aria-MIDI STYLE_UNCOND pieces.",
    )
    parser.add_argument(
        "--target-train-tokens",
        type=int,
        default=None,
        help=(
            "Optional soft total token budget for merged train split "
            "(preserves MAESTRO -> ATEPP -> Aria named -> Aria STYLE_UNCOND)."
        ),
    )

    # Runtime execution controls.
    parser.add_argument(
        "--workers",
        type=int,
        default=_default_workers(),
        help=f"Multiprocessing worker count (default: {_default_workers()}).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=16,
        help="Multiprocessing task chunksize (default: 16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for optional capping/sampling (default: 42).",
    )
    return parser


def _print_summary_report(report: dict[str, Any]) -> None:
    print("\n=== Multi-Corpus Summary ===", flush=True)
    for split_name in ("train", "validation", "test"):
        split_info = report["splits"].get(split_name)
        if not split_info:
            continue
        le_12k = split_info["complete_le_12288"]
        le_4k = split_info["complete_le_4096"]
        named = split_info["named_composer_share"]
        uncond = split_info["uncond_style_share"]
        print(
            f"  {split_name:<10}: {split_info['num_sequences']:>6,} seqs | "
            f"{split_info['total_tokens']:>12,} tok | "
            f"avg={split_info['avg_tokens']:>7.1f} med={split_info['median_tokens']:>7.1f} | "
            f"{split_info['total_duration_hours']:>6.1f}h | "
            f"<=12k={le_12k['count']:,} ({le_12k['ratio'] * 100:.1f}%) | "
            f"<=4k={le_4k['count']:,} ({le_4k['ratio'] * 100:.1f}%) | "
            f"named={named['ratio'] * 100:.1f}% uncond={uncond['ratio'] * 100:.1f}%",
            flush=True,
        )

    train_info = report["splits"].get("train", {})
    by_source = train_info.get("by_source", {})
    if by_source:
        print("\n--- Train Split By Source ---", flush=True)
        for src, stats in by_source.items():
            print(
                f"  {src:<10}: scanned={stats['scanned']:>6,} | "
                f"accepted={stats['accepted']:>6,} | dropped={stats['dropped']:>6,} | "
                f"tokens={stats['total_tokens']:>12,} | "
                f"<=12k={stats['complete_le_12288']:>6,} | "
                f"{stats['duration_hours']:>6.1f}h",
                flush=True,
            )

    drop_reasons = report.get("drop_reasons", {})
    if drop_reasons:
        print("\n--- Drop Reasons ---", flush=True)
        for reason, count in sorted(drop_reasons.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {reason:<32}: {count:>6,}", flush=True)

    dedup = report.get("dedup_summary", {})
    print(
        f"\n--- Dedup Summary (mode={dedup.get('mode')}, "
        f"ref_val_test={dedup.get('ref_val_test_count', 0)}) ---",
        flush=True,
    )
    print(
        f"  exact_content={dedup.get('exact_content_drops', 0):,} | "
        f"near_timing={dedup.get('near_timing_drops', 0):,} | "
        f"near_score={dedup.get('near_score_drops', 0):,} | "
        f"canonical_title={dedup.get('canonical_title_drops', 0):,} | "
        f"train_duplicate={dedup.get('train_duplicate_drops', 0):,}",
        flush=True,
    )

    length_buckets = train_info.get("length_buckets", {})
    if length_buckets:
        print("\n--- Train Length Buckets ---", flush=True)
        for bucket, info in length_buckets.items():
            print(
                f"  {bucket:<16}: {info['count']:>6,} ({info['ratio'] * 100:>5.1f}%)",
                flush=True,
            )

    composers = train_info.get("composer_distribution", {})
    if composers:
        print("\n--- Train Composer Distribution ---", flush=True)
        for style_name, info in composers.items():
            print(
                f"  {style_name:<22}: {info['count']:>6,} ({info['ratio'] * 100:>5.1f}%) | "
                f"{info['tokens']:>12,} tok ({info['token_ratio'] * 100:>5.1f}%)",
                flush=True,
            )


def prepare_corpus(args: argparse.Namespace) -> dict[str, Any]:
    """Run full multi-corpus scanning, filtering, dedup, tokenization, and v3 shard export."""
    total_start = time.perf_counter()
    tokenizer = create_corpus_tokenizer()
    quality_config = QualityFilterConfig(
        min_duration_sec=args.min_duration_sec,
        max_duration_sec=args.max_duration_sec,
        min_notes=args.min_notes,
        min_note_density=args.min_note_density,
        max_note_density=args.max_note_density,
        max_silence_ratio=args.max_silence_ratio,
        max_silence_gap_sec=args.max_silence_gap_sec,
        min_unique_pitches=args.min_unique_pitches,
        min_pitch_span=args.min_pitch_span,
        max_tokens=args.max_piece_tokens,
    )

    print(
        f"Preparing multi-corpus shards -> {args.output_dir} "
        f"(tokenizer={tokenizer.config.version}, vocab_size={tokenizer.vocab_size}, "
        f"dedup_mode={args.dedup_mode}, workers={args.workers})",
        flush=True,
    )

    # 1. Scan MAESTRO and tokenize untouched validation/test benchmarks first.
    maestro_by_split, _ = scan_maestro_corpus(
        args.maestro_dir,
        tokenizer=tokenizer,
        max_tracks=args.max_maestro_tracks,
    )
    split_shard_stats: dict[str, SplitShardStats] = {}
    split_reports: dict[str, dict[str, Any]] = {}
    ref_entries = []
    ref_fingerprints = []

    for bench_split in ("validation", "test"):
        t0 = time.perf_counter()
        bench_entries = maestro_by_split[bench_split]
        bench_pieces, bench_fps = tokenize_reference_split(bench_entries, tokenizer)
        ref_entries.extend(bench_entries)
        ref_fingerprints.extend(bench_fps)

        split_reports[bench_split] = summarize_tokenized_split(bench_split, bench_pieces)
        split_shard_stats[bench_split] = write_split_shard(
            output_dir=args.output_dir,
            split=bench_split,
            sequences=[p.tokens for p in bench_pieces],
            styles=[p.entry.style_token_id for p in bench_pieces],
            tokenizer=tokenizer,
        )
        print(
            f"  [maestro/{bench_split}] untouched benchmark: "
            f"{len(bench_pieces):,} seqs, {split_shard_stats[bench_split].total_tokens:,} tokens "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    dedup_index = build_reference_dedup_index(ref_entries, ref_fingerprints)
    print(
        f"  Built MAESTRO val+test dedup reference index: {len(ref_entries)} tracks "
        f"(exact_hashes={len(dedup_index.exact_hashes)}, "
        f"catalog_keys={len(dedup_index.any_catalog_keys)})",
        flush=True,
    )

    # 2. Tokenize MAESTRO train (kept intact by default; records exact hashes to block dupes).
    seen_train_hashes: set[str] = set()
    scanned_by_source: dict[str, int] = {}
    drop_reasons_by_source: dict[str, Counter[str]] = {}
    dedup_samples: list[dict[str, str]] = []
    train_pieces: list[TokenizedPiece] = []

    t0 = time.perf_counter()
    maestro_train_entries = maestro_by_split["train"]
    scanned_by_source["maestro"] = len(maestro_train_entries)
    maestro_train_result = process_entries(
        maestro_train_entries,
        tokenizer,
        quality_config=quality_config if args.filter_maestro_train else None,
        dedup_index=None,
        dedup_mode="off",
        seen_exact_hashes=seen_train_hashes,
        workers=args.workers,
        chunksize=args.chunksize,
        fail_on_parse_error=True,
        progress_label="maestro/train",
        progress_every=250,
    )
    train_pieces.extend(maestro_train_result.pieces)
    drop_reasons_by_source["maestro"] = Counter(maestro_train_result.drop_reasons)
    print(
        f"  [maestro/train] accepted {len(maestro_train_result.pieces):,}/"
        f"{len(maestro_train_entries):,} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    check_canonical_title = not args.no_canonical_title_dedup

    # 3. Optional ATEPP ingestion.
    if args.atepp_dir is not None:
        t0 = time.perf_counter()
        max_per_comp = (
            args.atepp_max_per_composition if args.atepp_max_per_composition > 0 else None
        )
        atepp_entries, atepp_scan_drops = scan_atepp_corpus(
            args.atepp_dir,
            tokenizer=tokenizer,
            csv_path=args.atepp_csv,
            max_per_composition=max_per_comp,
            max_tracks=args.max_atepp_tracks,
        )
        scanned_by_source["atepp"] = len(atepp_entries) + sum(atepp_scan_drops.values())
        print(
            f"  [atepp] scanned {scanned_by_source['atepp']:,} rows -> "
            f"{len(atepp_entries):,} clean capped candidates "
            f"(scan_drops={sum(atepp_scan_drops.values()):,})",
            flush=True,
        )
        atepp_result = process_entries(
            atepp_entries,
            tokenizer,
            quality_config=quality_config,
            dedup_index=dedup_index,
            dedup_mode=args.dedup_mode,
            check_canonical_title=check_canonical_title,
            seen_exact_hashes=seen_train_hashes,
            workers=args.workers,
            chunksize=args.chunksize,
            fail_on_parse_error=False,
            progress_label="atepp",
            progress_every=1000,
        )
        train_pieces.extend(atepp_result.pieces)
        drop_reasons_by_source["atepp"] = merge_counters(
            [atepp_scan_drops, atepp_result.drop_reasons]
        )
        dedup_samples.extend(atepp_result.dedup_samples)
        print(
            f"  [atepp] accepted {len(atepp_result.pieces):,}/{len(atepp_entries):,} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    # 4. Optional Aria-MIDI ingestion.
    if args.aria_dir is not None:
        t0 = time.perf_counter()
        allowed_genres = None if args.aria_allow_non_classical else ("classical", "")
        aria_entries, aria_scan_drops = scan_aria_corpus(
            args.aria_dir,
            tokenizer=tokenizer,
            min_audio_score=args.aria_min_audio_score,
            allowed_genres=allowed_genres,
            max_tracks=args.max_aria_tracks,
        )
        scanned_by_source["aria"] = len(aria_entries) + sum(aria_scan_drops.values())
        print(
            f"  [aria] scanned {scanned_by_source['aria']:,} files -> "
            f"{len(aria_entries):,} metadata-filtered candidates "
            f"(scan_drops={sum(aria_scan_drops.values()):,})",
            flush=True,
        )
        aria_result = process_entries(
            aria_entries,
            tokenizer,
            quality_config=quality_config,
            dedup_index=dedup_index,
            dedup_mode=args.dedup_mode,
            check_canonical_title=check_canonical_title,
            seen_exact_hashes=seen_train_hashes,
            workers=args.workers,
            chunksize=args.chunksize,
            fail_on_parse_error=False,
            progress_label="aria",
            progress_every=2000,
        )
        train_pieces.extend(aria_result.pieces)
        drop_reasons_by_source["aria"] = merge_counters(
            [aria_scan_drops, aria_result.drop_reasons]
        )
        dedup_samples.extend(aria_result.dedup_samples)
        print(
            f"  [aria] accepted {len(aria_result.pieces):,}/{len(aria_entries):,} "
            f"({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    # 5. Optional post-filter capping (--max-aria-uncond / --target-train-tokens).
    train_pieces, cap_drops = apply_train_selection_caps(
        train_pieces,
        max_aria_uncond=args.max_aria_uncond,
        target_train_tokens=args.target_train_tokens,
        seed=args.seed,
    )
    for reason, count in cap_drops.items():
        if reason == "cap_aria_uncond":
            drop_reasons_by_source.setdefault("aria", Counter())[reason] += count
        elif reason.startswith("cap_target_tokens:"):
            src = reason.split(":", 1)[1]
            drop_reasons_by_source.setdefault(src, Counter())[reason] += count

    # 6. Write merged train shard and top-level metadata.json.
    split_reports["train"] = summarize_tokenized_split(
        "train",
        train_pieces,
        scanned_by_source=scanned_by_source,
        drop_reasons_by_source=drop_reasons_by_source,
    )
    t_write = time.perf_counter()
    split_shard_stats["train"] = write_split_shard(
        output_dir=args.output_dir,
        split="train",
        sequences=[p.tokens for p in train_pieces],
        styles=[p.entry.style_token_id for p in train_pieces],
        tokenizer=tokenizer,
    )
    ordered_shard_stats = {
        split: split_shard_stats[split] for split in ("train", "validation", "test")
    }
    metadata_path = save_dataset_metadata(
        output_dir=args.output_dir,
        tokenizer=tokenizer,
        splits=ordered_shard_stats,
    )
    print(
        f"  Wrote merged train shard ({split_shard_stats['train'].num_sequences:,} seqs, "
        f"{split_shard_stats['train'].total_tokens:,} tokens) in "
        f"{time.perf_counter() - t_write:.1f}s -> {metadata_path}",
        flush=True,
    )

    all_drops = merge_counters(drop_reasons_by_source.values())
    elapsed_total = time.perf_counter() - total_start
    report: dict[str, Any] = {
        "tokenizer": {
            "version": tokenizer.config.version,
            "vocab_size": tokenizer.vocab_size,
            "config": tokenizer.config.to_dict(),
        },
        "config": {
            "maestro_dir": str(args.maestro_dir),
            "atepp_dir": str(args.atepp_dir) if args.atepp_dir is not None else None,
            "atepp_csv": str(args.atepp_csv) if args.atepp_csv is not None else None,
            "aria_dir": str(args.aria_dir) if args.aria_dir is not None else None,
            "output_dir": str(args.output_dir),
            "atepp_max_per_composition": args.atepp_max_per_composition,
            "aria_min_audio_score": args.aria_min_audio_score,
            "aria_allow_non_classical": bool(args.aria_allow_non_classical),
            "filter_maestro_train": bool(args.filter_maestro_train),
            "dedup_mode": args.dedup_mode,
            "canonical_title_dedup": check_canonical_title,
            "max_aria_uncond": args.max_aria_uncond,
            "target_train_tokens": args.target_train_tokens,
            "complete_piece_max_tokens": COMPLETE_PIECE_MAX_TOKENS,
            "workers": args.workers,
            "seed": args.seed,
            "quality_filter": quality_config.to_dict(),
        },
        "elapsed_sec": round(elapsed_total, 2),
        "splits": {split: split_reports[split] for split in ("train", "validation", "test")},
        "drop_reasons": dict(sorted(all_drops.items())),
        "dedup_summary": {
            "mode": args.dedup_mode,
            "canonical_title_dedup": check_canonical_title,
            "ref_val_test_count": len(ref_entries),
            "exact_content_drops": all_drops.get("dedup_exact_content", 0),
            "near_timing_drops": all_drops.get("dedup_near_timing", 0),
            "near_score_drops": all_drops.get("dedup_near_score", 0),
            "canonical_title_drops": all_drops.get("dedup_canonical_title", 0),
            "train_duplicate_drops": all_drops.get("dedup_train_duplicate", 0),
            "sample_matches": dedup_samples[:30],
        },
    }

    report_path = args.report_path or (args.output_dir / "corpus_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    _print_summary_report(report)
    print(f"\nReport written to {report_path} (total elapsed: {elapsed_total:.1f}s)", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    prepare_corpus(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
