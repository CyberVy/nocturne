"""Tokenize MAESTRO v3.0.0 MIDI files into compact uint16 v3 split shards."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from nocturne.data.dataset import (
    SplitShardStats,
    save_dataset_metadata,
    write_split_shard,
)
from nocturne.data.maestro import (
    VALID_SPLITS,
    filter_tracks_by_split,
    load_maestro_metadata,
)
from nocturne.tokenizer import PianoTokenizer


def tokenize_maestro(
    data_dir: str | Path,
    output_dir: str | Path,
    splits: Sequence[str] = VALID_SPLITS,
    tokenizer: PianoTokenizer | None = None,
    max_tracks: int | None = None,
) -> dict[str, SplitShardStats]:
    """Encode MAESTRO MIDI tracks per split and write v3 uint16 shards + metadata.json."""
    active_tokenizer = tokenizer or PianoTokenizer()
    tracks = load_maestro_metadata(data_dir, verify_files=True)
    split_stats: dict[str, SplitShardStats] = {}

    for split in splits:
        split_tracks = filter_tracks_by_split(tracks, split)
        if max_tracks is not None:
            split_tracks = split_tracks[:max_tracks]

        sequences: list[list[int]] = []
        styles: list[int] = []
        split_start = time.perf_counter()
        total_tracks = len(split_tracks)
        for idx, track in enumerate(split_tracks, start=1):
            sequences.append(
                active_tokenizer.encode_midi_file(
                    track.midi_path,
                    add_bos=True,
                    add_eos=True,
                    style=None,
                )
            )
            styles.append(active_tokenizer.composer_to_style_token(track.canonical_composer))
            if idx % 100 == 0 and idx < total_tracks:
                elapsed = time.perf_counter() - split_start
                print(
                    f"    [{split}] tokenized {idx}/{total_tracks} tracks ({elapsed:.1f}s)...",
                    flush=True,
                )

        stats = write_split_shard(
            output_dir=output_dir,
            split=split,
            sequences=sequences,
            styles=styles,
            tokenizer=active_tokenizer,
        )
        split_stats[split] = stats

        elapsed = time.perf_counter() - split_start
        print(
            f"  {split:<10}: {stats.num_sequences:>4} seqs | "
            f"{stats.total_tokens:>10,} tokens | "
            f"avg={stats.avg_sequence_length:>8.1f} "
            f"(min={stats.min_sequence_length:,}, max={stats.max_sequence_length:,}) | "
            f"styles={len(stats.style_counts)} | {elapsed:.1f}s",
            flush=True,
        )

    save_dataset_metadata(output_dir=output_dir, tokenizer=active_tokenizer, splits=split_stats)
    return split_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tokenize MAESTRO v3.0.0 MIDI files into uint16 v3 numpy shards (vocab_size=262)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/maestro"),
        help="Path to MAESTRO dataset root (default: data/maestro).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/tokens"),
        help="Destination directory for tokenized shards and metadata.json (default: data/tokens).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(VALID_SPLITS),
        choices=list(VALID_SPLITS),
        help="MAESTRO splits to tokenize (default: train validation test).",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=None,
        help="Optional cap on tracks per split (useful for quick smoke tests).",
    )
    args = parser.parse_args(argv)

    start = time.perf_counter()
    tokenizer = PianoTokenizer()
    print(
        f"Tokenizing MAESTRO from {args.data_dir} -> {args.output_dir} "
        f"(tokenizer {tokenizer.config.version}, vocab_size={tokenizer.vocab_size})"
    )
    split_stats = tokenize_maestro(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        splits=args.splits,
        tokenizer=tokenizer,
        max_tracks=args.max_tracks,
    )

    grand_total_seqs = sum(stats.num_sequences for stats in split_stats.values())
    grand_total_tokens = sum(stats.total_tokens for stats in split_stats.values())
    elapsed = time.perf_counter() - start
    print(
        f"Done: {grand_total_seqs} sequences, {grand_total_tokens:,} tokens total "
        f"in {elapsed:.1f}s -> {args.output_dir / 'metadata.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
