"""Download MAESTRO v3.0.0 (MIDI-only) and verify official train/val/test splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from nocturne.data.maestro import (
    MAESTRO_MIDI_URL,
    VALID_SPLITS,
    download_maestro,
    load_maestro_metadata,
    summarize_splits,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify MAESTRO v3.0.0 MIDI-only dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/maestro"),
        help="Destination directory for archive and extracted files (default: data/maestro).",
    )
    parser.add_argument(
        "--url",
        default=MAESTRO_MIDI_URL,
        help="Override download URL for the MAESTRO MIDI zip archive.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-extraction even if files already exist.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip checking that every MIDI file listed in the CSV exists on disk.",
    )
    args = parser.parse_args(argv)

    root = download_maestro(args.data_dir, url=args.url, force=args.force)
    tracks = load_maestro_metadata(root, verify_files=not args.skip_verify)
    summary = summarize_splits(tracks)

    print(f"MAESTRO root: {root}")
    print(f"Total tracks: {len(tracks)}")
    for split in VALID_SPLITS:
        stats = summary[split]
        print(
            f"  {split:<10}: {stats['tracks']:>4} tracks "
            f"({stats['duration_hours']:>6.2f} h)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
