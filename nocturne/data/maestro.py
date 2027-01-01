"""MAESTRO v3.0.0 MIDI-only downloader and official split metadata parser."""

from __future__ import annotations

import csv
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MAESTRO_MIDI_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
)
MAESTRO_DIR_NAME = "maestro-v3.0.0"
MAESTRO_CSV_NAME = "maestro-v3.0.0.csv"
MAESTRO_ARCHIVE_NAME = "maestro-v3.0.0-midi.zip"
VALID_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class MaestroTrack:
    """Metadata record for a single performance in MAESTRO v3.0.0."""

    canonical_composer: str
    canonical_title: str
    split: str
    year: int
    midi_filename: str
    duration: float
    midi_path: Path


def resolve_maestro_root(data_dir: str | Path) -> Path:
    """Return the directory containing maestro-v3.0.0.csv."""
    base = Path(data_dir)
    if (base / MAESTRO_CSV_NAME).is_file():
        return base
    nested = base / MAESTRO_DIR_NAME
    if (nested / MAESTRO_CSV_NAME).is_file():
        return nested
    raise FileNotFoundError(
        f"Could not find {MAESTRO_CSV_NAME} under {base} or {nested}"
    )


def _download_with_resume(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    part_path = dest.with_suffix(dest.suffix + ".part")
    existing_bytes = part_path.stat().st_size if part_path.is_file() else 0

    headers: dict[str, str] = {}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing_bytes > 0:
            part_path.replace(dest)
            return
        raise

    with response:
        status = getattr(response, "status", 200)
        mode = "ab" if status == 206 and existing_bytes > 0 else "wb"
        with part_path.open(mode) as handle:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                handle.write(chunk)

    part_path.replace(dest)


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    resolved_dest = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            target = (resolved_dest / member.filename).resolve()
            if not target.is_relative_to(resolved_dest):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
        zf.extractall(resolved_dest)


def download_maestro(
    data_dir: str | Path,
    url: str = MAESTRO_MIDI_URL,
    force: bool = False,
) -> Path:
    """Download and extract MAESTRO v3.0.0 MIDI-only archive idempotently."""
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)

    if not force:
        try:
            return resolve_maestro_root(base)
        except FileNotFoundError:
            pass

    archive_path = base / MAESTRO_ARCHIVE_NAME
    need_download = force or not archive_path.is_file() or not zipfile.is_zipfile(archive_path)
    if need_download:
        if force:
            if archive_path.is_file():
                archive_path.unlink()
            part_path = archive_path.with_suffix(archive_path.suffix + ".part")
            if part_path.is_file():
                part_path.unlink()
        _download_with_resume(url, archive_path)

    _safe_extract_zip(archive_path, base)
    return resolve_maestro_root(base)


def load_maestro_metadata(
    dataset_root: str | Path,
    verify_files: bool = False,
) -> list[MaestroTrack]:
    """Parse maestro-v3.0.0.csv into typed MaestroTrack records."""
    root = resolve_maestro_root(dataset_root)
    csv_path = root / MAESTRO_CSV_NAME

    tracks: list[MaestroTrack] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = row["split"].strip()
            if split not in VALID_SPLITS:
                raise ValueError(f"Unexpected split '{split}' in {csv_path}")

            midi_filename = row["midi_filename"].strip()
            midi_path = root / midi_filename
            if verify_files and not midi_path.is_file():
                raise FileNotFoundError(f"Missing MIDI file referenced by CSV: {midi_path}")

            tracks.append(
                MaestroTrack(
                    canonical_composer=row["canonical_composer"].strip(),
                    canonical_title=row["canonical_title"].strip(),
                    split=split,
                    year=int(row["year"]),
                    midi_filename=midi_filename,
                    duration=float(row["duration"]),
                    midi_path=midi_path,
                )
            )
    return tracks


def filter_tracks_by_split(tracks: Sequence[MaestroTrack], split: str) -> list[MaestroTrack]:
    """Filter MaestroTrack records by an official MAESTRO split name."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
    return [track for track in tracks if track.split == split]


def summarize_splits(tracks: Sequence[MaestroTrack]) -> dict[str, dict[str, int | float]]:
    """Compute track counts and total durations for each official split."""
    summary: dict[str, dict[str, int | float]] = {
        split: {"tracks": 0, "duration_sec": 0.0, "duration_hours": 0.0}
        for split in VALID_SPLITS
    }
    for track in tracks:
        bucket = summary[track.split]
        bucket["tracks"] = int(bucket["tracks"]) + 1
        bucket["duration_sec"] = float(bucket["duration_sec"]) + track.duration

    for bucket in summary.values():
        total_sec = float(bucket["duration_sec"])
        bucket["duration_sec"] = round(total_sec, 2)
        bucket["duration_hours"] = round(total_sec / 3600.0, 2)
    return summary
