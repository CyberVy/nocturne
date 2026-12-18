"""Unit tests for MAESTRO v3.0.0 metadata parsing and idempotent downloader."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from nocturne.data.maestro import (
    MAESTRO_ARCHIVE_NAME,
    MAESTRO_CSV_NAME,
    MAESTRO_DIR_NAME,
    download_maestro,
    filter_tracks_by_split,
    load_maestro_metadata,
    resolve_maestro_root,
    summarize_splits,
)

FIXTURE_CSV = """canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration
"Frédéric Chopin","Nocturne in E-flat Major, Op. 9, No. 2",train,2018,2018/chopin.midi,2018/chopin.wav,265.5
"Franz Liszt","Liebestraum No. 3",validation,2017,2017/liszt.midi,2017/liszt.wav,290.0
"Claude Debussy","Clair de Lune",test,2015,2015/debussy.midi,2015/debussy.wav,310.25
"Ludwig van Beethoven","Sonata No. 14, Op. 27, No. 2",train,2014,2014/beethoven.midi,2014/beethoven.wav,840.0
"""


def _write_fixture_dataset(root: Path, create_midi_files: bool = True) -> Path:
    dataset_dir = root / MAESTRO_DIR_NAME
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / MAESTRO_CSV_NAME).write_text(FIXTURE_CSV, encoding="utf-8")
    if create_midi_files:
        for rel in (
            "2018/chopin.midi",
            "2017/liszt.midi",
            "2015/debussy.midi",
            "2014/beethoven.midi",
        ):
            target = dataset_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"MThd")
    return dataset_dir


def test_load_maestro_metadata_and_split_filtering(tmp_path: Path) -> None:
    dataset_dir = _write_fixture_dataset(tmp_path, create_midi_files=True)

    assert resolve_maestro_root(tmp_path) == dataset_dir
    assert resolve_maestro_root(dataset_dir) == dataset_dir

    tracks = load_maestro_metadata(tmp_path, verify_files=True)
    assert len(tracks) == 4
    assert tracks[0].canonical_composer == "Frédéric Chopin"
    assert tracks[0].canonical_title == "Nocturne in E-flat Major, Op. 9, No. 2"
    assert tracks[0].year == 2018
    assert tracks[0].duration == pytest.approx(265.5)
    assert tracks[0].midi_path == dataset_dir / "2018/chopin.midi"

    assert len(filter_tracks_by_split(tracks, "train")) == 2
    assert len(filter_tracks_by_split(tracks, "validation")) == 1
    assert len(filter_tracks_by_split(tracks, "test")) == 1

    with pytest.raises(ValueError, match="Invalid split"):
        filter_tracks_by_split(tracks, "dev")

    summary = summarize_splits(tracks)
    assert summary["train"]["tracks"] == 2
    assert summary["train"]["duration_sec"] == pytest.approx(1105.5)
    assert summary["validation"]["tracks"] == 1
    assert summary["test"]["tracks"] == 1


def test_verify_files_raises_when_midi_missing(tmp_path: Path) -> None:
    _write_fixture_dataset(tmp_path, create_midi_files=False)

    tracks = load_maestro_metadata(tmp_path, verify_files=False)
    assert len(tracks) == 4

    with pytest.raises(FileNotFoundError, match="Missing MIDI file"):
        load_maestro_metadata(tmp_path, verify_files=True)


def test_download_maestro_is_idempotent_and_extracts_existing_zip(tmp_path: Path) -> None:
    archive_path = tmp_path / MAESTRO_ARCHIVE_NAME
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr(f"{MAESTRO_DIR_NAME}/{MAESTRO_CSV_NAME}", FIXTURE_CSV)
        zf.writestr(f"{MAESTRO_DIR_NAME}/2018/chopin.midi", b"MThd")
        zf.writestr(f"{MAESTRO_DIR_NAME}/2017/liszt.midi", b"MThd")
        zf.writestr(f"{MAESTRO_DIR_NAME}/2015/debussy.midi", b"MThd")
        zf.writestr(f"{MAESTRO_DIR_NAME}/2014/beethoven.midi", b"MThd")

    # Should extract from existing archive without hitting the network.
    root = download_maestro(tmp_path, url="http://127.0.0.1:0/should-not-be-called")
    assert root == tmp_path / MAESTRO_DIR_NAME
    assert len(load_maestro_metadata(root, verify_files=True)) == 4

    # Subsequent call should skip both download and extraction even if archive is deleted.
    archive_path.unlink()
    root_again = download_maestro(tmp_path, url="http://127.0.0.1:0/should-not-be-called")
    assert root_again == root
