"""Idempotently download and extract MAESTRO v3, ATEPP 1.1/1.2, and Aria-MIDI v1 unique."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from nocturne.data.maestro import download_maestro

ATEPP_ZIP_URL = "https://zenodo.org/api/records/7182820/files/ATEPP-1.1.zip/content"
ATEPP_META_12_URL = (
    "https://raw.githubusercontent.com/tangjjbetsy/ATEPP/master/ATEPP-metadata-1.2.csv"
)
ARIA_UNIQUE_TAR_URL = (
    "https://huggingface.co/datasets/loubb/aria-midi/resolve/main/"
    "aria-midi-v1-unique-ext.tar.gz?download=true"
)


def _download_file(url: str, dest: Path, *, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        print(f"  [skip] already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest

    part = dest.with_name(dest.name + ".part")
    if force and part.exists():
        part.unlink()

    curl_bin = shutil.which("curl")
    if curl_bin is not None:
        cmd = [
            curl_bin,
            "-fL",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "-C",
            "-",
            "-sS",
            "-o",
            str(part),
            url,
        ]
        print(f"  [curl] {url} -> {dest}", flush=True)
        subprocess.run(cmd, check=True)
    else:
        print(f"  [urllib] {url} -> {dest}", flush=True)
        with urllib.request.urlopen(url) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)

    if not part.is_file() or part.stat().st_size == 0:
        raise RuntimeError(f"Downloaded empty file from {url}")
    os.replace(part, dest)
    print(f"  [ok]   {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def download_atepp(
    atepp_dir: Path,
    *,
    zip_url: str = ATEPP_ZIP_URL,
    meta_url: str = ATEPP_META_12_URL,
    force: bool = False,
    remove_archive: bool = False,
) -> Path:
    """Download ATEPP v1.1 MIDI zip and v1.2 metadata CSV into ``atepp_dir``."""
    atepp_dir.mkdir(parents=True, exist_ok=True)
    meta_dest = atepp_dir / "ATEPP-metadata-1.2.csv"
    _download_file(meta_url, meta_dest, force=force)

    marker = atepp_dir / ".atepp_extracted"
    if not marker.is_file() or force:
        zip_path = atepp_dir / "ATEPP-1.1.zip"
        _download_file(zip_url, zip_path, force=force)
        print(f"  [unzip] extracting {zip_path} -> {atepp_dir} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(atepp_dir)
        marker.write_text("ok\n", encoding="utf-8")
        if remove_archive:
            zip_path.unlink(missing_ok=True)
    else:
        print(f"  [skip] ATEPP already extracted in {atepp_dir}", flush=True)
    return atepp_dir


def download_aria(
    aria_dir: Path,
    *,
    tar_url: str = ARIA_UNIQUE_TAR_URL,
    force: bool = False,
    remove_archive: bool = False,
) -> Path:
    """Download and extract Aria-MIDI v1 unique subset into ``aria_dir``."""
    aria_dir.mkdir(parents=True, exist_ok=True)
    marker = aria_dir / ".aria_extracted"
    if not marker.is_file() or force:
        tar_path = aria_dir / "aria-midi-v1-unique-ext.tar.gz"
        _download_file(tar_url, tar_path, force=force)
        print(f"  [untar] extracting {tar_path} -> {aria_dir} ...", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            try:
                tf.extractall(aria_dir, filter="data")
            except TypeError:
                tf.extractall(aria_dir)
        marker.write_text("ok\n", encoding="utf-8")
        if remove_archive:
            tar_path.unlink(missing_ok=True)
    else:
        print(f"  [skip] Aria-MIDI already extracted in {aria_dir}", flush=True)
    return aria_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idempotently download MAESTRO v3, ATEPP 1.1/1.2, and Aria-MIDI v1 unique."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/tmp/nocturne_raw"),
        help="Root directory for raw downloaded corpora (default: /tmp/nocturne_raw).",
    )
    parser.add_argument("--skip-maestro", action="store_true", help="Skip MAESTRO download.")
    parser.add_argument("--skip-atepp", action="store_true", help="Skip ATEPP download.")
    parser.add_argument("--skip-aria", action="store_true", help="Skip Aria-MIDI download.")
    parser.add_argument(
        "--remove-archives",
        action="store_true",
        help="Delete .zip / .tar.gz archives right after extraction to save disk space.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if files already exist.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_dir = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_maestro:
        print("=== [1/3] MAESTRO v3.0.0 ===", flush=True)
        maestro_root = download_maestro(raw_dir / "maestro", force=args.force)
        print(f"  MAESTRO ready at {maestro_root}", flush=True)

    if not args.skip_atepp:
        print("=== [2/3] ATEPP 1.1 MIDI + 1.2 Metadata ===", flush=True)
        atepp_root = download_atepp(
            raw_dir / "atepp",
            force=args.force,
            remove_archive=args.remove_archives,
        )
        print(f"  ATEPP ready at {atepp_root}", flush=True)

    if not args.skip_aria:
        print("=== [3/3] Aria-MIDI v1 unique ===", flush=True)
        aria_root = download_aria(
            raw_dir / "aria",
            force=args.force,
            remove_archive=args.remove_archives,
        )
        print(f"  Aria-MIDI ready at {aria_root}", flush=True)

    print("All requested corpora ready.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
