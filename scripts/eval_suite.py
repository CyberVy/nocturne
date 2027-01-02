"""Parallel multi-GPU generation, objective evaluation, and MP3 preview rendering suite."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from nocturne.metrics import MetricThresholds, evaluate_midi_paths, format_metrics_table
from nocturne.render import (
    DEFAULT_LOCAL_SOUNDFONT_DIR,
    RenderConfig,
    find_default_soundfont,
    render_midi_to_wav,
)
from nocturne.tokenizer import resolve_length_name


@dataclass(frozen=True)
class SampleSpec:
    """Single sample specification for batch long-context evaluation."""

    name: str
    style: str
    length: str
    cfg_scale: float
    cfg_max_tokens: int | None
    seed: int
    temperature: float = 0.92
    top_p: float = 0.95
    repetition_penalty: float = 1.05
    max_consecutive_time_shifts: int = 4
    min_new_tokens: int = 0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 8
    dry_penalty_last_n: int = 2048


LENGTH_BUCKET_BOUNDS_SEC: dict[str, tuple[float, float]] = {
    "short": (0.0, 180.0),
    "medium": (180.0, 360.0),
    "long": (360.0, 600.0),
    "epic": (600.0, float("inf")),
}

DEFAULT_EVAL_SUITE: tuple[SampleSpec, ...] = (
    # Core composers on LENGTH_MEDIUM with prefix-only decaying CFG
    SampleSpec("chopin_medium_pcfg_s42", "chopin", "medium", 1.3, 256, 42),
    SampleSpec("chopin_medium_pcfg_s101", "chopin", "medium", 1.3, 256, 101, temperature=0.90),
    SampleSpec("debussy_medium_pcfg_s202", "debussy", "medium", 1.3, 256, 202),
    SampleSpec("rachmaninoff_medium_pcfg_s303", "rachmaninoff", "medium", 1.3, 256, 303),
    SampleSpec("liszt_medium_pcfg_s404", "liszt", "medium", 1.3, 256, 404),
    SampleSpec("beethoven_medium_pcfg_s505", "beethoven", "medium", 1.3, 256, 505),
    # cfg=1.0 baselines on LENGTH_MEDIUM
    SampleSpec("chopin_medium_cfg1_s708", "chopin", "medium", 1.0, None, 708),
    SampleSpec("uncond_medium_cfg1_s707", "uncond", "medium", 1.0, None, 707),
    # Multi-bucket adherence: SHORT and LONG
    SampleSpec("chopin_short_pcfg_s606", "chopin", "short", 1.3, 256, 606),
    SampleSpec("debussy_short_cfg1_s607", "debussy", "short", 1.0, None, 607),
    SampleSpec("beethoven_long_pcfg_s808", "beethoven", "long", 1.3, 256, 808),
    SampleSpec("chopin_long_cfg1_s809", "chopin", "long", 1.0, None, 809),
)

_SAMPLE_LINE_RE = re.compile(
    r"\[1/1\]\s+(?P<tokens>\d+)\s+tokens,\s+(?P<dur>[0-9.]+)s\s+\((?P<stop>EOS|cutoff)\)"
)


def _detect_gpu_ids(explicit_gpus: str | None) -> list[str | None]:
    if explicit_gpus is not None:
        if explicit_gpus.strip().lower() == "cpu":
            return ["cpu"]
        ids = [item.strip() for item in explicit_gpus.split(",") if item.strip()]
        return ids or [None]
    try:
        import torch

        count = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except ImportError:
        count = 0
    if count > 0:
        return [str(i) for i in range(count)]
    return [None]


def _load_specs(spec_json: Path | None) -> list[SampleSpec]:
    if spec_json is None:
        return list(DEFAULT_EVAL_SUITE)
    payload = json.loads(spec_json.read_text(encoding="utf-8"))
    return [SampleSpec(**item) for item in payload]


def _parse_generation_output(stdout: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for line in stdout.splitlines():
        match = _SAMPLE_LINE_RE.search(line)
        if match:
            parsed["generated_tokens"] = int(match.group("tokens"))
            parsed["generated_duration_sec"] = float(match.group("dur"))
            parsed["stop_reason"] = match.group("stop")
    return parsed


def _run_gpu_worker(
    gpu_id: str | None,
    specs: list[SampleSpec],
    *,
    checkpoint: Path,
    output_dir: Path,
    max_new_tokens: int,
    skip_existing: bool,
) -> dict[str, dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    if gpu_id == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        device_arg = "cpu"
        log_path = output_dir / "gen_cpu.log"
    elif gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        device_arg = "cuda"
        log_path = output_dir / f"gen_gpu{gpu_id}.log"
    else:
        device_arg = "auto"
        log_path = output_dir / "gen_cpu.log"

    results: dict[str, dict[str, Any]] = {}
    with log_path.open("a", encoding="utf-8") as log_file:
        for spec in specs:
            midi_path = output_dir / f"{spec.name}.mid"
            meta: dict[str, Any] = {
                **asdict(spec),
                "midi_file": midi_path.name,
                "gpu": gpu_id,
            }
            if skip_existing and midi_path.is_file():
                meta["skipped"] = True
                results[midi_path.name] = meta
                continue

            cmd = [
                sys.executable,
                "scripts/generate.py",
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(midi_path),
                "--style",
                spec.style,
                "--length",
                spec.length,
                "--cfg-scale",
                str(spec.cfg_scale),
                "--max-new-tokens",
                str(max_new_tokens),
                "--temperature",
                str(spec.temperature),
                "--top-p",
                str(spec.top_p),
                "--repetition-penalty",
                str(spec.repetition_penalty),
                "--max-consecutive-time-shifts",
                str(spec.max_consecutive_time_shifts),
                "--seed",
                str(spec.seed),
                "--device",
                device_arg,
            ]
            if spec.cfg_max_tokens is not None:
                cmd.extend(["--cfg-max-tokens", str(spec.cfg_max_tokens)])
            if spec.min_new_tokens > 0:
                cmd.extend(["--min-new-tokens", str(spec.min_new_tokens)])
            if spec.dry_multiplier > 0.0:
                cmd.extend(
                    [
                        "--dry-multiplier",
                        str(spec.dry_multiplier),
                        "--dry-base",
                        str(spec.dry_base),
                        "--dry-allowed-length",
                        str(spec.dry_allowed_length),
                        "--dry-penalty-last-n",
                        str(spec.dry_penalty_last_n),
                    ]
                )

            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            log_file.write(proc.stdout)
            if proc.stderr:
                log_file.write(proc.stderr)
            log_file.flush()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Generation failed for {spec.name} on GPU {gpu_id} "
                    f"(exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                )

            meta.update(_parse_generation_output(proc.stdout))
            stop = meta.get("stop_reason", "?")
            dur = meta.get("generated_duration_sec", 0.0)
            toks = meta.get("generated_tokens", 0)
            print(
                f"[gpu={gpu_id}] {spec.name}: {toks} tok, {dur:.1f}s ({stop})",
                flush=True,
            )
            results[midi_path.name] = meta
    return results


def _bucket_adherence(length_bucket: str, duration_sec: float) -> bool | None:
    try:
        canonical = resolve_length_name(length_bucket).lower().removeprefix("length_")
    except ValueError:
        canonical = length_bucket.strip().lower()
    bounds = LENGTH_BUCKET_BOUNDS_SEC.get(canonical)
    if bounds is None:
        return None
    low, high = bounds
    return low <= duration_sec < high


def _render_mp3_previews(
    midi_paths: list[Path],
    *,
    soundfont: Path | None,
    soundfont_dir: Path,
    mp3_bitrate: str,
    keep_wav: bool,
) -> list[Path]:
    sfz = soundfont or find_default_soundfont(soundfont_dir=soundfont_dir)
    if sfz is None:
        raise FileNotFoundError(
            "No SFZ instrument found for MP3 rendering; pass --soundfont or place a .sfz "
            "instrument under data/soundfonts/."
        )
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found in PATH for MP3 encoding")

    print(f"Rendering {len(midi_paths)} MIDI files with sfizz: {sfz}", flush=True)
    render_cfg = RenderConfig(soundfont_path=sfz)
    mp3_paths: list[Path] = []
    for midi_path in midi_paths:
        wav_path = midi_path.with_suffix(".wav")
        mp3_path = midi_path.with_suffix(".mp3")
        render_midi_to_wav(midi_path, wav_path, config=render_cfg)
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                mp3_bitrate,
                str(mp3_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed for {wav_path}: {proc.stderr.strip()}")
        if not keep_wav:
            wav_path.unlink(missing_ok=True)
        print(f"  rendered -> {mp3_path.name}", flush=True)
        mp3_paths.append(mp3_path)
    return mp3_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run multi-GPU long-context generation, evaluation, and MP3 rendering."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint (.pt) path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--spec-json",
        type=Path,
        default=None,
        help=(
            f"Optional JSON file defining custom SampleSpec list "
            f"(default: built-in {len(DEFAULT_EVAL_SUITE)}-sample suite)."
        ),
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU IDs, or 'cpu' to force CPU inference (default: auto-detect CUDA GPUs).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=12280,
        help="Max new tokens per sample (default: 12280).",
    )
    parser.add_argument(
        "--min-new-tokens",
        type=int,
        default=None,
        help="Optional suite-wide override for --min-new-tokens on every sample.",
    )
    parser.add_argument(
        "--dry-multiplier",
        type=float,
        default=None,
        help="Optional suite-wide override for --dry-multiplier on every sample.",
    )
    parser.add_argument(
        "--dry-base",
        type=float,
        default=None,
        help="Optional suite-wide override for --dry-base on every sample.",
    )
    parser.add_argument(
        "--dry-allowed-length",
        type=int,
        default=None,
        help="Optional suite-wide override for --dry-allowed-length on every sample.",
    )
    parser.add_argument(
        "--dry-penalty-last-n",
        type=int,
        default=None,
        help="Optional suite-wide override for --dry-penalty-last-n on every sample.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip generating MIDI files that already exist in --output-dir.",
    )
    parser.add_argument(
        "--render-mp3",
        action="store_true",
        help="Render generated MIDI files to MP3 previews via sfizz + ffmpeg.",
    )
    parser.add_argument("--soundfont", type=Path, default=None, help="Optional .sfz path.")
    parser.add_argument(
        "--soundfont-dir",
        type=Path,
        default=DEFAULT_LOCAL_SOUNDFONT_DIR,
        help=f"SFZ instrument directory (default: {DEFAULT_LOCAL_SOUNDFONT_DIR}).",
    )
    parser.add_argument("--mp3-bitrate", default="256k", help="MP3 bitrate (default: 256k).")
    parser.add_argument("--keep-wav", action="store_true", help="Keep intermediate .wav files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    specs = _load_specs(args.spec_json)
    overrides = {
        key: value
        for key, value in (
            ("min_new_tokens", args.min_new_tokens),
            ("dry_multiplier", args.dry_multiplier),
            ("dry_base", args.dry_base),
            ("dry_allowed_length", args.dry_allowed_length),
            ("dry_penalty_last_n", args.dry_penalty_last_n),
        )
        if value is not None
    }
    if overrides:
        specs = [replace(spec, **overrides) for spec in specs]
    gpu_ids = _detect_gpu_ids(args.gpus)
    shards: list[list[SampleSpec]] = [[] for _ in gpu_ids]
    for idx, spec in enumerate(specs):
        shards[idx % len(gpu_ids)].append(spec)

    print(
        f"Running {len(specs)} sample(s) across {len(gpu_ids)} worker(s) {gpu_ids} "
        f"-> {args.output_dir}",
        flush=True,
    )

    gen_meta: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        futures = [
            pool.submit(
                _run_gpu_worker,
                gpu_id,
                worker_specs,
                checkpoint=args.checkpoint,
                output_dir=args.output_dir,
                max_new_tokens=args.max_new_tokens,
                skip_existing=args.skip_existing,
            )
            for gpu_id, worker_specs in zip(gpu_ids, shards)
            if worker_specs
        ]
        for fut in futures:
            gen_meta.update(fut.result())

    thresholds = MetricThresholds()
    per_file, summary = evaluate_midi_paths(
        [args.output_dir],
        recursive=False,
        thresholds=thresholds,
    )
    print("\n" + format_metrics_table(per_file, summary), flush=True)

    eos_count = 0
    tracked_stop = 0
    bucket_stats: dict[str, dict[str, Any]] = {}
    enriched_files: list[dict[str, Any]] = []
    for item in per_file:
        row = item.to_dict()
        meta = gen_meta.get(item.name, {})
        if meta:
            row["generation"] = meta
            stop = meta.get("stop_reason")
            if stop in ("EOS", "cutoff"):
                tracked_stop += 1
                if stop == "EOS":
                    eos_count += 1
            bucket = meta.get("length")
            if bucket:
                in_bucket = _bucket_adherence(bucket, item.duration_sec)
                row["in_target_bucket"] = in_bucket
                stats = bucket_stats.setdefault(
                    bucket,
                    {
                        "total": 0,
                        "tracked_stop": 0,
                        "eos": 0,
                        "in_bucket": 0,
                        "durations_sec": [],
                    },
                )
                stats["total"] += 1
                if stop in ("EOS", "cutoff"):
                    stats["tracked_stop"] += 1
                    if stop == "EOS":
                        stats["eos"] += 1
                if in_bucket:
                    stats["in_bucket"] += 1
                stats["durations_sec"].append(round(item.duration_sec, 1))
        enriched_files.append(row)

    report = {
        "checkpoint": str(args.checkpoint),
        "thresholds": asdict(thresholds),
        "summary": {
            **summary.to_dict(),
            "eos_count": eos_count,
            "tracked_stop_count": tracked_stop,
            "eos_rate": (eos_count / tracked_stop) if tracked_stop > 0 else None,
            "by_length_bucket": bucket_stats,
        },
        "files": enriched_files,
    }
    report_path = args.output_dir / "metrics_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote JSON report: {report_path}", flush=True)
    if tracked_stop > 0:
        print(
            f"Organic EOS: {eos_count}/{tracked_stop} ({100.0 * eos_count / tracked_stop:.1f}%) | "
            f"Buckets: {json.dumps(bucket_stats)}",
            flush=True,
        )

    if args.render_mp3:
        midi_paths = sorted(args.output_dir.glob("*.mid"))
        _render_mp3_previews(
            midi_paths,
            soundfont=args.soundfont,
            soundfont_dir=args.soundfont_dir,
            mp3_bitrate=args.mp3_bitrate,
            keep_wav=args.keep_wav,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
