"""Upload and download Nocturne token shards and checkpoints via Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

DEFAULT_DATA_REPO = os.environ.get("NOCTURNE_HF_DATA_REPO", "eramth/nocturne-dataset")
DEFAULT_MODEL_REPO = os.environ.get("NOCTURNE_HF_MODEL_REPO", "eramth/nocturne")
DEFAULT_TOKEN_DIR = "data/tokens_v3_multi"
DEFAULT_RUN_DIR = "checkpoints/nocturne"
DEFAULT_CKPT_SUBPATH = "nocturne"

TOKEN_SHARD_FILES = (
    "metadata.json",
    "corpus_report.json",
    "train.tokens.npy",
    "train.offsets.npy",
    "train.styles.npy",
    "validation.tokens.npy",
    "validation.offsets.npy",
    "validation.styles.npy",
    "test.tokens.npy",
    "test.offsets.npy",
    "test.styles.npy",
)
OPTIONAL_DATA_FILES = frozenset({"corpus_report.json"})

CKPT_COMPACT_FILES = ("best_inference.pt", "metrics.jsonl", "train.log")
CKPT_LATEST_FILE = "latest.pt"


def _import_hf() -> tuple[Any, Any, type[BaseException]]:
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub.utils import HfHubHTTPError
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed in this Python environment. "
            "Install it with `pip install huggingface-hub` or run via `scripts/remote_run.py`."
        ) from exc
    return HfApi, hf_hub_download, HfHubHTTPError


def _is_hf_not_found(exc: BaseException) -> bool:
    """Return True only when an HF Hub exception explicitly indicates a missing entry/repo (404)."""
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 404:
        return True
    return type(exc).__name__ in {
        "EntryNotFoundError",
        "RemoteEntryNotFoundError",
        "RepositoryNotFoundError",
    }


def _resolve_token(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit.strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    cache_path = Path.home() / ".cache" / "huggingface" / "token"
    if cache_path.is_file():
        cached = cache_path.read_text(encoding="utf-8").strip()
        if cached:
            return cached
    return None


def _require_token(explicit: str | None = None) -> str:
    token = _resolve_token(explicit)
    if not token:
        raise RuntimeError(
            "No Hugging Face token found. Set HF_TOKEN or save it to ~/.cache/huggingface/token."
        )
    return token


def _join_repo_path(prefix: str, filename: str) -> str:
    clean_prefix = prefix.strip("/")
    return f"{clean_prefix}/{filename}" if clean_prefix else filename


def _materialize_file(cached_path: Path, dest_path: Path, *, move_source: bool = False) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f".{dest_path.name}.part")
    tmp_path.unlink(missing_ok=True)
    if move_source:
        shutil.move(str(cached_path.resolve()), str(tmp_path))
    else:
        shutil.copy2(cached_path, tmp_path)
    tmp_path.chmod(0o644)
    os.replace(tmp_path, dest_path)


def _build_dataset_card(local_dir: Path) -> str:
    meta_path = local_dir / "metadata.json"
    stats_block = ""
    vocab_size: Any = "see metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vocab_size = meta.get("vocab_size", vocab_size)
            splits = meta.get("splits", {})
            rows: list[str] = []
            for split_name in ("train", "validation", "test"):
                info = splits.get(split_name)
                if not info:
                    continue
                rows.append(
                    f"| `{split_name}` | {info['num_sequences']:,} | "
                    f"{info['total_tokens']:,} | {info['avg_sequence_length']:,.1f} |"
                )
            if rows:
                stats_block = (
                    f"\n## Corpus Statistics (vocab_size={vocab_size})\n\n"
                    "| Split | Sequences | Total Tokens | Avg Tokens / Piece |\n"
                    "|---|---:|---:|---:|\n"
                    + "\n".join(rows)
                    + "\n"
                )
        except (OSError, json.JSONDecodeError, KeyError):
            stats_block = ""

    return f"""---
license: cc-by-nc-sa-4.0
task_categories:
  - audio-to-audio
  - text-generation
tags:
  - music
  - midi
  - piano
  - symbolic-music
  - nocturne
pretty_name: Nocturne Solo Piano Token Corpus
---

# Nocturne Solo Piano Token Corpus

Pre-tokenized, quality-filtered, and strictly deduplicated solo piano MIDI shards (`uint16` NumPy
arrays + `metadata.json`) built for training [Nocturne](https://github.com/CyberVy/nocturne)
autoregressive PianoTransformer models.
{stats_block}
## Format

- `*.tokens.npy`: contiguous `uint16` token ID stream (`vocab_size={vocab_size}`, canonical
  composers + compact pitch/velocity/duration/time-shift bins + static `LENGTH_*` piece buckets)
- `*.offsets.npy`: `int64` sequence boundary offsets into `*.tokens.npy`
- `*.styles.npy`: per-sequence style/composer token IDs
- `metadata.json`: tokenizer schema configuration and split statistics
- `corpus_report.json`: ingestion, quality filtering, and deduplication summary

## Attribution & License

This derived token corpus combines and transforms three open solo-piano MIDI datasets (filtered,
deduplicated, and tokenized into Nocturne's compact event format):

1. **MAESTRO v3.0.0** (Google Magenta) — licensed under **CC BY-NC-SA 4.0**
   (<https://magenta.tensorflow.org/datasets/maestro>)
2. **ATEPP v1.1 / v1.2** (Zhang et al., Queen Mary University of London) — licensed under
   **CC BY 4.0** (<https://doi.org/10.5281/zenodo.7182820>)
3. **Aria-MIDI v1** (`loubb/aria-midi`) — licensed under **CC BY-NC-SA 4.0**
   (<https://huggingface.co/datasets/loubb/aria-midi>)

In accordance with the ShareAlike terms of MAESTRO and Aria-MIDI, this combined dataset is
distributed under **CC BY-NC-SA 4.0** (non-commercial research and educational use with attribution).
"""


def _build_model_card(repo_id: str) -> str:
    return f"""---
license: cc-by-nc-sa-4.0
tags:
  - music
  - midi
  - piano
  - symbolic-music
  - transformer
  - pytorch
library_name: pytorch
---

# Nocturne PianoTransformer Checkpoints

Decoder-only PyTorch Transformer checkpoints (RoPE + RMSNorm + SwiGLU, 88-key expressive solo piano
with sustain pedal, velocity, micro-timing, composer conditioning, and piece-length
conditioning) trained with [Nocturne](https://github.com/CyberVy/nocturne).

## Repository Layout

Each training run lives in its own subdirectory (for example `large-ctx16384/`):

- `best_inference.pt`: compact FP16 inference weights (recommended for generation)
- `latest.pt`: full FP32 training checkpoint (model + optimizer + scaler) for seamless resume
- `metrics.jsonl` / `train.log`: training and validation loss curves

## License & Attribution

Checkpoints are trained on a combined solo-piano corpus derived from **MAESTRO v3.0.0**
(CC BY-NC-SA 4.0), **ATEPP v1.1/1.2** (CC BY 4.0), and **Aria-MIDI v1** (CC BY-NC-SA 4.0), and are
shared under **CC BY-NC-SA 4.0** for non-commercial research and creative exploration.

Repository: `{repo_id}`
"""


def cmd_push_data(args: argparse.Namespace) -> int:
    HfApi, _, _ = _import_hf()
    token = _require_token(args.token)
    local_dir = Path(args.local_dir)
    if not (local_dir / "metadata.json").is_file():
        raise RuntimeError(f"Token shards not found in {local_dir} (missing metadata.json)")

    missing = [
        name
        for name in TOKEN_SHARD_FILES
        if name not in OPTIONAL_DATA_FILES and not (local_dir / name).is_file()
    ]
    if missing:
        raise RuntimeError(f"Missing required shard files in {local_dir}: {', '.join(missing)}")

    present_files = [name for name in TOKEN_SHARD_FILES if (local_dir / name).is_file()]
    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )

    path_in_repo = args.path_in_repo.strip("/")
    print(
        f"Uploading {len(present_files)} corpus files from {local_dir} -> "
        f"datasets/{args.repo}/{path_in_repo or '(root)'}",
        flush=True,
    )
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=args.repo,
        repo_type="dataset",
        path_in_repo=path_in_repo,
        allow_patterns=present_files,
        commit_message=args.commit_message or f"Upload clean Nocturne token corpus ({len(present_files)} files)",
    )

    if not args.skip_readme:
        readme_text = _build_dataset_card(local_dir)
        with tempfile.TemporaryDirectory() as tmp_dir:
            readme_path = Path(tmp_dir) / "README.md"
            readme_path.write_text(readme_text, encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=args.repo,
                repo_type="dataset",
                commit_message="Update dataset card (CC BY-NC-SA 4.0 attribution)",
            )
    print(f"Dataset upload complete -> https://huggingface.co/datasets/{args.repo}", flush=True)
    return 0


def cmd_pull_data(args: argparse.Namespace) -> int:
    _, hf_hub_download, hf_http_error = _import_hf()
    token = _resolve_token(args.token)
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    path_in_repo = args.path_in_repo.strip("/")

    print(
        f"Downloading corpus from datasets/{args.repo}/{path_in_repo or '(root)'} -> {local_dir}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix=".hf_cache_", dir=local_dir) as tmp_cache:
        for filename in TOKEN_SHARD_FILES:
            remote_rel = _join_repo_path(path_in_repo, filename)
            dest_file = local_dir / filename
            if not args.force and dest_file.is_file() and dest_file.stat().st_size > 0:
                print(f"  [skip] {filename} (already present locally)", flush=True)
                continue
            try:
                cached = Path(
                    hf_hub_download(
                        repo_id=args.repo,
                        repo_type="dataset",
                        filename=remote_rel,
                        revision=args.revision,
                        token=token,
                        cache_dir=tmp_cache,
                    )
                )
            except hf_http_error as exc:
                if filename in OPTIONAL_DATA_FILES and _is_hf_not_found(exc):
                    print(f"  [skip] {filename} (optional, not found in repo)", flush=True)
                    continue
                raise RuntimeError(
                    f"Failed downloading {remote_rel} from {args.repo}: {exc}"
                ) from exc
            except OSError as exc:
                raise RuntimeError(
                    f"Failed downloading {remote_rel} from {args.repo}: {exc}"
                ) from exc
            _materialize_file(cached, dest_file, move_source=True)
            print(f"  [ok]   {filename} ({dest_file.stat().st_size / 1e6:.2f} MB)", flush=True)

    print(f"Dataset ready at {local_dir}", flush=True)
    return 0


def cmd_push_ckpt(args: argparse.Namespace) -> int:
    HfApi, _, _ = _import_hf()
    token = _require_token(args.token)
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        raise RuntimeError(f"Run directory not found: {run_dir}")

    wanted = list(CKPT_COMPACT_FILES)
    if args.include_latest:
        wanted.append(CKPT_LATEST_FILE)
    present_files = [name for name in wanted if (run_dir / name).is_file()]
    if not present_files:
        raise RuntimeError(f"No checkpoint/log files found in {run_dir} matching {wanted}")

    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )

    path_in_repo = args.path_in_repo.strip("/")
    print(
        f"Uploading {len(present_files)} checkpoint files from {run_dir} -> "
        f"{args.repo}/{path_in_repo or '(root)'}: {', '.join(present_files)}",
        flush=True,
    )
    api.upload_folder(
        folder_path=str(run_dir),
        repo_id=args.repo,
        repo_type="model",
        path_in_repo=path_in_repo,
        allow_patterns=present_files,
        commit_message=args.commit_message
        or f"Upload checkpoint {path_in_repo or run_dir.name} ({', '.join(present_files)})",
    )

    if args.write_readme or not api.file_exists(
        repo_id=args.repo, filename="README.md", repo_type="model"
    ):
        with tempfile.TemporaryDirectory() as tmp_dir:
            readme_path = Path(tmp_dir) / "README.md"
            readme_path.write_text(_build_model_card(args.repo), encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=args.repo,
                repo_type="model",
                commit_message="Add/update Nocturne model card",
            )
    print(f"Checkpoint upload complete -> https://huggingface.co/{args.repo}", flush=True)
    return 0


def cmd_pull_ckpt(args: argparse.Namespace) -> int:
    _, hf_hub_download, hf_http_error = _import_hf()
    token = _resolve_token(args.token)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path_in_repo = args.path_in_repo.strip("/")

    wanted = list(CKPT_COMPACT_FILES)
    if args.include_latest:
        wanted.append(CKPT_LATEST_FILE)

    print(
        f"Downloading checkpoint from {args.repo}/{path_in_repo or '(root)'} -> {run_dir}",
        flush=True,
    )
    pulled = 0
    with tempfile.TemporaryDirectory(prefix=".hf_cache_", dir=run_dir) as tmp_cache:
        for filename in wanted:
            remote_rel = _join_repo_path(path_in_repo, filename)
            dest_file = run_dir / filename
            if not args.force and dest_file.is_file() and dest_file.stat().st_size > 0:
                print(f"  [skip] {filename} (already present locally)", flush=True)
                pulled += 1
                continue
            try:
                cached = Path(
                    hf_hub_download(
                        repo_id=args.repo,
                        repo_type="model",
                        filename=remote_rel,
                        revision=args.revision,
                        token=token,
                        cache_dir=tmp_cache,
                    )
                )
            except hf_http_error as exc:
                if _is_hf_not_found(exc):
                    print(f"  [skip] {filename} (not available in repo)", flush=True)
                    continue
                raise RuntimeError(
                    f"Failed downloading {remote_rel} from {args.repo}: {exc}"
                ) from exc
            except OSError as exc:
                raise RuntimeError(
                    f"Failed downloading {remote_rel} from {args.repo}: {exc}"
                ) from exc
            _materialize_file(cached, dest_file, move_source=True)
            print(f"  [ok]   {filename} ({dest_file.stat().st_size / 1e6:.2f} MB)", flush=True)
            pulled += 1

    if pulled == 0:
        if args.allow_missing:
            print(
                f"No remote checkpoint found at {args.repo}/{path_in_repo or '(root)'}; "
                "starting fresh.",
                flush=True,
            )
            return 0
        raise RuntimeError(
            f"No checkpoint files downloaded from {args.repo}/{path_in_repo or '(root)'}"
        )
    print(f"Checkpoint ready at {run_dir}", flush=True)
    return 0


def _checkpoint_snapshot(
    run_dir: Path, watched_files: tuple[str, ...]
) -> tuple[tuple[str, int, int], ...]:
    snap: list[tuple[str, int, int]] = []
    for name in watched_files:
        path = run_dir / name
        if path.is_file():
            st = path.stat()
            snap.append((name, st.st_mtime_ns, st.st_size))
    return tuple(snap)


def cmd_watch_ckpt(args: argparse.Namespace) -> int:
    """Poll run_dir and push updated checkpoints directly to HF Hub."""
    _import_hf()
    _require_token(args.token)
    run_dir = Path(args.run_dir)
    watched_files = (
        ("best_inference.pt", CKPT_LATEST_FILE) if args.include_latest else ("best_inference.pt",)
    )
    poll_interval = max(5.0, float(args.poll_interval))
    settle_seconds = max(0.0, float(args.settle_seconds))

    last_snap = _checkpoint_snapshot(run_dir, watched_files)
    print(
        f"[{time.strftime('%H:%M:%S')}] Watching {run_dir} -> "
        f"{args.repo}/{args.path_in_repo.strip('/') or '(root)'} "
        f"(files={', '.join(watched_files)}, poll={poll_interval:.0f}s)",
        flush=True,
    )

    push_args = argparse.Namespace(
        repo=args.repo,
        run_dir=str(run_dir),
        path_in_repo=args.path_in_repo,
        include_latest=args.include_latest,
        private=args.private,
        write_readme=False,
        commit_message=None,
        token=args.token,
    )

    try:
        while True:
            time.sleep(poll_interval)
            cur_snap = _checkpoint_snapshot(run_dir, watched_files)
            if not cur_snap or cur_snap == last_snap:
                continue
            if settle_seconds > 0:
                time.sleep(settle_seconds)
                settled_snap = _checkpoint_snapshot(run_dir, watched_files)
                if settled_snap != cur_snap:
                    continue
            print(
                f"[{time.strftime('%H:%M:%S')}] Checkpoint updated; pushing to HF...",
                flush=True,
            )
            try:
                cmd_push_ckpt(push_args)
            except Exception as exc:
                print(
                    f"[{time.strftime('%H:%M:%S')}] HF upload failed ({exc}); will retry.",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            last_snap = cur_snap
    except KeyboardInterrupt:
        print(f"[{time.strftime('%H:%M:%S')}] Stopped watching {run_dir}.", flush=True)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync Nocturne token shards and checkpoints with Hugging Face Hub."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_push_data = sub.add_parser("push-data", help="Upload clean token shards to a HF dataset repo.")
    p_push_data.add_argument("--repo", default=DEFAULT_DATA_REPO)
    p_push_data.add_argument("--local-dir", default=DEFAULT_TOKEN_DIR)
    p_push_data.add_argument("--path-in-repo", default="")
    p_push_data.add_argument("--private", action="store_true")
    p_push_data.add_argument("--skip-readme", action="store_true")
    p_push_data.add_argument("--commit-message", default=None)
    p_push_data.add_argument("--token", default=None)
    p_push_data.set_defaults(func=cmd_push_data)

    p_pull_data = sub.add_parser("pull-data", help="Download token shards from a HF dataset repo.")
    p_pull_data.add_argument("--repo", default=DEFAULT_DATA_REPO)
    p_pull_data.add_argument("--local-dir", default=DEFAULT_TOKEN_DIR)
    p_pull_data.add_argument("--path-in-repo", default="")
    p_pull_data.add_argument("--revision", default=None)
    p_pull_data.add_argument("--force", action="store_true")
    p_pull_data.add_argument("--token", default=None)
    p_pull_data.set_defaults(func=cmd_pull_data)

    p_push_ckpt = sub.add_parser("push-ckpt", help="Upload run checkpoints/logs to a HF model repo.")
    p_push_ckpt.add_argument("--repo", default=DEFAULT_MODEL_REPO)
    p_push_ckpt.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_push_ckpt.add_argument("--path-in-repo", default=DEFAULT_CKPT_SUBPATH)
    p_push_ckpt.add_argument("--include-latest", action="store_true")
    p_push_ckpt.add_argument("--private", action="store_true")
    p_push_ckpt.add_argument("--write-readme", action="store_true")
    p_push_ckpt.add_argument("--commit-message", default=None)
    p_push_ckpt.add_argument("--token", default=None)
    p_push_ckpt.set_defaults(func=cmd_push_ckpt)

    p_pull_ckpt = sub.add_parser("pull-ckpt", help="Download run checkpoints/logs from a HF model repo.")
    p_pull_ckpt.add_argument("--repo", default=DEFAULT_MODEL_REPO)
    p_pull_ckpt.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_pull_ckpt.add_argument("--path-in-repo", default=DEFAULT_CKPT_SUBPATH)
    p_pull_ckpt.add_argument("--include-latest", action="store_true")
    p_pull_ckpt.add_argument("--revision", default=None)
    p_pull_ckpt.add_argument("--force", action="store_true")
    p_pull_ckpt.add_argument(
        "--allow-missing",
        action="store_true",
        help="Return exit code 0 if no remote checkpoint exists yet (fresh run).",
    )
    p_pull_ckpt.add_argument("--token", default=None)
    p_pull_ckpt.set_defaults(func=cmd_pull_ckpt)

    p_watch_ckpt = sub.add_parser(
        "watch-ckpt",
        help="Watch a local run dir and push updated checkpoints directly to a HF model repo.",
    )
    p_watch_ckpt.add_argument("--repo", default=DEFAULT_MODEL_REPO)
    p_watch_ckpt.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_watch_ckpt.add_argument("--path-in-repo", default=DEFAULT_CKPT_SUBPATH)
    p_watch_ckpt.add_argument("--include-latest", action="store_true")
    p_watch_ckpt.add_argument("--private", action="store_true")
    p_watch_ckpt.add_argument("--poll-interval", type=float, default=30.0)
    p_watch_ckpt.add_argument("--settle-seconds", type=float, default=3.0)
    p_watch_ckpt.add_argument("--token", default=None)
    p_watch_ckpt.set_defaults(func=cmd_watch_ckpt)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
