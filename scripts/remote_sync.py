"""Check remote rexec training progress and back up checkpoints/logs locally."""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_COMPACT_FILES = ("metrics.jsonl", "train.log", "best_inference.pt")
DEFAULT_LATEST_FILE = "latest.pt"


def _run_cmd(cmd: list[str], timeout: int = 300) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out after {timeout}s"


def _require_rexec() -> str:
    rexec_bin = shutil.which("rexec")
    if rexec_bin is None:
        raise RuntimeError("rexec CLI not found in PATH")
    return rexec_bin


def _inspect_task(rexec_bin: str, task_id: str, tail: int) -> None:
    print(f"=== TASK STATUS ({task_id}) ===")
    code, out, err = _run_cmd([rexec_bin, "task", "status", task_id], timeout=30)
    print(out if code == 0 else (err or out or f"exit {code}"))

    if tail > 0:
        print(f"\n=== TASK LOGS (tail {tail}) ===")
        code, out, err = _run_cmd(
            [rexec_bin, "task", "logs", "--tail", str(tail), task_id],
            timeout=30,
        )
        print(out if code == 0 else (err or out or f"exit {code}"))


def _inspect_gpu(rexec_bin: str) -> None:
    print("\n=== REMOTE GPU ===")
    cmd = "nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv"
    code, out, err = _run_cmd([rexec_bin, "exec", cmd], timeout=30)
    print(out if code == 0 else (err or out or f"exit {code}"))


def _probe_remote_files(
    rexec_bin: str, remote_run_dir: str, filenames: list[str]
) -> dict[str, dict[str, int]]:
    quoted_dir = shlex.quote(remote_run_dir)
    quoted_files = " ".join(shlex.quote(name) for name in filenames)
    probe_cmd = (
        f"cd {quoted_dir} 2>/dev/null || exit 0; "
        f"for f in {quoted_files}; do "
        f'if [ -f "$f" ]; then stat -c \'%n %s %Y\' "$f"; fi; '
        f"done"
    )
    code, out, err = _run_cmd([rexec_bin, "exec", probe_cmd], timeout=30)
    if code != 0:
        raise RuntimeError(f"Failed probing remote files ({code}): {err or out}")

    found: dict[str, dict[str, int]] = {}
    for line in out.splitlines():
        parts = line.strip().split()
        if len(parts) == 3:
            name, size_str, mtime_str = parts
            found[name] = {"size": int(size_str), "mtime": int(mtime_str)}
    return found


def _load_sync_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_sync_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(state_path)


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _sync_files(
    rexec_bin: str,
    remote_run_dir: str,
    local_run_dir: Path,
    filenames: list[str],
    *,
    force: bool,
    dry_run: bool,
    pull_timeout: int,
) -> None:
    print(f"\n=== BACKUP SYNC ({remote_run_dir} -> {local_run_dir}) ===")
    remote_files = _probe_remote_files(rexec_bin, remote_run_dir, filenames)
    if not remote_files:
        print("No matching files found on remote yet.")
        return

    local_run_dir.mkdir(parents=True, exist_ok=True)
    state_path = local_run_dir / ".sync_state.json"
    state = _load_sync_state(state_path)

    for name in filenames:
        info = remote_files.get(name)
        if info is None:
            print(f"  [skip] {name} (not yet created on remote)")
            continue

        local_file = local_run_dir / name
        prev = state.get(name)
        unchanged = (
            not force
            and prev == info
            and local_file.is_file()
            and local_file.stat().st_size == info["size"]
        )
        size_label = _format_size(info["size"])
        if unchanged:
            print(f"  [ok]   {name} ({size_label}, unchanged)")
            continue

        remote_path = f"{remote_run_dir.rstrip('/')}/{name}"
        if dry_run:
            print(f"  [plan] pull {remote_path} -> {local_file} ({size_label})")
            continue

        tmp_file = local_run_dir / f".{name}.part"
        code, out, err = _run_cmd(
            [rexec_bin, "pull", "-f", remote_path, str(tmp_file)],
            timeout=pull_timeout,
        )
        if code != 0:
            tmp_file.unlink(missing_ok=True)
            raise RuntimeError(f"Failed pulling {remote_path} ({code}): {err or out}")
        tmp_file.replace(local_file)
        state[name] = info
        _save_sync_state(state_path, state)
        print(f"  [sync] {name} ({size_label})")


def _summarize_metrics(local_run_dir: Path) -> None:
    metrics_path = local_run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        return
    last_train: dict[str, Any] | None = None
    last_eval: dict[str, Any] | None = None
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("type") == "train":
            last_train = row
        elif row.get("type") == "eval":
            last_eval = row

    if last_train or last_eval:
        print("\n=== LOCAL METRICS SUMMARY ===")
        if last_train:
            print(
                f"  latest train: step={last_train['step']} loss={last_train['loss']:.4f} "
                f"lr={last_train['lr']:.2e} tok/s={last_train['tokens_per_sec']:.0f}"
            )
        if last_eval:
            print(
                f"  latest eval:  step={last_eval['step']} val_loss={last_eval['val_loss']:.4f} "
                f"val_ppl={last_eval['val_ppl']:.2f} best={last_eval['best_val_loss']:.4f}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect a remote rexec training run and back up checkpoints/logs locally."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Run directory relative to workspace root (e.g., checkpoints/phase4_5_ctx12288_clock).",
    )
    parser.add_argument(
        "--remote-dir",
        default="/kaggle/working/nocturne",
        help="Remote workspace directory (default: /kaggle/working/nocturne).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Override local backup directory (default: ./<run-dir>).",
    )
    parser.add_argument(
        "--task-id",
        default=None,
        help="Optional rexec detached task ID (or unique prefix) to query status/logs.",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=20,
        help="Number of task log lines to show when --task-id is set (default: 20).",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Skip remote nvidia-smi query.",
    )
    parser.add_argument(
        "--include-latest",
        action="store_true",
        help="Also back up latest.pt (full optimizer/resume checkpoint) when updated.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-pull files even if remote size and mtime match the last backup.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which files would be pulled without transferring data.",
    )
    parser.add_argument(
        "--pull-timeout",
        type=int,
        default=600,
        help="Per-file rexec pull timeout in seconds (default: 600).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rexec_bin = _require_rexec()

    run_rel = args.run_dir.strip("/")
    remote_run_dir = f"{args.remote_dir.rstrip('/')}/{run_rel}"
    local_run_dir = args.local_dir if args.local_dir is not None else Path(run_rel)

    if args.task_id:
        _inspect_task(rexec_bin, args.task_id, args.tail)
    if not args.no_gpu:
        _inspect_gpu(rexec_bin)

    filenames = list(DEFAULT_COMPACT_FILES)
    if args.include_latest:
        filenames.append(DEFAULT_LATEST_FILE)

    _sync_files(
        rexec_bin,
        remote_run_dir,
        local_run_dir,
        filenames,
        force=args.force,
        dry_run=args.dry_run,
        pull_timeout=args.pull_timeout,
    )
    _summarize_metrics(local_run_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
