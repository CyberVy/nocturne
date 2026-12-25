"""Check remote rexec training progress and back up checkpoints/logs locally."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_COMPACT_FILES = ("metrics.jsonl", "train.log", "best_inference.pt")
DEFAULT_LATEST_FILE = "latest.pt"
DEFAULT_REMOTE_SUBDIR = "nocturne"
REMOTE_DIR_ENV_VAR = "NOCTURNE_REMOTE_DIR"
TERMINAL_TASK_STATES = ("completed", "failed", "killed", "exited", "canceled", "cancelled", "error")
SCRIPT_DIR = Path(__file__).resolve().parent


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


def _resolve_remote_dir(explicit: str | None, rexec_bin: str) -> str:
    """Resolve remote workspace dir via --remote-dir > NOCTURNE_REMOTE_DIR > <remote pwd>/nocturne."""
    if explicit:
        return explicit.rstrip("/")
    env_dir = os.environ.get(REMOTE_DIR_ENV_VAR, "").strip()
    if env_dir:
        return env_dir.rstrip("/")
    code, out, err = _run_cmd([rexec_bin, "exec", "pwd"], timeout=30)
    if code != 0:
        raise RuntimeError(f"Failed resolving remote working directory ({code}): {err or out}")
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Empty output from `rexec exec pwd`")
    remote_pwd = lines[-1].rstrip("/")
    if Path(remote_pwd).name == DEFAULT_REMOTE_SUBDIR:
        return remote_pwd
    return f"{remote_pwd}/{DEFAULT_REMOTE_SUBDIR}"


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


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _query_task_state(rexec_bin: str, task_id: str) -> tuple[bool, str]:
    """Return (is_finished, status_line) for a rexec detached task."""
    code, out, err = _run_cmd([rexec_bin, "task", "status", task_id], timeout=30)
    if code != 0:
        detail = err or out or f"exit {code}"
        lower = detail.lower()
        if "not found" in lower or "no such task" in lower:
            return True, detail
        raise RuntimeError(f"Failed querying task {task_id}: {detail}")

    status_line = ""
    for line in out.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("status"):
            status_line = stripped
            break
    if not status_line and out.splitlines():
        status_line = out.splitlines()[0].strip()

    lower_out = status_line.lower()
    is_finished = any(token in lower_out for token in TERMINAL_TASK_STATES)
    return is_finished, status_line


def _has_remote_updates(
    remote_files: dict[str, dict[str, int]],
    local_run_dir: Path,
    watch_files: list[str],
    *,
    hf_target: dict[str, str] | None = None,
) -> bool:
    state = _load_sync_state(local_run_dir / ".sync_state.json")
    if hf_target is not None and state.get("_hf_target") != hf_target:
        return bool(remote_files)
    for name in watch_files:
        info = remote_files.get(name)
        if info is None:
            continue
        local_file = local_run_dir / name
        if (
            state.get(name) != info
            or not local_file.is_file()
            or local_file.stat().st_size != info["size"]
        ):
            return True
    return False


def _run_helper(cmd: list[str], label: str) -> None:
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def _sync_via_hf(
    rexec_bin: str,
    remote_dir: str,
    run_rel: str,
    remote_run_dir: str,
    local_run_dir: Path,
    filenames: list[str],
    *,
    hf_repo: str,
    hf_subpath: str,
    include_latest: bool,
    force: bool,
    dry_run: bool,
    quiet_if_unchanged: bool = False,
) -> list[str]:
    remote_files = _probe_remote_files(rexec_bin, remote_run_dir, filenames)
    if not remote_files:
        if not quiet_if_unchanged:
            print(
                f"\n=== HF BACKUP SYNC ({remote_run_dir} -> {hf_repo}/{hf_subpath or '(root)'} "
                f"-> {local_run_dir}) ===",
                flush=True,
            )
            print("No matching files found on remote yet.", flush=True)
        return []

    hf_target = {"repo": hf_repo, "subpath": hf_subpath.strip("/")}
    local_run_dir.mkdir(parents=True, exist_ok=True)
    state_path = local_run_dir / ".sync_state.json"
    needs_sync = force or _has_remote_updates(
        remote_files, local_run_dir, filenames, hf_target=hf_target
    )
    if not needs_sync:
        if not quiet_if_unchanged:
            print(
                f"\n=== HF BACKUP SYNC ({hf_repo}/{hf_target['subpath'] or '(root)'}) ===",
                flush=True,
            )
            print("All tracked files unchanged on remote and synced with Hugging Face.", flush=True)
        return []

    present = [name for name in filenames if name in remote_files]
    print(
        f"\n=== HF BACKUP SYNC ({remote_run_dir} -> {hf_repo}/{hf_target['subpath'] or '(root)'} "
        f"-> {local_run_dir}) ===",
        flush=True,
    )
    if dry_run:
        print(f"  [plan] remote -> HF push: {', '.join(present)}", flush=True)
        print(f"  [plan] HF -> local pull: {', '.join(present)}", flush=True)
        return []

    push_cmd = [
        sys.executable,
        "-u",
        str(SCRIPT_DIR / "remote_run.py"),
        "hf-push-ckpt",
        "--repo",
        hf_repo,
        "--run-dir",
        run_rel,
        "--path-in-repo",
        hf_target["subpath"],
        "--remote-dir",
        remote_dir,
        "--no-sync",
    ]
    pull_cmd = [
        sys.executable,
        "-u",
        str(SCRIPT_DIR / "hf_sync.py"),
        "pull-ckpt",
        "--repo",
        hf_repo,
        "--run-dir",
        str(local_run_dir),
        "--path-in-repo",
        hf_target["subpath"],
        "--force",
    ]
    if include_latest:
        push_cmd.append("--include-latest")
        pull_cmd.append("--include-latest")

    _run_helper(push_cmd, "remote HF checkpoint push")
    _run_helper(pull_cmd, "local HF checkpoint pull")

    state = _load_sync_state(state_path)
    for name in present:
        state[name] = remote_files[name]
    state["_hf_target"] = hf_target
    _save_sync_state(state_path, state)
    return present


def _sync_files(
    rexec_bin: str,
    remote_run_dir: str,
    local_run_dir: Path,
    filenames: list[str],
    *,
    force: bool,
    dry_run: bool,
    pull_timeout: int,
    quiet_if_unchanged: bool = False,
) -> list[str]:
    remote_files = _probe_remote_files(rexec_bin, remote_run_dir, filenames)
    if not remote_files:
        if not quiet_if_unchanged:
            print(f"\n=== BACKUP SYNC ({remote_run_dir} -> {local_run_dir}) ===", flush=True)
            print("No matching files found on remote yet.", flush=True)
        return []

    local_run_dir.mkdir(parents=True, exist_ok=True)
    state_path = local_run_dir / ".sync_state.json"
    state = _load_sync_state(state_path)

    needs_pull = force or _has_remote_updates(remote_files, local_run_dir, filenames)
    if not needs_pull and quiet_if_unchanged:
        return []

    print(f"\n=== BACKUP SYNC ({remote_run_dir} -> {local_run_dir}) ===", flush=True)
    synced: list[str] = []
    for name in filenames:
        info = remote_files.get(name)
        if info is None:
            print(f"  [skip] {name} (not yet created on remote)", flush=True)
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
            print(f"  [ok]   {name} ({size_label}, unchanged)", flush=True)
            continue

        remote_path = f"{remote_run_dir.rstrip('/')}/{name}"
        if dry_run:
            print(f"  [plan] pull {remote_path} -> {local_file} ({size_label})", flush=True)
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
        synced.append(name)
        print(f"  [sync] {name} ({size_label})", flush=True)
    return synced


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
        default=None,
        help=(
            f"Remote workspace directory "
            f"(default: ${REMOTE_DIR_ENV_VAR} or <remote pwd>/nocturne)."
        ),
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
    parser.add_argument(
        "--watch",
        action="store_true",
        help=(
            "Continuously poll remote and back up whenever checkpoints/logs update "
            "(exits automatically after a final sync if --task-id finishes)."
        ),
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=120,
        help="Polling interval in seconds for --watch mode (default: 120).",
    )
    parser.add_argument(
        "--on-ckpt-change",
        action="store_true",
        help=(
            "With --watch, trigger backup pulls only when latest.pt or best_inference.pt "
            "updates on remote (matches --save-interval, e.g. every 500 steps)."
        ),
    )
    parser.add_argument(
        "--hf-repo",
        default=None,
        help=(
            "Optional Hugging Face model repo (e.g., eramth/nocturne). When set, pushes "
            "checkpoints directly from remote -> HF and pulls the exact same snapshot HF -> local."
        ),
    )
    parser.add_argument(
        "--hf-subpath",
        default="",
        help="Subdirectory inside --hf-repo (e.g., large-s1-ctx2048).",
    )
    return parser


def _watch_loop(
    args: argparse.Namespace,
    rexec_bin: str,
    remote_dir: str,
    run_rel: str,
    remote_run_dir: str,
    local_run_dir: Path,
    filenames: list[str],
) -> int:
    poll_sec = max(10, int(args.poll_interval))
    retry_sec = min(poll_sec, 300)
    trigger_files = (
        [f for f in ("latest.pt", "best_inference.pt") if f in filenames]
        if args.on_ckpt_change
        else filenames
    )
    hf_target = (
        {"repo": args.hf_repo, "subpath": args.hf_subpath.strip("/")}
        if args.hf_repo
        else None
    )
    hf_label = f", hf={args.hf_repo}/{args.hf_subpath.strip('/')}" if args.hf_repo else ""
    print(
        f"[{_timestamp()}] Watching {remote_run_dir} -> {local_run_dir} "
        f"(poll={poll_sec}s, files={','.join(filenames)}, "
        f"trigger={','.join(trigger_files)}, task={args.task_id or 'none'}{hf_label})",
        flush=True,
    )

    try:
        while True:
            task_finished = False
            task_status_line = ""
            sleep_sec = poll_sec
            try:
                if args.task_id:
                    task_finished, task_status_line = _query_task_state(rexec_bin, args.task_id)

                remote_files = _probe_remote_files(rexec_bin, remote_run_dir, filenames)
                should_sync = task_finished or _has_remote_updates(
                    remote_files, local_run_dir, trigger_files, hf_target=hf_target
                )
                if should_sync:
                    if args.hf_repo:
                        synced = _sync_via_hf(
                            rexec_bin,
                            remote_dir,
                            run_rel,
                            remote_run_dir,
                            local_run_dir,
                            filenames,
                            hf_repo=args.hf_repo,
                            hf_subpath=args.hf_subpath,
                            include_latest=args.include_latest,
                            force=False,
                            dry_run=args.dry_run,
                            quiet_if_unchanged=True,
                        )
                    else:
                        synced = _sync_files(
                            rexec_bin,
                            remote_run_dir,
                            local_run_dir,
                            filenames,
                            force=False,
                            dry_run=args.dry_run,
                            pull_timeout=args.pull_timeout,
                            quiet_if_unchanged=True,
                        )
                    if synced:
                        target_note = f" (local + HF {args.hf_repo})" if args.hf_repo else ""
                        print(
                            f"[{_timestamp()}] Backed up{target_note}: {', '.join(synced)}",
                            flush=True,
                        )
                        _summarize_metrics(local_run_dir)
                if task_finished:
                    print(
                        f"[{_timestamp()}] Remote task {args.task_id} finished "
                        f"({task_status_line}); exiting watch.",
                        flush=True,
                    )
                    return 0
            except RuntimeError as exc:
                sleep_sec = retry_sec
                print(f"[{_timestamp()}] [warn] {exc}; retrying in {sleep_sec}s", flush=True)

            time.sleep(sleep_sec)
    except KeyboardInterrupt:
        print(f"\n[{_timestamp()}] Watch stopped by user.", flush=True)
        return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rexec_bin = _require_rexec()

    run_rel = args.run_dir.strip("/")
    remote_dir = _resolve_remote_dir(args.remote_dir, rexec_bin)
    remote_run_dir = f"{remote_dir}/{run_rel}"
    local_run_dir = args.local_dir if args.local_dir is not None else Path(run_rel)

    filenames = list(DEFAULT_COMPACT_FILES)
    if args.include_latest:
        filenames.append(DEFAULT_LATEST_FILE)

    if args.watch:
        return _watch_loop(
            args, rexec_bin, remote_dir, run_rel, remote_run_dir, local_run_dir, filenames
        )

    if args.task_id:
        _inspect_task(rexec_bin, args.task_id, args.tail)
    if not args.no_gpu:
        _inspect_gpu(rexec_bin)

    if args.hf_repo:
        _sync_via_hf(
            rexec_bin,
            remote_dir,
            run_rel,
            remote_run_dir,
            local_run_dir,
            filenames,
            hf_repo=args.hf_repo,
            hf_subpath=args.hf_subpath,
            include_latest=args.include_latest,
            force=args.force,
            dry_run=args.dry_run,
        )
    else:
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
