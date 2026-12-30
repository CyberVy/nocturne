"""Reusable local controller for syncing code/shards and launching rexec training runs."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

DEFAULT_REMOTE_SUBDIR = "nocturne"
REMOTE_DIR_ENV_VAR = "NOCTURNE_REMOTE_DIR"
DEFAULT_TOKEN_DIR = "data/tokens_v3_multi"
DEFAULT_RUN_DIR = "checkpoints/v3_large_s1_ctx2048"
DEFAULT_HF_DATA_REPO = os.environ.get("NOCTURNE_HF_DATA_REPO", "eramth/nocturne-dataset")
DEFAULT_HF_MODEL_REPO = os.environ.get("NOCTURNE_HF_MODEL_REPO", "eramth/nocturne")
DEFAULT_HF_CKPT_SUBPATH = "large-s1-ctx2048"
CODE_DIRS = ("nocturne", "scripts")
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


def _require_rexec() -> str:
    rexec_bin = shutil.which("rexec")
    if rexec_bin is None:
        raise RuntimeError("rexec CLI not found in PATH")
    return rexec_bin


def resolve_remote_dir(
    explicit: str | None,
    rexec_bin: str,
    *,
    allow_offline_fallback: bool = False,
) -> str:
    """Resolve remote workspace directory without hardcoding Kaggle/Colab paths.

    Priority: --remote-dir > NOCTURNE_REMOTE_DIR > (<remote pwd>/nocturne).
    """
    if explicit:
        return explicit.rstrip("/")
    env_dir = os.environ.get(REMOTE_DIR_ENV_VAR, "").strip()
    if env_dir:
        return env_dir.rstrip("/")
    try:
        proc = _run([rexec_bin, "exec", "pwd"], capture=True)
    except RuntimeError:
        if allow_offline_fallback:
            return f"./{DEFAULT_REMOTE_SUBDIR}"
        raise
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Could not determine remote working directory via `rexec exec pwd`")
    remote_pwd = lines[-1].rstrip("/")
    if Path(remote_pwd).name == DEFAULT_REMOTE_SUBDIR:
        return remote_pwd
    return f"{remote_pwd}/{DEFAULT_REMOTE_SUBDIR}"


def _run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=capture,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() if capture else f"exit {proc.returncode}"
        raise RuntimeError(f"Command failed ({' '.join(cmd[:4])}...): {detail}")
    return proc


def _pack_code_archive(repo_root: Path, dest_tar: Path) -> int:
    count = 0

    def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        if any(p == "__pycache__" or p == ".DS_Store" for p in parts):
            return None
        if info.name.endswith((".pyc", ".pyo")):
            return None
        return info

    with tarfile.open(dest_tar, "w:gz") as tf:
        for rel_dir in CODE_DIRS:
            src_dir = repo_root / rel_dir
            if not src_dir.is_dir():
                continue
            for path in sorted(src_dir.rglob("*")):
                if any(p == "__pycache__" for p in path.parts):
                    continue
                if path.name == ".DS_Store" or path.suffix in (".pyc", ".pyo"):
                    continue
                if path.is_file():
                    tf.add(path, arcname=str(path.relative_to(repo_root)), filter=_tar_filter)
                    count += 1
    return count


def cmd_sync(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    repo_root = Path.cwd()
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)

    with tempfile.TemporaryDirectory() as tmp_dir:
        archive = Path(tmp_dir) / "nocturne_code.tar.gz"
        file_count = _pack_code_archive(repo_root, archive)
        size_kb = archive.stat().st_size / 1024.0
        print(f"Packing {file_count} code files ({size_kb:.1f} KB) -> {remote_dir}", flush=True)

        remote_tar = "/tmp/nocturne_code.tar.gz"
        _run([rexec_bin, "push", str(archive), remote_tar])

        setup_parts = [
            f"mkdir -p {shlex.quote(remote_dir)}",
            f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dir)}",
            f"rm -f {shlex.quote(remote_tar)}",
        ]
        if not args.skip_deps:
            setup_parts.append(
                'python3 -c "import mido" 2>/dev/null || python3 -m pip install -q mido'
            )
        _run([rexec_bin, "exec", " && ".join(setup_parts)])

    print(f"Sync complete -> {remote_dir}", flush=True)
    return 0


def cmd_pull_tokens(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    token_rel = args.token_dir.strip("/")
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    remote_token_dir = f"{remote_dir}/{token_rel}"
    local_token_dir = Path(args.local_dir) if args.local_dir else Path(token_rel)
    local_token_dir.mkdir(parents=True, exist_ok=True)

    print(f"Pulling v3 shards: {remote_token_dir} -> {local_token_dir}", flush=True)
    for filename in TOKEN_SHARD_FILES:
        remote_file = f"{remote_token_dir}/{filename}"
        local_file = local_token_dir / filename
        tmp_file = local_token_dir / f".{filename}.part"
        proc = subprocess.run(
            [rexec_bin, "pull", "-f", remote_file, str(tmp_file)],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            tmp_file.unlink(missing_ok=True)
            if filename == "corpus_report.json":
                print(f"  [skip] {filename} (optional, not found)", flush=True)
                continue
            raise RuntimeError(
                f"Failed pulling {remote_file}: {(proc.stderr or proc.stdout).strip()}"
            )
        os.replace(tmp_file, local_file)
        print(f"  [ok]   {filename} ({local_file.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


def cmd_push_tokens(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    token_rel = args.token_dir.strip("/")
    local_token_dir = Path(args.local_dir) if args.local_dir else Path(token_rel)
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    remote_token_dir = f"{remote_dir}/{token_rel}"

    if not (local_token_dir / "metadata.json").is_file():
        raise RuntimeError(f"Local token shards not found at {local_token_dir}")

    _run([rexec_bin, "exec", f"mkdir -p {shlex.quote(remote_token_dir)}"])
    print(f"Pushing v3 shards: {local_token_dir} -> {remote_token_dir}", flush=True)
    for filename in TOKEN_SHARD_FILES:
        local_file = local_token_dir / filename
        if not local_file.is_file():
            if filename == "corpus_report.json":
                continue
            raise RuntimeError(f"Missing required shard file: {local_file}")
        remote_file = f"{remote_token_dir}/{filename}"
        _run([rexec_bin, "push", str(local_file), remote_file])
        print(f"  [ok]   {filename} ({local_file.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


def cmd_push_ckpt(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    run_rel = args.run_dir.strip("/")
    local_file = Path(args.local_file) if args.local_file else Path(run_rel) / "latest.pt"
    if not local_file.is_file():
        raise RuntimeError(f"Checkpoint file not found: {local_file}")
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    remote_run_dir = f"{remote_dir}/{run_rel}"
    remote_file = f"{remote_run_dir}/{args.remote_name or local_file.name}"

    _run([rexec_bin, "exec", f"mkdir -p {shlex.quote(remote_run_dir)}"])
    print(
        f"Pushing checkpoint ({local_file.stat().st_size / 1e6:.1f} MB): "
        f"{local_file} -> {remote_file}",
        flush=True,
    )
    _run([rexec_bin, "push", str(local_file), remote_file])

    if args.include_logs:
        local_run_dir = Path(run_rel)
        for log_name in ("metrics.jsonl", "train.log"):
            log_file = local_run_dir / log_name
            if log_file.is_file():
                _run([rexec_bin, "push", str(log_file), f"{remote_run_dir}/{log_name}"])
                print(f"  [ok]   {log_name}", flush=True)

    print("Checkpoint push complete.", flush=True)
    return 0


def _ensure_remote_hf_auth(rexec_bin: str) -> None:
    """Securely sync local HF token to remote ~/.cache/huggingface/token (chmod 600)."""
    token = os.environ.get("HF_TOKEN", "").strip()
    local_token_file = Path.home() / ".cache" / "huggingface" / "token"
    if not token and local_token_file.is_file():
        token = local_token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError(
            "No local HF token found in HF_TOKEN or ~/.cache/huggingface/token for remote push."
        )

    proc = _run([rexec_bin, "exec", 'printf "%s\\n" "$HOME"'], capture=True)
    remote_home = proc.stdout.strip().splitlines()[-1].rstrip("/")
    remote_cache_dir = f"{remote_home}/.cache/huggingface"
    remote_token_file = f"{remote_cache_dir}/token"

    _run([rexec_bin, "exec", f"mkdir -p {shlex.quote(remote_cache_dir)} && chmod 700 {shlex.quote(remote_cache_dir)}"])
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_tok = Path(tmp_dir) / "token"
        tmp_tok.write_text(token, encoding="utf-8")
        os.chmod(tmp_tok, 0o600)
        _run([rexec_bin, "push", str(tmp_tok), remote_token_file])
    _run([rexec_bin, "exec", f"chmod 600 {shlex.quote(remote_token_file)}"])


def _ensure_remote_hf_pkg(rexec_bin: str) -> None:
    _run(
        [
            rexec_bin,
            "exec",
            (
                'python3 -c "import huggingface_hub" 2>/dev/null || '
                "python3 -m pip install -q huggingface-hub"
            ),
        ]
    )


def _run_detached_cmd(
    rexec_bin: str,
    remote_dir: str,
    script_name: str,
    shell_lines: list[str],
    *,
    label: str,
    detach: bool = False,
    poll_sec: int = 10,
) -> str:
    """Submit a bash task via `rexec exec -d` and optionally poll until completion."""
    body = (
        "\n".join(
            [
                "set -euo pipefail",
                f"cd {shlex.quote(remote_dir)}",
                "export PYTHONPATH=.",
                "export PYTHONUNBUFFERED=1",
                *shell_lines,
            ]
        )
        + "\n"
    )
    task_id = _submit_detached_script(rexec_bin, remote_dir, script_name, body)
    print(f"Submitted detached {label} task: {task_id}", flush=True)
    print(f"  Live logs : rexec task logs -f {task_id}", flush=True)
    if not detach:
        _wait_remote_task(rexec_bin, task_id, poll_sec=poll_sec)
    return task_id


def cmd_hf_push_data(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=True))
    _ensure_remote_hf_pkg(rexec_bin)
    _ensure_remote_hf_auth(rexec_bin)

    cmd = [
        "python3",
        "scripts/hf_sync.py",
        "push-data",
        "--repo",
        args.repo,
        "--local-dir",
        args.token_dir,
        "--path-in-repo",
        args.path_in_repo,
    ]
    if args.private:
        cmd.append("--private")
    if args.skip_readme:
        cmd.append("--skip-readme")
    if args.commit_message:
        cmd.extend(["--commit-message", args.commit_message])

    _run_detached_cmd(
        rexec_bin,
        remote_dir,
        "hf_push_data.sh",
        [" ".join(shlex.quote(tok) for tok in cmd)],
        label="hf-push-data",
        detach=args.detach,
        poll_sec=args.poll_interval,
    )
    return 0


def cmd_hf_pull_data(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=True))
    _ensure_remote_hf_pkg(rexec_bin)
    if args.auth:
        _ensure_remote_hf_auth(rexec_bin)

    cmd = [
        "python3",
        "scripts/hf_sync.py",
        "pull-data",
        "--repo",
        args.repo,
        "--local-dir",
        args.token_dir,
        "--path-in-repo",
        args.path_in_repo,
    ]
    if args.revision:
        cmd.extend(["--revision", args.revision])
    if args.force:
        cmd.append("--force")

    _run_detached_cmd(
        rexec_bin,
        remote_dir,
        "hf_pull_data.sh",
        [" ".join(shlex.quote(tok) for tok in cmd)],
        label="hf-pull-data",
        detach=args.detach,
        poll_sec=args.poll_interval,
    )
    return 0


def cmd_hf_push_ckpt(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=True))
    _ensure_remote_hf_pkg(rexec_bin)
    _ensure_remote_hf_auth(rexec_bin)

    cmd = [
        "python3",
        "scripts/hf_sync.py",
        "push-ckpt",
        "--repo",
        args.repo,
        "--run-dir",
        args.run_dir,
        "--path-in-repo",
        args.path_in_repo,
    ]
    if args.include_latest:
        cmd.append("--include-latest")
    if args.private:
        cmd.append("--private")
    if args.write_readme:
        cmd.append("--write-readme")
    if args.commit_message:
        cmd.extend(["--commit-message", args.commit_message])

    _run_detached_cmd(
        rexec_bin,
        remote_dir,
        "hf_push_ckpt.sh",
        [" ".join(shlex.quote(tok) for tok in cmd)],
        label="hf-push-ckpt",
        detach=args.detach,
        poll_sec=args.poll_interval,
    )
    return 0


def cmd_hf_pull_ckpt(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=True))
    _ensure_remote_hf_pkg(rexec_bin)
    if args.auth:
        _ensure_remote_hf_auth(rexec_bin)

    cmd = [
        "python3",
        "scripts/hf_sync.py",
        "pull-ckpt",
        "--repo",
        args.repo,
        "--run-dir",
        args.run_dir,
        "--path-in-repo",
        args.path_in_repo,
    ]
    if args.include_latest:
        cmd.append("--include-latest")
    if args.revision:
        cmd.extend(["--revision", args.revision])
    if args.force:
        cmd.append("--force")

    _run_detached_cmd(
        rexec_bin,
        remote_dir,
        "hf_pull_ckpt.sh",
        [" ".join(shlex.quote(tok) for tok in cmd)],
        label="hf-pull-ckpt",
        detach=args.detach,
        poll_sec=args.poll_interval,
    )
    return 0


def _ensure_remote_audio(
    rexec_bin: str,
    remote_dir: str,
    *,
    detach: bool = False,
    poll_sec: int = 10,
) -> None:
    """Idempotently ensure FluidSynth, ffmpeg, and Salamander Grand SF2 exist on remote."""
    quoted_dir = shlex.quote(remote_dir.rstrip("/"))
    probe_cmd = (
        f"cd {quoted_dir} && command -v fluidsynth >/dev/null 2>&1 && "
        "command -v ffmpeg >/dev/null 2>&1 && "
        "test -s data/soundfonts/SalamanderGrandPiano-V3+20200602.sf2 && echo READY || echo MISSING"
    )
    proc = _run([rexec_bin, "exec", probe_cmd], capture=True)
    if proc.stdout.strip().endswith("READY"):
        return

    print(f"Installing remote FluidSynth + ffmpeg + Salamander SF2 in {remote_dir}...", flush=True)
    _run_detached_cmd(
        rexec_bin,
        remote_dir,
        "setup_audio.sh",
        [
            (
                "(command -v fluidsynth >/dev/null 2>&1 && command -v ffmpeg >/dev/null 2>&1) || "
                "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive "
                "apt-get install -y -qq fluidsynth fluid-soundfont-gm ffmpeg)"
            ),
            "python3 scripts/render.py --download-soundfont",
        ],
        label="setup-audio",
        detach=detach,
        poll_sec=poll_sec,
    )


def cmd_setup_audio(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(args.remote_dir, rexec_bin)
    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=True))
    _ensure_remote_audio(
        rexec_bin,
        remote_dir,
        detach=args.detach,
        poll_sec=args.poll_interval,
    )
    if not args.detach:
        print("Remote audio environment ready.", flush=True)
    return 0


def _auto_max_tokens_line(ckpt_rel: str) -> str:
    return (
        'MAX_TOK=$(python3 -c "import sys, torch; '
        "c=torch.load(sys.argv[1], map_location='cpu', weights_only=False); "
        "print(max(64, int(c.get('model_config', {}).get('max_seq_len', 2048)) - 8))\" "
        f"{shlex.quote(ckpt_rel)})"
    )


def _push_optional_checkpoint(rexec_bin: str, remote_dir: str, ckpt_rel: str) -> None:
    local_ckpt = Path(ckpt_rel)
    if not local_ckpt.is_file():
        raise RuntimeError(f"Local checkpoint not found: {local_ckpt}")
    remote_ckpt = f"{remote_dir}/{ckpt_rel}"
    _run([rexec_bin, "exec", f"mkdir -p {shlex.quote(str(Path(remote_ckpt).parent))}"])
    print(f"Pushing checkpoint: {local_ckpt} -> {remote_ckpt}", flush=True)
    _run([rexec_bin, "push", str(local_ckpt), remote_ckpt])


def _submit_detached_script(
    rexec_bin: str,
    remote_dir: str,
    script_name: str,
    script_body: str,
) -> str:
    """Push a bash script to remote and launch it as a detached rexec task (`exec -d`)."""
    remote_tasks_dir = f"{remote_dir.rstrip('/')}/.remote_tasks"
    _run([rexec_bin, "exec", f"mkdir -p {shlex.quote(remote_tasks_dir)}"])
    remote_script = f"{remote_tasks_dir}/{script_name}"
    with tempfile.TemporaryDirectory() as tmp_dir:
        local_script = Path(tmp_dir) / script_name
        local_script.write_text(script_body, encoding="utf-8")
        _run([rexec_bin, "push", str(local_script), remote_script])

    proc = _run([rexec_bin, "exec", "-d", f"bash {shlex.quote(remote_script)}"], capture=True)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("rexec exec -d returned no task ID")
    return lines[-1]


def _wait_remote_task(rexec_bin: str, task_id: str, *, poll_sec: int = 15) -> None:
    """Poll a detached rexec task via short status checks until completion."""
    success_states = ("completed", "succeeded", "done", "exited (0)")
    failure_states = ("failed", "killed", "error", "canceled", "cancelled")

    while True:
        proc = subprocess.run(
            [rexec_bin, "task", "status", task_id],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            print(f"  [warn] task status check error ({detail}); retrying in {poll_sec}s", flush=True)
            time.sleep(poll_sec)
            continue

        status_line = ""
        exit_line = ""
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            low = stripped.lower()
            if low.startswith("status"):
                status_line = stripped
            elif low.startswith("exit"):
                exit_line = stripped

        low_status = status_line.lower()
        if any(tok in low_status for tok in failure_states):
            logs = subprocess.run(
                [rexec_bin, "task", "logs", "--tail", "40", task_id],
                text=True,
                capture_output=True,
                check=False,
            )
            tail = (logs.stdout or logs.stderr or "").strip()
            raise RuntimeError(
                f"Remote task {task_id} ended with {status_line} {exit_line}\n{tail}"
            )

        if any(tok in low_status for tok in success_states) or (
            "exited" in low_status and "running" not in low_status
        ):
            logs = subprocess.run(
                [rexec_bin, "task", "logs", "--tail", "40", task_id],
                text=True,
                capture_output=True,
                check=False,
            )
            if logs.stdout.strip():
                print(logs.stdout.strip(), flush=True)
            if exit_line and not exit_line.rstrip().endswith("0"):
                raise RuntimeError(f"Remote task {task_id} failed ({status_line}, {exit_line})")
            return

        time.sleep(poll_sec)


def cmd_sample(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(
        args.remote_dir, rexec_bin, allow_offline_fallback=args.dry_run
    )
    ckpt_rel = args.checkpoint.strip("/")
    out_rel = args.output_dir.strip("/")
    remote_out_dir = f"{remote_dir}/{out_rel}"

    styles = [s.strip() for s in args.style.split(",") if s.strip()]
    if not styles:
        raise RuntimeError("--style must specify at least one composer/style name")

    lines = [
        "set -euo pipefail",
        f"cd {shlex.quote(remote_dir)}",
        "export PYTHONPATH=.",
        "export PYTHONUNBUFFERED=1",
        f"mkdir -p {shlex.quote(out_rel)}",
    ]
    if args.device == "cpu":
        lines.append('export CUDA_VISIBLE_DEVICES=""')
    if args.max_new_tokens is None:
        lines.append(_auto_max_tokens_line(ckpt_rel))

    length_tag = args.length or "unspec"
    for idx, style in enumerate(styles):
        safe_style = style.lower().replace(" ", "_")
        out_file = f"{out_rel}/{safe_style}_{length_tag}.mid"
        gen_cmd = [
            "python3",
            "scripts/generate.py",
            "--checkpoint",
            ckpt_rel,
            "--output",
            out_file,
            "--style",
            style,
            "--num-samples",
            str(args.num_samples),
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--repetition-penalty",
            str(args.repetition_penalty),
            "--cfg-scale",
            str(args.cfg_scale),
            "--max-consecutive-time-shifts",
            str(args.max_consecutive_time_shifts),
            "--device",
            args.device,
        ]
        if args.length is not None:
            gen_cmd.extend(["--length", args.length])
        if args.cfg_scale > 1.0 and args.cfg_max_tokens is not None:
            gen_cmd.extend(["--cfg-max-tokens", str(args.cfg_max_tokens)])
        if args.dry_multiplier > 0.0:
            gen_cmd.extend(["--dry-multiplier", str(args.dry_multiplier)])
        if args.seed is not None:
            gen_cmd.extend(["--seed", str(args.seed + idx)])
        if args.max_new_tokens is not None:
            gen_cmd.extend(["--max-new-tokens", str(args.max_new_tokens)])
        if args.extra_gen_args:
            gen_cmd.extend(shlex.split(args.extra_gen_args))

        gen_shell = " ".join(shlex.quote(tok) for tok in gen_cmd)
        if args.max_new_tokens is None:
            gen_shell += ' --max-new-tokens "$MAX_TOK"'
        if args.skip_existing and args.num_samples == 1:
            lines.append(
                f"if [ -f {shlex.quote(out_file)} ]; then "
                f"echo '[skip] {out_file} already exists'; "
                f"else {gen_shell}; fi"
            )
        else:
            lines.append(gen_shell)

    if args.render_mp3:
        render_cmd = [
            "python3",
            "scripts/render.py",
            out_rel,
            "--mp3",
            "--mp3-bitrate",
            args.mp3_bitrate,
        ]
        if args.keep_wav:
            render_cmd.append("--keep-wav")
        lines.append(" ".join(shlex.quote(tok) for tok in render_cmd))

    script_body = "\n".join(lines) + "\n"
    if args.dry_run:
        print("=== DRY RUN REMOTE SAMPLE SCRIPT ===")
        print(script_body, end="")
        return 0

    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=False))
    if args.push_checkpoint:
        _push_optional_checkpoint(rexec_bin, remote_dir, ckpt_rel)
    if args.render_mp3:
        _ensure_remote_audio(rexec_bin, remote_dir)

    script_name = f"sample_{Path(out_rel).name}.sh"
    task_id = _submit_detached_script(rexec_bin, remote_dir, script_name, script_body)
    print(f"Submitted detached sample task: {task_id} -> {remote_out_dir}", flush=True)
    print(f"  Live logs : rexec task logs -f {task_id}", flush=True)

    if args.detach:
        local_out_dir = Path(args.local_dir) if args.local_dir else Path(out_rel)
        print(f"  Pull when done : rexec pull -r -f {remote_out_dir} {local_out_dir}", flush=True)
        return 0

    _wait_remote_task(rexec_bin, task_id, poll_sec=args.poll_interval)

    if not args.no_pull:
        local_out_dir = Path(args.local_dir) if args.local_dir else Path(out_rel)
        local_out_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"Pulling sample outputs: {remote_out_dir} -> {local_out_dir}", flush=True)
        _run([rexec_bin, "pull", "-r", "-f", remote_out_dir, str(local_out_dir)])
        print(f"Sample outputs ready at {local_out_dir}", flush=True)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(
        args.remote_dir, rexec_bin, allow_offline_fallback=args.dry_run
    )
    ckpt_rel = args.checkpoint.strip("/")
    out_rel = args.output_dir.strip("/")
    remote_out_dir = f"{remote_dir}/{out_rel}"

    eval_cmd = [
        "python3",
        "scripts/eval_suite.py",
        "--checkpoint",
        ckpt_rel,
        "--output-dir",
        out_rel,
    ]
    if args.max_new_tokens is not None:
        eval_cmd.extend(["--max-new-tokens", str(args.max_new_tokens)])
    if args.spec_json:
        eval_cmd.extend(["--spec-json", args.spec_json])
    if args.gpus:
        eval_cmd.extend(["--gpus", args.gpus])
    if args.min_new_tokens is not None:
        eval_cmd.extend(["--min-new-tokens", str(args.min_new_tokens)])
    if args.dry_multiplier is not None:
        eval_cmd.extend(["--dry-multiplier", str(args.dry_multiplier)])
    if args.skip_existing:
        eval_cmd.append("--skip-existing")
    if args.render_mp3:
        eval_cmd.extend(["--render-mp3", "--mp3-bitrate", args.mp3_bitrate])
        if args.keep_wav:
            eval_cmd.append("--keep-wav")
    if args.extra_eval_args:
        eval_cmd.extend(shlex.split(args.extra_eval_args))

    eval_shell = " ".join(shlex.quote(tok) for tok in eval_cmd)
    lines = [
        "set -euo pipefail",
        f"cd {shlex.quote(remote_dir)}",
        "export PYTHONPATH=.",
        "export PYTHONUNBUFFERED=1",
    ]
    if args.max_new_tokens is None:
        lines.append(_auto_max_tokens_line(ckpt_rel))
        eval_shell += ' --max-new-tokens "$MAX_TOK"'
    lines.append(eval_shell)
    script_body = "\n".join(lines) + "\n"

    if args.dry_run:
        print("=== DRY RUN REMOTE EVAL SCRIPT ===")
        print(script_body, end="")
        return 0

    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=False))

    if args.push_checkpoint:
        _push_optional_checkpoint(rexec_bin, remote_dir, ckpt_rel)

    if args.render_mp3:
        _ensure_remote_audio(rexec_bin, remote_dir)

    script_name = f"eval_{Path(out_rel).name}.sh"
    task_id = _submit_detached_script(rexec_bin, remote_dir, script_name, script_body)
    print(f"Submitted detached eval task: {task_id} -> {remote_out_dir}", flush=True)
    print(f"  Live logs : rexec task logs -f {task_id}", flush=True)

    if args.detach:
        local_out_dir = Path(args.local_dir) if args.local_dir else Path(out_rel)
        print(f"  Pull when done : rexec pull -r -f {remote_out_dir} {local_out_dir}", flush=True)
        return 0

    _wait_remote_task(rexec_bin, task_id, poll_sec=args.poll_interval)

    if not args.no_pull:
        local_out_dir = Path(args.local_dir) if args.local_dir else Path(out_rel)
        local_out_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"Pulling eval outputs: {remote_out_dir} -> {local_out_dir}", flush=True)
        _run([rexec_bin, "pull", "-r", "-f", remote_out_dir, str(local_out_dir)])
        print(f"Eval outputs ready at {local_out_dir}", flush=True)
    return 0


def _build_remote_pipeline_script(args: argparse.Namespace, remote_dir: str) -> str:
    remote_dir = remote_dir.rstrip("/")
    token_rel = args.token_dir.strip("/")
    run_rel = args.run_dir.strip("/")
    raw_dir = args.raw_dir.rstrip("/")

    lines = [
        "set -euo pipefail",
        f"cd {shlex.quote(remote_dir)}",
        "export PYTHONPATH=.",
        "export PYTHONUNBUFFERED=1",
    ]

    if args.hf_data_repo:
        meta_check = shlex.quote(f"{token_rel}/metadata.json")
        pull_data_cmd = " ".join(
            shlex.quote(tok)
            for tok in [
                "python3",
                "scripts/hf_sync.py",
                "pull-data",
                "--repo",
                args.hf_data_repo,
                "--local-dir",
                token_rel,
                "--path-in-repo",
                args.hf_data_subpath,
            ]
        )
        lines.extend(
            [
                f"if [ ! -f {meta_check} ]; then",
                f"  {pull_data_cmd}",
                "fi",
            ]
        )

    if args.hf_model_repo:
        ckpt_check = shlex.quote(f"{run_rel}/latest.pt")
        pull_ckpt_cmd = " ".join(
            shlex.quote(tok)
            for tok in [
                "python3",
                "scripts/hf_sync.py",
                "pull-ckpt",
                "--repo",
                args.hf_model_repo,
                "--run-dir",
                run_rel,
                "--path-in-repo",
                args.hf_ckpt_subpath,
                "--include-latest",
                "--allow-missing",
            ]
        )
        lines.extend(
            [
                f"if [ ! -f {ckpt_check} ]; then",
                f"  {pull_ckpt_cmd}",
                "fi",
            ]
        )

    if args.prepare:
        meta_check = shlex.quote(f"{token_rel}/metadata.json")
        prep_cmd = [
            "python3",
            "scripts/prepare_corpus.py",
            "--maestro-dir",
            f"{raw_dir}/maestro",
            "--atepp-dir",
            f"{raw_dir}/atepp",
            "--aria-dir",
            f"{raw_dir}/aria",
            "--output-dir",
            token_rel,
            "--workers",
            str(args.prep_workers),
            "--dedup-mode",
            "strict",
        ]
        if args.extra_prep_args:
            prep_cmd.extend(shlex.split(args.extra_prep_args))

        lines.extend(
            [
                f"if [ -f {meta_check} ] && [ {int(args.force_prepare)} -eq 0 ]; then",
                f'  echo "[prepare] Using existing v3 shards at {token_rel}"',
                "else",
                f"  python3 scripts/download_corpora.py --raw-dir {shlex.quote(raw_dir)} --remove-archives",
                "  " + " ".join(shlex.quote(tok) for tok in prep_cmd),
            ]
        )
        if not args.keep_raw:
            lines.append(f"  rm -rf {shlex.quote(raw_dir)}")
        lines.append("fi")

    if args.train:
        train_args = [
            "scripts/train.py",
            "--token-dir",
            token_rel,
            "--output-dir",
            run_rel,
            "--preset",
            args.preset,
            "--context-length",
            str(args.context_length),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum-steps",
            str(args.grad_accum_steps),
            "--max-steps",
            str(args.max_steps),
            "--lr",
            str(args.lr),
            "--min-lr",
            str(args.min_lr),
            "--warmup-steps",
            str(args.warmup_steps),
            "--weight-decay",
            str(args.weight_decay),
            "--grad-clip",
            str(args.grad_clip),
            "--precision",
            args.precision,
            "--piece-sampling",
            args.piece_sampling,
            "--composer-sampling",
            args.composer_sampling,
            "--bos-sample-prob",
            str(args.bos_sample_prob),
            "--eos-sample-prob",
            str(args.eos_sample_prob),
            "--pitch-shift-range",
            str(args.pitch_shift_range),
            "--time-stretch-range",
            str(args.time_stretch_range),
            "--style-dropout-prob",
            str(args.style_dropout_prob),
            "--length-dropout-prob",
            str(args.length_dropout_prob),
            "--eval-interval",
            str(args.eval_interval),
            "--eval-max-batches",
            str(args.eval_max_batches),
            "--log-interval",
            str(args.log_interval),
            "--save-interval",
            str(args.save_interval),
            "--num-workers",
            str(args.num_workers),
            "--seed",
            str(args.seed),
            "--auto-resume",
        ]
        if args.random_crop:
            train_args.append("--random-crop")
        if args.rope_theta is not None:
            train_args.extend(["--rope-theta", str(args.rope_theta)])
        if args.gradient_checkpointing:
            train_args.append("--gradient-checkpointing")
        if args.init_from:
            train_args.extend(["--init-from", args.init_from])
        if args.extra_train_args:
            train_args.extend(shlex.split(args.extra_train_args))

        train_args_shell = " ".join(shlex.quote(tok) for tok in train_args)
        log_path = shlex.quote(f"{run_rel}/train.log")
        cmd_record = shlex.quote(f"{run_rel}/launch_cmd.txt")
        lines.append(f"mkdir -p {shlex.quote(run_rel)}")
        if args.hf_watch and args.hf_model_repo:
            watch_log_path = shlex.quote(f"{run_rel}/hf_watch.log")
            watch_cmd = " ".join(
                shlex.quote(tok)
                for tok in [
                    "python3",
                    "-u",
                    "scripts/hf_sync.py",
                    "watch-ckpt",
                    "--repo",
                    args.hf_model_repo,
                    "--run-dir",
                    run_rel,
                    "--path-in-repo",
                    args.hf_ckpt_subpath,
                    "--include-latest",
                ]
            )
            lines.extend(
                [
                    f"{watch_cmd} >> {watch_log_path} 2>&1 &",
                    "HF_WATCH_PID=$!",
                    'trap \'kill "$HF_WATCH_PID" 2>/dev/null || true\' EXIT',
                ]
            )
        if args.gpus is None:
            lines.extend(
                [
                    'GPU_COUNT=$(python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")',
                    'if [ "$GPU_COUNT" -gt 1 ]; then',
                    f'  TRAIN_CMD="torchrun --standalone --nproc_per_node=$GPU_COUNT {train_args_shell}"',
                    "else",
                    f'  TRAIN_CMD="python3 {train_args_shell}"',
                    "fi",
                    f'printf \'%s\\n\' "$TRAIN_CMD" > {cmd_record}',
                    'echo "[train] Launching (gpus=$GPU_COUNT): $TRAIN_CMD"',
                    f'eval "$TRAIN_CMD" 2>&1 | tee -a {log_path}',
                ]
            )
        else:
            launcher = (
                ["torchrun", "--standalone", f"--nproc_per_node={args.gpus}"]
                if args.gpus > 1
                else ["python3"]
            )
            full_train_cmd = " ".join(shlex.quote(tok) for tok in [*launcher, *train_args])
            lines.extend(
                [
                    f"printf '%s\\n' {shlex.quote(full_train_cmd)} > {cmd_record}",
                    f'echo "[train] Launching: {full_train_cmd}"',
                    f"{full_train_cmd} 2>&1 | tee -a {log_path}",
                ]
            )

        if args.hf_watch and args.hf_model_repo:
            lines.extend(
                [
                    'kill "$HF_WATCH_PID" 2>/dev/null || true',
                    'wait "$HF_WATCH_PID" 2>/dev/null || true',
                ]
            )

        if args.hf_push_after and args.hf_model_repo:
            push_ckpt_cmd = " ".join(
                shlex.quote(tok)
                for tok in [
                    "python3",
                    "scripts/hf_sync.py",
                    "push-ckpt",
                    "--repo",
                    args.hf_model_repo,
                    "--run-dir",
                    run_rel,
                    "--path-in-repo",
                    args.hf_ckpt_subpath,
                    "--include-latest",
                ]
            )
            lines.append(push_ckpt_cmd)

    return "\n".join(lines) + "\n"


def cmd_launch(args: argparse.Namespace) -> int:
    if not args.prepare and not args.train:
        raise RuntimeError("Specify at least one of --prepare or --train")

    rexec_bin = _require_rexec()
    remote_dir = resolve_remote_dir(
        args.remote_dir, rexec_bin, allow_offline_fallback=args.dry_run
    )
    script_body = _build_remote_pipeline_script(args, remote_dir)
    if args.dry_run:
        print("=== DRY RUN REMOTE SCRIPT ===")
        print(script_body, end="")
        return 0

    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=remote_dir, skip_deps=False))
    if args.hf_data_repo or args.hf_model_repo:
        _ensure_remote_hf_pkg(rexec_bin)
    if (args.hf_push_after or args.hf_watch) and args.hf_model_repo:
        _ensure_remote_hf_auth(rexec_bin)

    remote_script = f"{remote_dir}/run_pipeline.sh"
    with tempfile.TemporaryDirectory() as tmp_dir:
        local_script = Path(tmp_dir) / "run_pipeline.sh"
        local_script.write_text(script_body, encoding="utf-8")
        _run([rexec_bin, "push", str(local_script), remote_script])

    proc = _run(
        [rexec_bin, "exec", "-d", f"bash {shlex.quote(remote_script)}"],
        capture=True,
    )
    out = proc.stdout.strip()
    print(out, flush=True)
    print("\n--- Quick Commands ---")
    print("  Live logs : rexec task logs -f <task_id>")
    if args.hf_watch and args.hf_model_repo:
        remote_watch_log = f"{remote_dir}/{args.run_dir.strip('/')}/hf_watch.log"
        print(f"  HF watch  : rexec exec -- tail -n 30 {remote_watch_log}")
    else:
        print(
            f"  Backup    : python3 scripts/remote_sync.py --run-dir {args.run_dir} "
            "--include-latest --watch --on-ckpt-change --task-id <task_id>"
        )
    if args.prepare:
        print(f"  Save data : python3 scripts/remote_run.py pull-tokens --token-dir {args.token_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync code/shards and launch detached rexec prepare/train pipelines."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    remote_dir_help = (
        f"Remote workspace directory (default: ${REMOTE_DIR_ENV_VAR} or <remote pwd>/nocturne)."
    )

    p_sync = sub.add_parser("sync", help="Push nocturne/ and scripts/ to remote and ensure mido.")
    p_sync.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_sync.add_argument("--skip-deps", action="store_true")
    p_sync.set_defaults(func=cmd_sync)

    p_pull = sub.add_parser("pull-tokens", help="Back up remote v3 token shards to local disk.")
    p_pull.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_pull.add_argument("--local-dir", default=None)
    p_pull.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_pull.set_defaults(func=cmd_pull_tokens)

    p_push_tok = sub.add_parser("push-tokens", help="Upload local v3 token shards to remote.")
    p_push_tok.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_push_tok.add_argument("--local-dir", default=None)
    p_push_tok.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_push_tok.set_defaults(func=cmd_push_tokens)

    p_push_ckpt = sub.add_parser("push-ckpt", help="Upload a local checkpoint to remote run dir.")
    p_push_ckpt.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_push_ckpt.add_argument("--local-file", default=None)
    p_push_ckpt.add_argument("--remote-name", default=None)
    p_push_ckpt.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_push_ckpt.add_argument(
        "--include-logs",
        action="store_true",
        help="Also upload metrics.jsonl and train.log from --run-dir when present.",
    )
    p_push_ckpt.set_defaults(func=cmd_push_ckpt)

    p_hf_push_data = sub.add_parser(
        "hf-push-data",
        help="Upload remote token shards directly from GPU host to Hugging Face dataset repo.",
    )
    p_hf_push_data.add_argument("--repo", default=DEFAULT_HF_DATA_REPO)
    p_hf_push_data.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_hf_push_data.add_argument("--path-in-repo", default="")
    p_hf_push_data.add_argument("--private", action="store_true")
    p_hf_push_data.add_argument("--skip-readme", action="store_true")
    p_hf_push_data.add_argument("--commit-message", default=None)
    p_hf_push_data.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_hf_push_data.add_argument("--no-sync", action="store_true")
    p_hf_push_data.add_argument("--detach", action="store_true")
    p_hf_push_data.add_argument("--poll-interval", type=int, default=10)
    p_hf_push_data.set_defaults(func=cmd_hf_push_data)

    p_hf_pull_data = sub.add_parser(
        "hf-pull-data",
        help="Download token shards directly onto GPU host from Hugging Face dataset repo.",
    )
    p_hf_pull_data.add_argument("--repo", default=DEFAULT_HF_DATA_REPO)
    p_hf_pull_data.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_hf_pull_data.add_argument("--path-in-repo", default="")
    p_hf_pull_data.add_argument("--revision", default=None)
    p_hf_pull_data.add_argument("--force", action="store_true")
    p_hf_pull_data.add_argument("--auth", action="store_true", help="Sync HF token for private repos.")
    p_hf_pull_data.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_hf_pull_data.add_argument("--no-sync", action="store_true")
    p_hf_pull_data.add_argument("--detach", action="store_true")
    p_hf_pull_data.add_argument("--poll-interval", type=int, default=10)
    p_hf_pull_data.set_defaults(func=cmd_hf_pull_data)

    p_hf_push_ckpt = sub.add_parser(
        "hf-push-ckpt",
        help="Upload remote checkpoints/logs directly from GPU host to Hugging Face model repo.",
    )
    p_hf_push_ckpt.add_argument("--repo", default=DEFAULT_HF_MODEL_REPO)
    p_hf_push_ckpt.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_hf_push_ckpt.add_argument("--path-in-repo", default=DEFAULT_HF_CKPT_SUBPATH)
    p_hf_push_ckpt.add_argument("--include-latest", action="store_true")
    p_hf_push_ckpt.add_argument("--private", action="store_true")
    p_hf_push_ckpt.add_argument("--write-readme", action="store_true")
    p_hf_push_ckpt.add_argument("--commit-message", default=None)
    p_hf_push_ckpt.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_hf_push_ckpt.add_argument("--no-sync", action="store_true")
    p_hf_push_ckpt.add_argument("--detach", action="store_true")
    p_hf_push_ckpt.add_argument("--poll-interval", type=int, default=10)
    p_hf_push_ckpt.set_defaults(func=cmd_hf_push_ckpt)

    p_hf_pull_ckpt = sub.add_parser(
        "hf-pull-ckpt",
        help="Download checkpoints/logs directly onto GPU host from Hugging Face model repo.",
    )
    p_hf_pull_ckpt.add_argument("--repo", default=DEFAULT_HF_MODEL_REPO)
    p_hf_pull_ckpt.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_hf_pull_ckpt.add_argument("--path-in-repo", default=DEFAULT_HF_CKPT_SUBPATH)
    p_hf_pull_ckpt.add_argument("--include-latest", action="store_true")
    p_hf_pull_ckpt.add_argument("--revision", default=None)
    p_hf_pull_ckpt.add_argument("--force", action="store_true")
    p_hf_pull_ckpt.add_argument("--auth", action="store_true", help="Sync HF token for private repos.")
    p_hf_pull_ckpt.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_hf_pull_ckpt.add_argument("--no-sync", action="store_true")
    p_hf_pull_ckpt.add_argument("--detach", action="store_true")
    p_hf_pull_ckpt.add_argument("--poll-interval", type=int, default=10)
    p_hf_pull_ckpt.set_defaults(func=cmd_hf_pull_ckpt)

    p_audio = sub.add_parser(
        "setup-audio",
        help="Idempotently install FluidSynth, ffmpeg, and Salamander Grand SF2 on remote.",
    )
    p_audio.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_audio.add_argument("--no-sync", action="store_true")
    p_audio.add_argument("--detach", action="store_true")
    p_audio.add_argument("--poll-interval", type=int, default=10)
    p_audio.set_defaults(func=cmd_setup_audio)

    p_sample = sub.add_parser(
        "sample",
        help="Generate on-demand composer sample(s) on remote, render Salamander MP3, and pull locally.",
    )
    p_sample.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_sample.add_argument(
        "--checkpoint",
        default=f"{DEFAULT_RUN_DIR}/best_inference.pt",
        help="Checkpoint path relative to workspace root.",
    )
    p_sample.add_argument(
        "--output-dir",
        required=True,
        help="Output directory relative to workspace root (e.g., outputs/sample_chopin).",
    )
    p_sample.add_argument("--local-dir", default=None, help="Override local pull destination.")
    p_sample.add_argument(
        "--style",
        default="chopin",
        help="Composer/style or comma-separated list (e.g., 'chopin' or 'chopin,debussy,liszt').",
    )
    p_sample.add_argument("--length", default="medium")
    p_sample.add_argument("--num-samples", type=int, default=1)
    p_sample.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Max new tokens per sample (default: infer checkpoint max_seq_len - 8).",
    )
    p_sample.add_argument("--temperature", type=float, default=0.92)
    p_sample.add_argument("--top-p", type=float, default=0.95)
    p_sample.add_argument("--repetition-penalty", type=float, default=1.05)
    p_sample.add_argument("--cfg-scale", type=float, default=1.3)
    p_sample.add_argument("--cfg-max-tokens", type=int, default=256)
    p_sample.add_argument("--dry-multiplier", type=float, default=0.0)
    p_sample.add_argument("--max-consecutive-time-shifts", type=int, default=4)
    p_sample.add_argument("--seed", type=int, default=42)
    p_sample.add_argument(
        "--device",
        default="auto",
        help="Device on remote ('auto', 'cuda', or 'cpu' to avoid colliding with GPU training).",
    )
    p_sample.add_argument("--skip-existing", action="store_true")
    p_sample.add_argument("--no-render-mp3", dest="render_mp3", action="store_false")
    p_sample.set_defaults(render_mp3=True)
    p_sample.add_argument("--mp3-bitrate", default="256k")
    p_sample.add_argument("--keep-wav", action="store_true")
    p_sample.add_argument("--push-checkpoint", action="store_true")
    p_sample.add_argument("--no-sync", action="store_true")
    p_sample.add_argument("--no-pull", action="store_true")
    p_sample.add_argument("--detach", action="store_true", help="Submit via exec -d and exit immediately.")
    p_sample.add_argument("--poll-interval", type=int, default=15)
    p_sample.add_argument("--extra-gen-args", default="")
    p_sample.add_argument("--dry-run", action="store_true")
    p_sample.set_defaults(func=cmd_sample)

    p_eval = sub.add_parser(
        "eval",
        help="Run remote multi-GPU eval_suite + Salamander MP3 rendering and pull results locally.",
    )
    p_eval.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_eval.add_argument(
        "--checkpoint",
        default=f"{DEFAULT_RUN_DIR}/best_inference.pt",
        help="Checkpoint path relative to workspace root.",
    )
    p_eval.add_argument(
        "--output-dir",
        required=True,
        help="Eval output directory relative to workspace root (e.g., outputs/eval_s1_step5000).",
    )
    p_eval.add_argument("--local-dir", default=None, help="Override local pull destination.")
    p_eval.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Max new tokens per sample (default: infer checkpoint max_seq_len - 8).",
    )
    p_eval.add_argument("--spec-json", default=None)
    p_eval.add_argument("--gpus", default=None)
    p_eval.add_argument("--min-new-tokens", type=int, default=None)
    p_eval.add_argument("--dry-multiplier", type=float, default=None)
    p_eval.add_argument("--skip-existing", action="store_true")
    p_eval.add_argument("--no-render-mp3", dest="render_mp3", action="store_false")
    p_eval.set_defaults(render_mp3=True)
    p_eval.add_argument("--mp3-bitrate", default="256k")
    p_eval.add_argument("--keep-wav", action="store_true")
    p_eval.add_argument("--push-checkpoint", action="store_true")
    p_eval.add_argument("--no-sync", action="store_true")
    p_eval.add_argument("--no-pull", action="store_true")
    p_eval.add_argument("--detach", action="store_true", help="Submit via exec -d and exit immediately.")
    p_eval.add_argument("--poll-interval", type=int, default=15)
    p_eval.add_argument("--extra-eval-args", default="")
    p_eval.add_argument("--dry-run", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_launch = sub.add_parser(
        "launch",
        help="Launch detached remote corpus preparation and/or multi-GPU training.",
    )
    p_launch.add_argument("--remote-dir", default=None, help=remote_dir_help)
    p_launch.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_launch.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_launch.add_argument("--raw-dir", default="/tmp/nocturne_raw")
    p_launch.add_argument("--prepare", action="store_true", help="Download & tokenize v3 shards.")
    p_launch.add_argument("--force-prepare", action="store_true", help="Rebuild shards if present.")
    p_launch.add_argument("--keep-raw", action="store_true", help="Keep raw MIDI in --raw-dir.")
    p_launch.add_argument("--prep-workers", type=int, default=4)
    p_launch.add_argument("--extra-prep-args", default="")
    p_launch.add_argument("--train", action="store_true", help="Run PianoTransformer training.")
    p_launch.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="Number of GPUs to use (default: auto-detect all visible CUDA GPUs on remote).",
    )
    p_launch.add_argument("--preset", default="large")
    p_launch.add_argument("--context-length", type=int, default=2048)
    p_launch.add_argument("--rope-theta", type=float, default=None)
    p_launch.add_argument("--batch-size", type=int, default=8)
    p_launch.add_argument("--grad-accum-steps", type=int, default=4)
    p_launch.add_argument("--max-steps", type=int, default=15000)
    p_launch.add_argument("--lr", type=float, default=4e-4)
    p_launch.add_argument("--min-lr", type=float, default=3e-5)
    p_launch.add_argument("--warmup-steps", type=int, default=500)
    p_launch.add_argument("--weight-decay", type=float, default=0.1)
    p_launch.add_argument("--grad-clip", type=float, default=1.0)
    p_launch.add_argument("--precision", default="auto")
    p_launch.add_argument("--piece-sampling", default="chunk")
    p_launch.add_argument("--composer-sampling", default="natural")
    p_launch.add_argument("--bos-sample-prob", type=float, default=0.15)
    p_launch.add_argument("--eos-sample-prob", type=float, default=0.15)
    p_launch.add_argument("--pitch-shift-range", type=int, default=6)
    p_launch.add_argument("--time-stretch-range", type=float, default=0.05)
    p_launch.add_argument("--style-dropout-prob", type=float, default=0.15)
    p_launch.add_argument("--length-dropout-prob", type=float, default=0.15)
    p_launch.add_argument("--no-random-crop", dest="random_crop", action="store_false")
    p_launch.set_defaults(random_crop=True)
    p_launch.add_argument("--gradient-checkpointing", action="store_true")
    p_launch.add_argument("--eval-interval", type=int, default=500)
    p_launch.add_argument("--eval-max-batches", type=int, default=50)
    p_launch.add_argument("--log-interval", type=int, default=50)
    p_launch.add_argument("--save-interval", type=int, default=500)
    p_launch.add_argument("--num-workers", type=int, default=2)
    p_launch.add_argument("--seed", type=int, default=42)
    p_launch.add_argument("--init-from", default=None)
    p_launch.add_argument(
        "--hf-data-repo",
        default=None,
        help="Optional HF dataset repo to auto-pull when --token-dir is missing on remote.",
    )
    p_launch.add_argument("--hf-data-subpath", default="")
    p_launch.add_argument(
        "--hf-model-repo",
        default=None,
        help="Optional HF model repo to auto-pull latest.pt when missing on remote.",
    )
    p_launch.add_argument("--hf-ckpt-subpath", default=DEFAULT_HF_CKPT_SUBPATH)
    p_launch.add_argument(
        "--hf-push-after",
        action="store_true",
        help="With --hf-model-repo, upload checkpoints/logs back to HF when training exits.",
    )
    p_launch.add_argument(
        "--hf-watch",
        action="store_true",
        help=(
            "With --hf-model-repo, watch --run-dir on the remote host and push updated "
            "checkpoints directly to HF during training."
        ),
    )
    p_launch.add_argument("--extra-train-args", default="")
    p_launch.add_argument("--no-sync", action="store_true")
    p_launch.add_argument("--dry-run", action="store_true")
    p_launch.set_defaults(func=cmd_launch)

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
