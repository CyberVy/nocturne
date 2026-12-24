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
from pathlib import Path

DEFAULT_REMOTE_DIR = "/kaggle/working/nocturne"
DEFAULT_TOKEN_DIR = "data/tokens_v3_multi"
DEFAULT_RUN_DIR = "checkpoints/v3_large_s1_ctx2048"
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
    remote_dir = args.remote_dir.rstrip("/")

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
    remote_token_dir = f"{args.remote_dir.rstrip('/')}/{token_rel}"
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
    remote_token_dir = f"{args.remote_dir.rstrip('/')}/{token_rel}"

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
    remote_run_dir = f"{args.remote_dir.rstrip('/')}/{run_rel}"
    remote_file = f"{remote_run_dir}/{args.remote_name or local_file.name}"

    _run([rexec_bin, "exec", f"mkdir -p {shlex.quote(remote_run_dir)}"])
    print(
        f"Pushing checkpoint ({local_file.stat().st_size / 1e6:.1f} MB): "
        f"{local_file} -> {remote_file}",
        flush=True,
    )
    _run([rexec_bin, "push", str(local_file), remote_file])
    print("Checkpoint push complete.", flush=True)
    return 0


def _build_remote_pipeline_script(args: argparse.Namespace) -> str:
    remote_dir = args.remote_dir.rstrip("/")
    token_rel = args.token_dir.strip("/")
    run_rel = args.run_dir.strip("/")
    raw_dir = args.raw_dir.rstrip("/")

    lines = [
        "set -euo pipefail",
        f"cd {shlex.quote(remote_dir)}",
        "export PYTHONPATH=.",
        "export PYTHONUNBUFFERED=1",
    ]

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

        if args.gpus > 1:
            launcher = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={args.gpus}",
            ]
        else:
            launcher = ["python3"]

        full_train_cmd = " ".join(shlex.quote(tok) for tok in [*launcher, *train_args])
        log_path = shlex.quote(f"{run_rel}/train.log")
        cmd_record = shlex.quote(f"{run_rel}/launch_cmd.txt")
        lines.extend(
            [
                f"mkdir -p {shlex.quote(run_rel)}",
                f"printf '%s\\n' {shlex.quote(full_train_cmd)} > {cmd_record}",
                f'echo "[train] Launching: {full_train_cmd}"',
                f"{full_train_cmd} 2>&1 | tee -a {log_path}",
            ]
        )

    return "\n".join(lines) + "\n"


def cmd_launch(args: argparse.Namespace) -> int:
    if not args.prepare and not args.train:
        raise RuntimeError("Specify at least one of --prepare or --train")

    rexec_bin = _require_rexec()
    script_body = _build_remote_pipeline_script(args)
    if args.dry_run:
        print("=== DRY RUN REMOTE SCRIPT ===")
        print(script_body, end="")
        return 0

    if not args.no_sync:
        cmd_sync(argparse.Namespace(remote_dir=args.remote_dir, skip_deps=False))

    remote_dir = args.remote_dir.rstrip("/")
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
    print(
        f"  Backup    : python3 scripts/remote_sync.py --run-dir {args.run_dir} --include-latest"
    )
    if args.prepare:
        print(f"  Save data : python3 scripts/remote_run.py pull-tokens --token-dir {args.token_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync code/shards and launch detached rexec prepare/train pipelines."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Push nocturne/ and scripts/ to remote and ensure mido.")
    p_sync.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    p_sync.add_argument("--skip-deps", action="store_true")
    p_sync.set_defaults(func=cmd_sync)

    p_pull = sub.add_parser("pull-tokens", help="Back up remote v3 token shards to local disk.")
    p_pull.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_pull.add_argument("--local-dir", default=None)
    p_pull.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    p_pull.set_defaults(func=cmd_pull_tokens)

    p_push_tok = sub.add_parser("push-tokens", help="Upload local v3 token shards to remote.")
    p_push_tok.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_push_tok.add_argument("--local-dir", default=None)
    p_push_tok.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    p_push_tok.set_defaults(func=cmd_push_tokens)

    p_push_ckpt = sub.add_parser("push-ckpt", help="Upload a local checkpoint to remote run dir.")
    p_push_ckpt.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_push_ckpt.add_argument("--local-file", default=None)
    p_push_ckpt.add_argument("--remote-name", default=None)
    p_push_ckpt.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    p_push_ckpt.set_defaults(func=cmd_push_ckpt)

    p_launch = sub.add_parser(
        "launch",
        help="Launch detached remote corpus preparation and/or multi-GPU training.",
    )
    p_launch.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR)
    p_launch.add_argument("--token-dir", default=DEFAULT_TOKEN_DIR)
    p_launch.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    p_launch.add_argument("--raw-dir", default="/tmp/nocturne_raw")
    p_launch.add_argument("--prepare", action="store_true", help="Download & tokenize v3 shards.")
    p_launch.add_argument("--force-prepare", action="store_true", help="Rebuild shards if present.")
    p_launch.add_argument("--keep-raw", action="store_true", help="Keep raw MIDI in --raw-dir.")
    p_launch.add_argument("--prep-workers", type=int, default=4)
    p_launch.add_argument("--extra-prep-args", default="")
    p_launch.add_argument("--train", action="store_true", help="Run PianoTransformer training.")
    p_launch.add_argument("--gpus", type=int, default=2)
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
