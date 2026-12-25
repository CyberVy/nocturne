"""Local and remote (rexec) environment doctor and lightweight setup utility."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_SOUNDFONT_DIRS = (
    Path("data/soundfonts"),
    Path("/usr/share/sounds/sf2"),
    Path("/usr/share/soundfonts"),
    Path("/opt/homebrew/share/soundfonts"),
    Path("/usr/local/share/soundfonts"),
)


def _run_cmd(cmd: list[str], timeout: int = 30) -> tuple[int, str, str]:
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


def _probe_module(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
    except (ImportError, OSError) as exc:
        return {"installed": False, "version": None, "error": str(exc)}

    version = getattr(module, "__version__", None)
    if version is None:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"

    info: dict[str, Any] = {
        "installed": True,
        "version": version,
    }
    if name == "torch":
        cuda_available = bool(module.cuda.is_available())
        info["cuda_available"] = cuda_available
        info["cuda_version"] = getattr(module.version, "cuda", None)
        if cuda_available:
            props = module.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_mib"] = round(props.total_memory / (1024 * 1024))
            info["gpu_count"] = int(module.cuda.device_count())
        else:
            info["gpu_name"] = None
            info["gpu_vram_mib"] = None
            info["gpu_count"] = 0
    return info


def _probe_nvidia_smi() -> dict[str, Any]:
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return {"available": False, "gpus": []}

    code, out, err = _run_cmd(
        [
            binary,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    if code != 0:
        return {"available": False, "gpus": [], "error": err or out}

    gpus = [line.strip() for line in out.splitlines() if line.strip()]
    return {"available": True, "gpus": gpus}


def _find_soundfonts() -> list[str]:
    found: list[str] = []
    for directory in DEFAULT_SOUNDFONT_DIRS:
        if directory.is_dir():
            for path in sorted(directory.glob("*.sf2")):
                found.append(str(path))
    return found


def collect_local_report() -> dict[str, Any]:
    """Inspect the current host's Python, GPU, ML libraries, and FluidSynth readiness."""
    fluidsynth_path = shutil.which("fluidsynth")
    fluidsynth_version = None
    if fluidsynth_path is not None:
        code, out, err = _run_cmd([fluidsynth_path, "--version"])
        text = out or err
        if code == 0 and text:
            fluidsynth_version = text.splitlines()[0].strip()

    ffmpeg_path = shutil.which("ffmpeg")
    ffmpeg_version = None
    if ffmpeg_path is not None:
        code, out, err = _run_cmd([ffmpeg_path, "-version"])
        text = out or err
        if code == 0 and text:
            ffmpeg_version = text.splitlines()[0].strip()

    disk = shutil.disk_usage(os.getcwd())
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
        },
        "disk_free_gib": round(disk.free / (1024**3), 2),
        "nvidia_smi": _probe_nvidia_smi(),
        "packages": {
            "torch": _probe_module("torch"),
            "mido": _probe_module("mido"),
            "numpy": _probe_module("numpy"),
            "pytest": _probe_module("pytest"),
        },
        "fluidsynth": {
            "installed": fluidsynth_path is not None,
            "path": fluidsynth_path,
            "version": fluidsynth_version,
            "soundfonts": _find_soundfonts(),
        },
        "ffmpeg": {
            "installed": ffmpeg_path is not None,
            "path": ffmpeg_path,
            "version": ffmpeg_version,
        },
    }


DEFAULT_REMOTE_SUBDIR = "nocturne"
REMOTE_DIR_ENV_VAR = "NOCTURNE_REMOTE_DIR"


def _resolve_remote_dir(explicit: str | None) -> str:
    """Resolve remote workspace dir via --remote-dir > NOCTURNE_REMOTE_DIR > <remote pwd>/nocturne."""
    if explicit:
        return explicit.rstrip("/")
    env_dir = os.environ.get(REMOTE_DIR_ENV_VAR, "").strip()
    if env_dir:
        return env_dir.rstrip("/")
    rexec_bin = shutil.which("rexec")
    if rexec_bin is None:
        raise RuntimeError("rexec CLI not found in PATH")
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


def probe_remote(remote_dir: str, timeout: int = 120) -> dict[str, Any]:
    """Check rexec connectivity and execute this script on the remote host."""
    rexec_bin = shutil.which("rexec")
    if rexec_bin is None:
        raise RuntimeError("rexec CLI not found in PATH")

    status_code, status_out, status_err = _run_cmd([rexec_bin, "status"], timeout=30)
    if status_code != 0:
        raise RuntimeError(f"rexec status failed ({status_code}): {status_err or status_out}")

    script_path = Path(__file__).resolve()
    remote_script = f"{remote_dir.rstrip('/')}/scripts/remote_setup.py"
    mkdir_cmd = f"mkdir -p {shlex.quote(remote_dir.rstrip('/') + '/scripts')}"
    code, out, err = _run_cmd([rexec_bin, "exec", mkdir_cmd], timeout=30)
    if code != 0:
        raise RuntimeError(f"failed creating remote scripts dir: {err or out}")

    code, out, err = _run_cmd([rexec_bin, "push", str(script_path), remote_script], timeout=60)
    if code != 0:
        raise RuntimeError(f"failed pushing remote_setup.py: {err or out}")

    probe_cmd = f"cd {shlex.quote(remote_dir)} && python3 scripts/remote_setup.py --local --json"
    code, out, err = _run_cmd(
        [rexec_bin, "exec", "--timeout", str(timeout * 1000), probe_cmd],
        timeout=timeout,
    )
    if code != 0:
        raise RuntimeError(f"remote probe failed ({code}): {err or out}")

    report = json.loads(out)
    report["rexec_status"] = status_out
    return report


def install_remote_deps(
    remote_dir: str,
    install_fluidsynth: bool = False,
    install_soundfont: bool = False,
    timeout: int = 300,
) -> None:
    """Install lightweight missing runtime dependencies on the remote GPU instance."""
    rexec_bin = shutil.which("rexec")
    if rexec_bin is None:
        raise RuntimeError("rexec CLI not found in PATH")

    commands = [
        f"mkdir -p {shlex.quote(remote_dir)}",
        'python3 -c "import mido" 2>/dev/null || python3 -m pip install -q mido',
    ]
    if install_fluidsynth:
        commands.append(
            "(command -v fluidsynth >/dev/null 2>&1 && command -v ffmpeg >/dev/null 2>&1) || "
            "(apt-get update -qq && DEBIAN_FRONTEND=noninteractive "
            "apt-get install -y -qq fluidsynth fluid-soundfont-gm ffmpeg)"
        )
    if install_soundfont:
        commands.append(
            f"cd {shlex.quote(remote_dir)} && PYTHONPATH=. python3 scripts/render.py --download-soundfont"
        )

    full_cmd = " && ".join(commands)
    if not (install_fluidsynth or install_soundfont):
        code, out, err = _run_cmd(
            [rexec_bin, "exec", "--timeout", str(timeout * 1000), full_cmd],
            timeout=timeout,
        )
        if code != 0:
            raise RuntimeError(f"remote install failed ({code}): {err or out}")
        return

    code, out, err = _run_cmd([rexec_bin, "exec", "-d", full_cmd], timeout=60)
    if code != 0 or not out.strip():
        raise RuntimeError(f"failed submitting detached remote install ({code}): {err or out}")
    task_id = out.strip().splitlines()[-1].strip()

    deadline = time.monotonic() + max(60, timeout)
    while time.monotonic() < deadline:
        s_code, s_out, _ = _run_cmd([rexec_bin, "task", "status", task_id], timeout=30)
        if s_code != 0:
            time.sleep(10)
            continue
        status_line = next(
            (ln.strip() for ln in s_out.splitlines() if ln.strip().lower().startswith("status")),
            "",
        )
        exit_line = next(
            (ln.strip() for ln in s_out.splitlines() if ln.strip().lower().startswith("exit")),
            "",
        )
        low = status_line.lower()
        if any(tok in low for tok in ("failed", "killed", "error", "canceled", "cancelled")):
            _, log_out, log_err = _run_cmd([rexec_bin, "task", "logs", "--tail", "30", task_id])
            raise RuntimeError(
                f"remote install task {task_id} failed ({status_line} {exit_line}): "
                f"{log_out or log_err}"
            )
        if any(tok in low for tok in ("completed", "succeeded", "done")) or (
            "exited" in low and "running" not in low
        ):
            if exit_line and not exit_line.rstrip().endswith("0"):
                _, log_out, log_err = _run_cmd([rexec_bin, "task", "logs", "--tail", "30", task_id])
                raise RuntimeError(
                    f"remote install task {task_id} exited non-zero ({exit_line}): "
                    f"{log_out or log_err}"
                )
            return
        time.sleep(10)
    raise RuntimeError(f"remote install task {task_id} timed out after {timeout}s")


def format_report(title: str, report: dict[str, Any]) -> str:
    """Render an environment readiness report as readable plain text."""
    lines = [f"=== {title} ==="]
    if "rexec_status" in report:
        lines.append("rexec status:")
        for line in str(report["rexec_status"]).splitlines():
            lines.append(f"  {line}")

    lines.append(f"Host:       {report['hostname']} ({report['platform']})")
    lines.append(f"Workdir:    {report['cwd']} (free: {report['disk_free_gib']} GiB)")
    lines.append(f"Python:     {report['python']['version']} ({report['python']['executable']})")

    nvidia = report["nvidia_smi"]
    if nvidia["available"] and nvidia["gpus"]:
        lines.append(f"GPU (smi):  {'; '.join(nvidia['gpus'])}")
    else:
        lines.append("GPU (smi):  none")

    for pkg_name, pkg in report["packages"].items():
        if pkg["installed"]:
            detail = f"{pkg['version']}"
            if pkg_name == "torch":
                detail += (
                    f" (cuda={pkg['cuda_available']}, "
                    f"gpu={pkg['gpu_name']}, vram={pkg['gpu_vram_mib']} MiB)"
                )
        else:
            detail = f"MISSING ({pkg['error']})"
        lines.append(f"Package {pkg_name:<6}: {detail}")

    fs = report["fluidsynth"]
    if fs["installed"]:
        sf_info = ", ".join(fs["soundfonts"]) if fs["soundfonts"] else "none found"
        lines.append(f"FluidSynth: {fs['version'] or fs['path']} (soundfonts: {sf_info})")
    else:
        lines.append("FluidSynth: MISSING")

    ff = report.get("ffmpeg", {})
    if ff.get("installed"):
        lines.append(f"FFmpeg:     {ff.get('version') or ff.get('path')}")
    else:
        lines.append("FFmpeg:     MISSING")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect local and remote Nocturne environments.")
    parser.add_argument(
        "--local",
        action="store_true",
        help="Check the local host environment.",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Check the remote GPU host via rexec.",
    )
    parser.add_argument(
        "--remote-dir",
        default=None,
        help=(
            f"Remote workspace directory on the GPU host "
            f"(default: ${REMOTE_DIR_ENV_VAR} or <remote pwd>/nocturne)."
        ),
    )
    parser.add_argument(
        "--install-remote",
        action="store_true",
        help="Install missing lightweight Python packages (mido) on the remote host.",
    )
    parser.add_argument(
        "--install-fluidsynth",
        action="store_true",
        help=(
            "With --install-remote, also ensure fluidsynth, fluid-soundfont-gm, and ffmpeg "
            "are installed via apt."
        ),
    )
    parser.add_argument(
        "--install-soundfont",
        action="store_true",
        help=(
            "Idempotently download the Salamander Grand Piano SF2 into data/soundfonts/ "
            "(on remote when paired with --install-remote, or locally otherwise)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    run_local = args.local or (not args.remote and not args.install_remote)
    run_remote = args.remote or args.install_remote
    resolved_remote_dir = _resolve_remote_dir(args.remote_dir) if run_remote else ""

    if args.install_remote:
        install_remote_deps(
            remote_dir=resolved_remote_dir,
            install_fluidsynth=args.install_fluidsynth,
            install_soundfont=args.install_soundfont,
            timeout=900 if args.install_soundfont else 300,
        )
    elif args.install_soundfont:
        from nocturne.render import download_concert_grand_soundfont

        download_concert_grand_soundfont()

    results: dict[str, Any] = {}
    if run_local:
        results["local"] = collect_local_report()
    if run_remote:
        results["remote"] = probe_remote(remote_dir=resolved_remote_dir)

    if args.json:
        if len(results) == 1:
            print(json.dumps(next(iter(results.values())), indent=2))
        else:
            print(json.dumps(results, indent=2))
    else:
        sections = [
            format_report(f"{scope.upper()} ENVIRONMENT", payload)
            for scope, payload in results.items()
        ]
        print("\n\n".join(sections))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
