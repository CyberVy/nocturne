"""Offline MIDI-to-WAV audio preview rendering via sfizz (.sfz).

Strictly decoupled from MIDI generation so SFZ instruments can be swapped
without touching model or sampling code.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

SALAMANDER_SFZ_URL = (
    "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/"
    "SalamanderGrandPiano-SFZ+FLAC-V3+20200602.tar.gz"
)
SALAMANDER_SFZ_DIRNAME = "SalamanderGrandPiano-SFZ"
DEFAULT_LOCAL_SOUNDFONT_DIR = Path("data/soundfonts")
DEFAULT_LOCAL_TOOLS_DIR = Path("data/tools")


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for offline MIDI-to-WAV rendering via sfizz."""

    soundfont_path: Path
    sample_rate: int = 44100
    sfizz_bin: str | None = None
    sfizz_quality: int = 2
    sfizz_polyphony: int = 128

    def __post_init__(self) -> None:
        object.__setattr__(self, "soundfont_path", Path(self.soundfont_path))
        if self.sample_rate < 8000:
            raise ValueError(f"sample_rate must be >= 8000, got {self.sample_rate}")
        if self.sfizz_quality < 0:
            raise ValueError(f"sfizz_quality must be >= 0, got {self.sfizz_quality}")
        if self.sfizz_polyphony < 1:
            raise ValueError(f"sfizz_polyphony must be >= 1, got {self.sfizz_polyphony}")


def resolve_sfizz_binary(sfizz_bin: str | None = None) -> str | None:
    """Locate the ``sfizz_render`` CLI executable (explicit path, env, PATH, or data/tools/)."""
    candidates: list[str] = []
    if sfizz_bin:
        candidates.append(sfizz_bin)
    env_bin = os.environ.get("NOCTURNE_SFIZZ_BIN")
    if env_bin:
        candidates.append(env_bin)
    candidates.extend(("sfizz_render", "sfizz-render"))

    for cand in candidates:
        cand_path = Path(cand)
        if cand_path.is_file() and os.access(cand_path, os.X_OK):
            return str(cand_path)
        found = shutil.which(cand)
        if found is not None:
            return found

    repo_root = Path(__file__).resolve().parents[1]
    for tools_dir in (DEFAULT_LOCAL_TOOLS_DIR, repo_root / DEFAULT_LOCAL_TOOLS_DIR):
        if not tools_dir.is_dir():
            continue
        for name in ("sfizz_render", "sfizz-render"):
            for match in sorted(tools_dir.rglob(name)):
                if match.is_file() and os.access(match, os.X_OK):
                    return str(match)
    return None


def _candidate_local_soundfont_dirs(soundfont_dir: str | Path | None = None) -> tuple[Path, ...]:
    if soundfont_dir is not None:
        return (Path(soundfont_dir),)
    cwd_dir = DEFAULT_LOCAL_SOUNDFONT_DIR
    repo_dir = Path(__file__).resolve().parents[1] / DEFAULT_LOCAL_SOUNDFONT_DIR
    if cwd_dir.resolve() == repo_dir.resolve():
        return (cwd_dir,)
    return (cwd_dir, repo_dir)


def _find_local_sfz_instruments(local_dir: Path) -> list[Path]:
    """Return non-empty .sfz files in ``local_dir`` (up to depth 3), preferring full grand banks."""
    found: list[Path] = []
    for path in sorted(local_dir.rglob("*.sfz")):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        if len(path.relative_to(local_dir).parts) <= 3:
            found.append(path)

    # Prefer Piano in 162 -> Salamander -> Maestro -> any other .sfz.
    def _rank(p: Path) -> tuple[int, str]:
        lower = str(p).lower()
        if "162" in lower:
            return (0, lower)
        if "salamander" in lower:
            return (1, lower)
        if "maestro" in lower:
            return (2, lower)
        return (3, lower)

    return sorted(found, key=_rank)


def find_default_soundfont(soundfont_dir: str | Path | None = None) -> Path | None:
    """Locate an SFZ instrument with priority:
    1. NOCTURNE_SOUNDFONT environment variable
    2. Local cached .sfz instruments under data/soundfonts/
    """
    env_path = os.environ.get("NOCTURNE_SOUNDFONT")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate

    for local_dir in _candidate_local_soundfont_dirs(soundfont_dir):
        if not local_dir.is_dir():
            continue
        sfz_matches = _find_local_sfz_instruments(local_dir)
        if sfz_matches:
            return sfz_matches[0]
    return None


def build_sfizz_command(
    midi_path: str | Path,
    wav_path: str | Path,
    config: RenderConfig,
    *,
    sfizz_bin: str,
) -> list[str]:
    """Build the ``sfizz_render`` CLI command for non-interactive SFZ WAV rendering."""
    return [
        sfizz_bin,
        "--sfz",
        str(config.soundfont_path),
        "--midi",
        str(Path(midi_path)),
        "--wav",
        str(Path(wav_path)),
        "-s",
        str(config.sample_rate),
        "-q",
        str(config.sfizz_quality),
        "-p",
        str(config.sfizz_polyphony),
    ]


def render_midi_to_wav(
    midi_path: str | Path,
    wav_path: str | Path | None = None,
    *,
    config: RenderConfig,
) -> Path:
    """Render a single MIDI file to a WAV file using sfizz (.sfz)."""
    src_midi = Path(midi_path)
    if not src_midi.is_file():
        raise FileNotFoundError(f"MIDI file not found: {src_midi}")
    if not config.soundfont_path.is_file():
        raise FileNotFoundError(f"SFZ instrument file not found: {config.soundfont_path}")

    resolved_sfizz = resolve_sfizz_binary(config.sfizz_bin)
    if resolved_sfizz is None:
        raise FileNotFoundError(
            "sfizz_render executable not found in PATH or data/tools/. "
            "Install sfizz or pass --sfizz-bin."
        )

    dest_wav = Path(wav_path) if wav_path is not None else src_midi.with_suffix(".wav")
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_sfizz_command(src_midi, dest_wav, config, sfizz_bin=resolved_sfizz)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"sfizz_render failed rendering {src_midi}: {detail}")
    if not dest_wav.is_file() or dest_wav.stat().st_size == 0:
        raise RuntimeError(f"sfizz_render exited 0 but produced no audio at {dest_wav}")
    return dest_wav


def render_directory(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    config: RenderConfig,
) -> list[Path]:
    """Render all .mid/.midi files in a directory into WAV previews."""
    src_dir = Path(input_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"MIDI input directory not found: {src_dir}")

    dest_dir = Path(output_dir) if output_dir is not None else src_dir
    midi_files = sorted(
        path
        for path in src_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".mid", ".midi"}
    )
    if not midi_files:
        raise FileNotFoundError(f"No .mid or .midi files found in {src_dir}")

    rendered: list[Path] = []
    for midi_file in midi_files:
        wav_file = dest_dir / f"{midi_file.stem}.wav"
        rendered.append(render_midi_to_wav(midi_file, wav_file, config=config))
    return rendered
