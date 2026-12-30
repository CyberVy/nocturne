"""Offline MIDI-to-WAV audio preview rendering via sfizz (.sfz) and FluidSynth (.sf2).

Strictly decoupled from MIDI generation so rendering backends and instruments can
be swapped without touching model or sampling code.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

SALAMANDER_SF2_URL = (
    "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/"
    "SalamanderGrandPiano-SF2-V3+20200602.tar.xz"
)
SALAMANDER_SF2_FILENAME = "SalamanderGrandPiano-V3+20200602.sf2"
SALAMANDER_SFZ_URL = (
    "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/"
    "SalamanderGrandPiano-SFZ+FLAC-V3+20200602.tar.gz"
)
SALAMANDER_SFZ_DIRNAME = "SalamanderGrandPiano-SFZ"
DEFAULT_LOCAL_SOUNDFONT_DIR = Path("data/soundfonts")
DEFAULT_LOCAL_TOOLS_DIR = Path("data/tools")
VALID_BACKENDS: tuple[str, ...] = ("auto", "sfizz", "fluidsynth")

DEFAULT_SOUNDFONT_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf2/default-GM.sf2"),
    Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
    Path("/usr/share/soundfonts/default.sf2"),
)


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for offline MIDI-to-WAV rendering (sfizz or FluidSynth)."""

    soundfont_path: Path
    sample_rate: int = 44100
    gain: float = 0.6
    fluidsynth_bin: str = "fluidsynth"
    sfizz_bin: str | None = None
    backend: str = "auto"
    sfizz_quality: int = 2
    sfizz_polyphony: int = 128

    def __post_init__(self) -> None:
        object.__setattr__(self, "soundfont_path", Path(self.soundfont_path))
        if self.sample_rate < 8000:
            raise ValueError(f"sample_rate must be >= 8000, got {self.sample_rate}")
        if not (0.0 < self.gain <= 10.0):
            raise ValueError(f"gain must be in (0.0, 10.0], got {self.gain}")
        if not self.fluidsynth_bin:
            raise ValueError("fluidsynth_bin must be a non-empty executable name or path")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {self.backend!r}")
        if self.sfizz_quality < 0:
            raise ValueError(f"sfizz_quality must be >= 0, got {self.sfizz_quality}")
        if self.sfizz_polyphony < 1:
            raise ValueError(f"sfizz_polyphony must be >= 1, got {self.sfizz_polyphony}")


def resolve_render_backend(soundfont_path: str | Path, backend: str = "auto") -> str:
    """Resolve rendering backend ('sfizz' or 'fluidsynth') from override or file extension."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
    if backend != "auto":
        return backend
    suffix = Path(soundfont_path).suffix.lower()
    if suffix == ".sfz":
        return "sfizz"
    return "fluidsynth"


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


def find_default_soundfont(
    soundfont_dir: str | Path | None = None,
    *,
    backend: str = "auto",
    sfizz_bin: str | None = None,
) -> Path | None:
    """Locate a SoundFont/SFZ instrument with priority:
    1. NOCTURNE_SOUNDFONT environment variable
    2. Local cached SFZ instruments under data/soundfonts/ (when sfizz_render is available)
    3. Local cached concert grand SF2 under data/soundfonts/ (Salamander first)
    4. System General MIDI SoundFonts (e.g. FluidR3_GM.sf2)
    """
    env_path = os.environ.get("NOCTURNE_SOUNDFONT")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate

    allow_sfz = backend == "sfizz" or (
        backend == "auto" and resolve_sfizz_binary(sfizz_bin) is not None
    )
    if allow_sfz:
        for local_dir in _candidate_local_soundfont_dirs(soundfont_dir):
            if not local_dir.is_dir():
                continue
            sfz_matches = _find_local_sfz_instruments(local_dir)
            if sfz_matches:
                return sfz_matches[0]
        if backend == "sfizz":
            return None

    for local_dir in _candidate_local_soundfont_dirs(soundfont_dir):
        if not local_dir.is_dir():
            continue
        preferred = local_dir / SALAMANDER_SF2_FILENAME
        if preferred.is_file() and preferred.stat().st_size > 0:
            return preferred
        for candidate in sorted(local_dir.glob("*.sf2")):
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate

    for candidate in DEFAULT_SOUNDFONT_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def _is_tar_archive(url: str) -> bool:
    lower = url.lower()
    return any(
        lower.endswith(suffix) for suffix in (".tar.xz", ".tar.bz2", ".tar.gz", ".tgz", ".tar")
    )


def download_concert_grand_soundfont(
    dest_dir: str | Path = DEFAULT_LOCAL_SOUNDFONT_DIR,
    *,
    url: str = SALAMANDER_SF2_URL,
    filename: str = SALAMANDER_SF2_FILENAME,
    force: bool = False,
) -> Path:
    """Idempotently download and extract an open-license solo piano SF2 into dest_dir."""
    target_dir = Path(dest_dir)
    target_path = target_dir / filename
    if not force and target_path.is_file() and target_path.stat().st_size > 0:
        return target_path

    target_dir.mkdir(parents=True, exist_ok=True)
    archive_fd, archive_tmp_str = tempfile.mkstemp(prefix=".download_", dir=target_dir)
    os.close(archive_fd)
    archive_tmp = Path(archive_tmp_str)
    extracted_tmp: Path | None = None

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nocturne/0.1"})
        with urllib.request.urlopen(req, timeout=300) as response, archive_tmp.open("wb") as out_f:
            shutil.copyfileobj(response, out_f, length=1024 * 1024)

        if _is_tar_archive(url):
            extracted_fd, extracted_tmp_str = tempfile.mkstemp(
                prefix=".extract_", suffix=".sf2", dir=target_dir
            )
            os.close(extracted_fd)
            extracted_tmp = Path(extracted_tmp_str)

            with tarfile.open(archive_tmp, mode="r:*") as tar:
                sf2_members = [
                    m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(".sf2")
                ]
                if not sf2_members:
                    raise RuntimeError(f"No .sf2 file found inside SoundFont archive from {url}")
                member = sf2_members[0]
                src_stream = tar.extractfile(member)
                if src_stream is None:
                    raise RuntimeError(f"Failed to read {member.name} from SoundFont archive")
                with src_stream, extracted_tmp.open("wb") as dst_f:
                    shutil.copyfileobj(src_stream, dst_f, length=1024 * 1024)

            if extracted_tmp.stat().st_size == 0:
                raise RuntimeError(f"Extracted SoundFont from {url} is empty")
            os.replace(extracted_tmp, target_path)
            extracted_tmp = None
        else:
            if archive_tmp.stat().st_size == 0:
                raise RuntimeError(f"Downloaded SoundFont from {url} is empty")
            os.replace(archive_tmp, target_path)
            archive_tmp = Path()
    finally:
        if extracted_tmp is not None and extracted_tmp.exists():
            extracted_tmp.unlink()
        if str(archive_tmp) and archive_tmp.exists():
            archive_tmp.unlink()

    return target_path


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


def build_fluidsynth_command(
    midi_path: str | Path,
    wav_path: str | Path,
    config: RenderConfig,
) -> list[str]:
    """Build the FluidSynth 2.x CLI command for non-interactive WAV rendering."""
    return [
        config.fluidsynth_bin,
        "-ni",
        "-F",
        str(Path(wav_path)),
        "-r",
        str(config.sample_rate),
        "-g",
        f"{config.gain:g}",
        str(config.soundfont_path),
        str(Path(midi_path)),
    ]


def render_midi_to_wav(
    midi_path: str | Path,
    wav_path: str | Path | None = None,
    *,
    config: RenderConfig,
) -> Path:
    """Render a single MIDI file to a WAV file using sfizz (.sfz) or FluidSynth (.sf2)."""
    src_midi = Path(midi_path)
    if not src_midi.is_file():
        raise FileNotFoundError(f"MIDI file not found: {src_midi}")
    if not config.soundfont_path.is_file():
        raise FileNotFoundError(f"Instrument/SoundFont file not found: {config.soundfont_path}")

    backend = resolve_render_backend(config.soundfont_path, config.backend)
    dest_wav = Path(wav_path) if wav_path is not None else src_midi.with_suffix(".wav")
    dest_wav.parent.mkdir(parents=True, exist_ok=True)

    if backend == "sfizz":
        resolved_sfizz = resolve_sfizz_binary(config.sfizz_bin)
        if resolved_sfizz is None:
            raise FileNotFoundError(
                "sfizz_render executable not found in PATH or data/tools/sfizz/. "
                "Download sfizz-programs macOS/Linux release or pass --sfizz-bin."
            )
        cmd = build_sfizz_command(src_midi, dest_wav, config, sfizz_bin=resolved_sfizz)
        engine_name = "sfizz_render"
    else:
        resolved_bin = shutil.which(config.fluidsynth_bin)
        if resolved_bin is None:
            raise FileNotFoundError(
                f"FluidSynth executable '{config.fluidsynth_bin}' not found in PATH. "
                "Install fluidsynth (e.g. `apt-get install fluidsynth fluid-soundfont-gm`)."
            )
        resolved_config = RenderConfig(
            soundfont_path=config.soundfont_path,
            sample_rate=config.sample_rate,
            gain=config.gain,
            fluidsynth_bin=resolved_bin,
            backend="fluidsynth",
        )
        cmd = build_fluidsynth_command(src_midi, dest_wav, resolved_config)
        engine_name = "FluidSynth"

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"{engine_name} failed rendering {src_midi}: {detail}")
    if not dest_wav.is_file() or dest_wav.stat().st_size == 0:
        raise RuntimeError(f"{engine_name} exited 0 but produced no audio at {dest_wav}")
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
        path for path in src_dir.iterdir() if path.is_file() and path.suffix.lower() in {".mid", ".midi"}
    )
    if not midi_files:
        raise FileNotFoundError(f"No .mid or .midi files found in {src_dir}")

    rendered: list[Path] = []
    for midi_file in midi_files:
        wav_file = dest_dir / f"{midi_file.stem}.wav"
        rendered.append(render_midi_to_wav(midi_file, wav_file, config=config))
    return rendered
