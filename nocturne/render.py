"""FluidSynth CLI wrapper for rendering generated MIDI files into WAV audio previews.

Strictly decoupled from MIDI generation so FluidSynth can later be swapped for
local Kontakt/DAW rendering without touching model or sampling code.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SOUNDFONT_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf2/default-GM.sf2"),
    Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
    Path("/usr/share/soundfonts/default.sf2"),
)


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for FluidSynth offline MIDI-to-WAV rendering."""

    soundfont_path: Path
    sample_rate: int = 44100
    gain: float = 0.6
    fluidsynth_bin: str = "fluidsynth"

    def __post_init__(self) -> None:
        object.__setattr__(self, "soundfont_path", Path(self.soundfont_path))
        if self.sample_rate < 8000:
            raise ValueError(f"sample_rate must be >= 8000, got {self.sample_rate}")
        if not (0.0 < self.gain <= 10.0):
            raise ValueError(f"gain must be in (0.0, 10.0], got {self.gain}")
        if not self.fluidsynth_bin:
            raise ValueError("fluidsynth_bin must be a non-empty executable name or path")


def find_default_soundfont() -> Path | None:
    """Locate a SoundFont (.sf2) via NOCTURNE_SOUNDFONT or standard system paths."""
    env_path = os.environ.get("NOCTURNE_SOUNDFONT")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate
    for candidate in DEFAULT_SOUNDFONT_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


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
    """Render a single MIDI file to a WAV file using the FluidSynth CLI."""
    src_midi = Path(midi_path)
    if not src_midi.is_file():
        raise FileNotFoundError(f"MIDI file not found: {src_midi}")
    if not config.soundfont_path.is_file():
        raise FileNotFoundError(f"SoundFont file not found: {config.soundfont_path}")

    resolved_bin = shutil.which(config.fluidsynth_bin)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"FluidSynth executable '{config.fluidsynth_bin}' not found in PATH. "
            "Install fluidsynth (e.g. `apt-get install fluidsynth fluid-soundfont-gm`)."
        )

    dest_wav = Path(wav_path) if wav_path is not None else src_midi.with_suffix(".wav")
    dest_wav.parent.mkdir(parents=True, exist_ok=True)

    resolved_config = RenderConfig(
        soundfont_path=config.soundfont_path,
        sample_rate=config.sample_rate,
        gain=config.gain,
        fluidsynth_bin=resolved_bin,
    )
    cmd = build_fluidsynth_command(src_midi, dest_wav, resolved_config)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"FluidSynth failed rendering {src_midi}: {detail}")
    if not dest_wav.is_file() or dest_wav.stat().st_size == 0:
        raise RuntimeError(f"FluidSynth exited 0 but produced no audio at {dest_wav}")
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
