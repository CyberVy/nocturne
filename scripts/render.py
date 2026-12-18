"""CLI entry point for rendering MIDI files to WAV audio previews via FluidSynth."""

from __future__ import annotations

import argparse
from pathlib import Path

from nocturne.render import (
    RenderConfig,
    find_default_soundfont,
    render_directory,
    render_midi_to_wav,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a MIDI file or directory of MIDI files to WAV via FluidSynth."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a .mid/.midi file or a directory containing MIDI files.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output .wav path (for single file) or output directory (for directory input).",
    )
    parser.add_argument(
        "--soundfont",
        "-sf",
        type=Path,
        default=None,
        help="Path to a .sf2 SoundFont (defaults to NOCTURNE_SOUNDFONT or system FluidR3_GM.sf2).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=44100,
        help="Output WAV sample rate in Hz (default: 44100).",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=0.6,
        help="FluidSynth output gain in (0.0, 10.0] (default: 0.6).",
    )
    parser.add_argument(
        "--fluidsynth-bin",
        default="fluidsynth",
        help="FluidSynth executable name or path (default: fluidsynth).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    soundfont = args.soundfont or find_default_soundfont()
    if soundfont is None:
        raise FileNotFoundError(
            "No SoundFont specified and no default .sf2 found. Pass --soundfont /path/to/piano.sf2."
        )

    config = RenderConfig(
        soundfont_path=soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
        fluidsynth_bin=args.fluidsynth_bin,
    )

    if args.input_path.is_dir():
        outputs = render_directory(args.input_path, args.output, config=config)
        for path in outputs:
            print(f"Rendered: {path}")
    else:
        wav_path = render_midi_to_wav(args.input_path, args.output, config=config)
        print(f"Rendered: {wav_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
