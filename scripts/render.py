"""CLI entry point for rendering MIDI files to WAV audio previews via FluidSynth."""

from __future__ import annotations

import argparse
from pathlib import Path

from nocturne.render import (
    DEFAULT_LOCAL_SOUNDFONT_DIR,
    RenderConfig,
    download_concert_grand_soundfont,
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
        nargs="?",
        default=None,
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
        help=(
            "Path to a .sf2 SoundFont "
            "(priority: --soundfont > NOCTURNE_SOUNDFONT > data/soundfonts/*.sf2 > system GM)."
        ),
    )
    parser.add_argument(
        "--download-soundfont",
        action="store_true",
        help="Idempotently download the open-license Salamander Grand Piano SF2 into data/soundfonts/.",
    )
    parser.add_argument(
        "--soundfont-dir",
        type=Path,
        default=DEFAULT_LOCAL_SOUNDFONT_DIR,
        help="Directory for cached concert grand SoundFonts (default: data/soundfonts).",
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
    parser = build_parser()
    args = parser.parse_args(argv)

    downloaded_sf2: Path | None = None
    if args.download_soundfont:
        downloaded_sf2 = download_concert_grand_soundfont(dest_dir=args.soundfont_dir)
        print(f"SoundFont ready: {downloaded_sf2}")
        if args.input_path is None:
            return 0

    if args.input_path is None:
        parser.error("input_path is required unless --download-soundfont is specified")

    soundfont = (
        args.soundfont
        or downloaded_sf2
        or find_default_soundfont(soundfont_dir=args.soundfont_dir)
    )
    if soundfont is None:
        raise FileNotFoundError(
            "No SoundFont specified and no default .sf2 found. "
            "Pass --soundfont /path/to/piano.sf2 or run with --download-soundfont."
        )

    config = RenderConfig(
        soundfont_path=soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
        fluidsynth_bin=args.fluidsynth_bin,
    )

    print(f"Using SoundFont: {soundfont}")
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
