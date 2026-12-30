"""CLI entry point for rendering MIDI files to WAV/MP3 via sfizz (.sfz) or FluidSynth (.sf2)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from nocturne.render import (
    DEFAULT_LOCAL_SOUNDFONT_DIR,
    VALID_BACKENDS,
    RenderConfig,
    download_concert_grand_soundfont,
    find_default_soundfont,
    render_directory,
    render_midi_to_wav,
    resolve_render_backend,
)


def encode_wav_to_mp3(
    wav_path: Path,
    mp3_path: Path | None = None,
    *,
    bitrate: str = "256k",
    ffmpeg_bin: str = "ffmpeg",
    keep_wav: bool = False,
) -> Path:
    """Transcode a WAV file to MP3 via ffmpeg and optionally remove the intermediate WAV."""
    resolved_ffmpeg = shutil.which(ffmpeg_bin)
    if resolved_ffmpeg is None:
        raise FileNotFoundError(
            f"FFmpeg executable '{ffmpeg_bin}' not found in PATH for MP3 encoding."
        )
    dest_mp3 = mp3_path if mp3_path is not None else wav_path.with_suffix(".mp3")
    dest_mp3.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            resolved_ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(dest_mp3),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {wav_path}: {proc.stderr.strip()}")
    if not keep_wav:
        wav_path.unlink(missing_ok=True)
    return dest_mp3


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
            "Path to a .sfz instrument or .sf2 SoundFont "
            "(priority: --soundfont > NOCTURNE_SOUNDFONT > data/soundfonts/*.sfz > *.sf2 > GM)."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="auto",
        help="Synthesis backend: auto (by extension), sfizz (.sfz), or fluidsynth (.sf2).",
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
    parser.add_argument(
        "--sfizz-bin",
        default=None,
        help="Optional path to sfizz_render (auto-detected in PATH and data/tools/sfizz/).",
    )
    parser.add_argument(
        "--sfizz-quality",
        type=int,
        default=2,
        help="sfizz resampling quality (default: 2).",
    )
    parser.add_argument(
        "--sfizz-polyphony",
        type=int,
        default=128,
        help="sfizz maximum polyphony (default: 128).",
    )
    parser.add_argument(
        "--mp3",
        action="store_true",
        help="Transcode rendered WAV file(s) to MP3 via ffmpeg.",
    )
    parser.add_argument(
        "--mp3-bitrate",
        default="256k",
        help="MP3 bitrate when --mp3 is set (default: 256k).",
    )
    parser.add_argument(
        "--keep-wav",
        action="store_true",
        help="Keep intermediate .wav file(s) when --mp3 is set.",
    )
    parser.add_argument(
        "--ffmpeg-bin",
        default="ffmpeg",
        help="FFmpeg executable name or path for --mp3 encoding (default: ffmpeg).",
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
        or find_default_soundfont(
            soundfont_dir=args.soundfont_dir,
            backend=args.backend,
            sfizz_bin=args.sfizz_bin,
        )
    )
    if soundfont is None:
        raise FileNotFoundError(
            "No instrument specified and no default .sfz/.sf2 found. "
            "Pass --soundfont /path/to/piano.sfz (or .sf2) or run with --download-soundfont."
        )

    config = RenderConfig(
        soundfont_path=soundfont,
        sample_rate=args.sample_rate,
        gain=args.gain,
        fluidsynth_bin=args.fluidsynth_bin,
        sfizz_bin=args.sfizz_bin,
        backend=args.backend,
        sfizz_quality=args.sfizz_quality,
        sfizz_polyphony=args.sfizz_polyphony,
    )

    active_backend = resolve_render_backend(soundfont, args.backend)
    print(f"Using {active_backend}: {soundfont}")
    if args.input_path.is_dir():
        wav_paths = render_directory(args.input_path, args.output, config=config)
        for wav_path in wav_paths:
            if args.mp3:
                mp3_path = encode_wav_to_mp3(
                    wav_path,
                    bitrate=args.mp3_bitrate,
                    ffmpeg_bin=args.ffmpeg_bin,
                    keep_wav=args.keep_wav,
                )
                print(f"Rendered: {mp3_path}")
            else:
                print(f"Rendered: {wav_path}")
    else:
        wav_dest = (
            args.output.with_suffix(".wav")
            if (args.mp3 and args.output is not None and args.output.suffix.lower() == ".mp3")
            else args.output
        )
        wav_path = render_midi_to_wav(args.input_path, wav_dest, config=config)
        if args.mp3:
            mp3_dest = (
                args.output
                if (args.output is not None and args.output.suffix.lower() == ".mp3")
                else wav_path.with_suffix(".mp3")
            )
            mp3_path = encode_wav_to_mp3(
                wav_path,
                mp3_dest,
                bitrate=args.mp3_bitrate,
                ffmpeg_bin=args.ffmpeg_bin,
                keep_wav=args.keep_wav,
            )
            print(f"Rendered: {mp3_path}")
        else:
            print(f"Rendered: {wav_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
