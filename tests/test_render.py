"""Unit tests for the FluidSynth MIDI-to-WAV preview renderer."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from nocturne.render import (
    RenderConfig,
    build_fluidsynth_command,
    render_directory,
    render_midi_to_wav,
)


def test_render_config_validation_and_command_construction(tmp_path: Path) -> None:
    sf_path = tmp_path / "piano.sf2"
    midi_path = tmp_path / "sample.mid"
    wav_path = tmp_path / "sample.wav"

    cfg = RenderConfig(
        soundfont_path=sf_path,
        sample_rate=48000,
        gain=0.75,
        fluidsynth_bin="/usr/bin/fluidsynth",
    )
    cmd = build_fluidsynth_command(midi_path, wav_path, cfg)
    assert cmd == [
        "/usr/bin/fluidsynth",
        "-ni",
        "-F",
        str(wav_path),
        "-r",
        "48000",
        "-g",
        "0.75",
        str(sf_path),
        str(midi_path),
    ]

    with pytest.raises(ValueError, match="sample_rate"):
        RenderConfig(soundfont_path=sf_path, sample_rate=4000)
    with pytest.raises(ValueError, match="gain"):
        RenderConfig(soundfont_path=sf_path, gain=0.0)


def test_missing_midi_soundfont_or_binary_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf_path = tmp_path / "piano.sf2"
    midi_path = tmp_path / "sample.mid"

    # Missing MIDI
    sf_path.write_bytes(b"RIFF")
    cfg = RenderConfig(soundfont_path=sf_path)
    with pytest.raises(FileNotFoundError, match="MIDI file not found"):
        render_midi_to_wav(midi_path, config=cfg)

    # Missing SoundFont
    midi_path.write_bytes(b"MThd")
    missing_sf_cfg = RenderConfig(soundfont_path=tmp_path / "missing.sf2")
    with pytest.raises(FileNotFoundError, match="SoundFont file not found"):
        render_midi_to_wav(midi_path, config=missing_sf_cfg)

    # Missing fluidsynth executable
    monkeypatch.setattr("nocturne.render.shutil.which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="FluidSynth executable"):
        render_midi_to_wav(midi_path, config=cfg)


def test_render_midi_and_directory_with_mocked_fluidsynth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf_path = tmp_path / "piano.sf2"
    sf_path.write_bytes(b"RIFF")
    in_dir = tmp_path / "midis"
    out_dir = tmp_path / "wavs"
    in_dir.mkdir()
    (in_dir / "a.mid").write_bytes(b"MThd")
    (in_dir / "b.midi").write_bytes(b"MThd")

    invoked_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        invoked_cmds.append(cmd)
        wav_target = Path(cmd[cmd.index("-F") + 1])
        wav_target.write_bytes(b"RIFFWAVE_AUDIO_DATA")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("nocturne.render.shutil.which", lambda _: "/usr/bin/fluidsynth")
    monkeypatch.setattr("nocturne.render.subprocess.run", fake_run)

    cfg = RenderConfig(soundfont_path=sf_path, sample_rate=44100, gain=0.6)
    rendered = render_directory(in_dir, out_dir, config=cfg)

    assert rendered == [out_dir / "a.wav", out_dir / "b.wav"]
    assert all(p.is_file() and p.stat().st_size > 0 for p in rendered)
    assert len(invoked_cmds) == 2
    assert invoked_cmds[0][-1] == str(in_dir / "a.mid")
    assert invoked_cmds[1][-1] == str(in_dir / "b.midi")


def test_render_raises_on_fluidsynth_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sf_path = tmp_path / "piano.sf2"
    midi_path = tmp_path / "sample.mid"
    sf_path.write_bytes(b"RIFF")
    midi_path.write_bytes(b"MThd")

    monkeypatch.setattr("nocturne.render.shutil.which", lambda _: "/usr/bin/fluidsynth")
    monkeypatch.setattr(
        "nocturne.render.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="bad sf2"),
    )

    cfg = RenderConfig(soundfont_path=sf_path)
    with pytest.raises(RuntimeError, match="bad sf2"):
        render_midi_to_wav(midi_path, config=cfg)
