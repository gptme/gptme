"""Contract for bundled sounds used by both gptme and external hooks."""

import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from gptme.cli.cmd_sound import _sound_names
from gptme.util.sound import media_path

LEGACY = {
    "bell",
    "chime",
    "sawing",
    "drilling",
    "seashell_click",
    "page_turn",
    "file_write",
    "camera_shutter",
}
LIFECYCLE = {"dispatch", "success", "cancel", "timeout", "error"}
VOICE = {"read", "camera", "action", *LIFECYCLE}


def test_cli_cues_are_short_and_quiet() -> None:
    available = _sound_names()
    assert set(available) >= LEGACY | LIFECYCLE
    for name in available:
        with wave.open(str(media_path / f"{name}.wav")) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
                44100,
                1,
                2,
            )
            n = wav.getnframes()
            limit = 0.7 if name.startswith(("bell", "chime")) else 0.25
            assert 0.06 <= n / 44100 <= limit, name
            samples = struct.unpack(f"<{n}h", wav.readframes(n))
        assert samples[0] == samples[-1] == 0, name
        assert max(map(abs, samples)) / 32767 < 0.17, name
        assert 0.02 <= math.sqrt(sum(x * x for x in samples) / n) / 32767 < 0.05, name


@pytest.mark.slow
def test_regenerate_sound_sets(tmp_path: Path) -> None:
    """The standalone script must reproduce shipped WAVs with no audio extras."""
    output = tmp_path / "desktop"
    voice = tmp_path / "phone"
    script = media_path.parent / "scripts/generate_sounds.py"
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(script),
            "--output",
            str(output),
            "--voice-dir",
            str(voice),
        ],
        check=True,
        cwd=tmp_path,
    )
    assert sorted(p.stem for p in output.glob("*.wav")) == _sound_names()
    for path in output.glob("*.wav"):
        assert path.read_bytes() == (media_path / path.name).read_bytes(), path.name
    assert {p.stem for p in voice.glob("*.wav")} == VOICE
    for path in voice.glob("*.wav"):
        with wave.open(str(path)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
                8000,
                1,
                2,
            )
            assert 0 < wav.getnframes() <= 2000

    # Individual generation (including bell options) must also work outside the repo.
    bell = tmp_path / "single.wav"
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(script),
            "--sound",
            "bell",
            "-d",
            "0.2",
            "-f",
            "660",
            "-v",
            "0.1",
            "-o",
            str(bell),
        ],
        check=True,
        cwd=tmp_path,
    )
    with wave.open(str(bell)) as wav:
        assert wav.getnframes() == 8820
        samples = struct.unpack("<8820h", wav.readframes(8820))
    assert max(map(abs, samples)) == pytest.approx(3277, abs=1)
