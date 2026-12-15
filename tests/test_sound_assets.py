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
            if name == "page_turn":
                assert 0.34 <= n / 44100 <= 0.45
            elif name == "file_write":
                assert 0.30 <= n / 44100 <= 0.42
            else:
                limit = 0.7 if name.startswith(("bell", "chime")) else 0.25
                assert 0.06 <= n / 44100 <= limit, name
            samples = struct.unpack(f"<{n}h", wav.readframes(n))
        assert samples[0] == samples[-1] == 0, name
        assert max(map(abs, samples)) / 32767 < 0.17, name
        assert 0.02 <= math.sqrt(sum(x * x for x in samples) / n) / 32767 < 0.05, name


def test_pencil_pressure_is_spread_across_the_stroke() -> None:
    """A single 20 ms hit carried 43% of the energy in the drum-like write."""
    with wave.open(str(media_path / "file_write.wav")) as wav:
        width = wav.getframerate() // 50
        n = wav.getnframes()
        samples = struct.unpack(f"<{n}h", wav.readframes(n))
    energy = [x * x for x in samples]
    window = sum(energy[:width])
    strongest = window
    for i in range(width, n):
        window += energy[i] - energy[i - width]
        strongest = max(strongest, window)
    assert strongest < 0.22 * sum(energy)


def test_page_turn_has_a_lift_sweep_and_landing() -> None:
    """Keep the extra time audible even if a future score changes the texture."""
    with wave.open(str(media_path / "page_turn.wav")) as wav:
        rate = wav.getframerate()
        n = wav.getnframes()
        samples = struct.unpack(f"<{n}h", wav.readframes(n))

    def rms(start_ms: int, end_ms: int) -> float:
        part = samples[start_ms * rate // 1000 : end_ms * rate // 1000]
        return math.sqrt(sum(x * x for x in part) / len(part))

    lift, sweep, landing = rms(0, 100), rms(140, 260), rms(290, 380)
    assert rms(100, 140) < lift < sweep
    assert rms(265, 290) < min(sweep, landing)
    assert landing > 0.5 * sweep


def test_shutter_stands_out_from_shell_tap_and_page_turn() -> None:
    """Only the shutter has a strong release and return around a quiet gap."""

    def energy_shares(name: str) -> tuple[float, float, float]:
        with wave.open(str(media_path / f"{name}.wav")) as wav:
            rate = wav.getframerate()
            n = wav.getnframes()
            samples = struct.unpack(f"<{n}h", wav.readframes(n))
        energy = [x * x for x in samples]
        total = sum(energy)

        def share(start_ms: int, end_ms: int) -> float:
            return sum(energy[start_ms * rate // 1000 : end_ms * rate // 1000]) / total

        return share(0, 45), share(45, 75), share(120, 180)

    release, gap, snap = energy_shares("camera_shutter")
    paper_start, _, _ = energy_shares("page_turn")
    _, _, tap_tail = energy_shares("seashell_click")
    assert paper_start < 0.15 < release
    assert gap < 0.03
    assert tap_tail < 0.25 < snap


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
        with (
            wave.open(str(media_path / path.name)) as shipped,
            wave.open(str(path)) as generated,
        ):
            assert generated.getparams() == shipped.getparams(), path.name
            n = shipped.getnframes()
            expected = struct.unpack(f"<{n}h", shipped.readframes(n))
            actual = struct.unpack(f"<{n}h", generated.readframes(n))
        # A libm rounding difference can push a sample across a PCM16 boundary.
        max_delta = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
        assert max_delta <= 1, path.name
    assert {p.stem for p in voice.glob("*.wav")} == VOICE
    for path in voice.glob("*.wav"):
        with wave.open(str(path)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
                8000,
                1,
                2,
            )
            if path.stem == "read":
                assert 0.34 <= wav.getnframes() / 8000 <= 0.45
            else:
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
