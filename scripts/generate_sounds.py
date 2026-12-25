#!/usr/bin/env python3
"""Render Felt, gptme's original set of tool and call sounds. No samples or DSP dependencies.

Times in the score are milliseconds, pitches are Hz. The voice renders are
band-limited copies of the desktop performance, with a tighter peak ceiling.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import struct
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

RATE = 44_100
VOICE_RATE = 8_000
MEDIA = Path(__file__).resolve().parents[1] / "media"

# Voice protocol name -> public gptme-util sound name.
VOICE = {
    "read": "page_turn",
    "camera": "camera_shutter",
    "action": "sawing",
    "dispatch": "dispatch",
    "success": "success",
    "cancel": "cancel",
    "timeout": "timeout",
    "error": "error",
}

# Duration in ms and RMS relative to digital full scale. Keep frequent,
# close-up work quieter than the less frequent changes of state.
SOUNDS = {
    "page_turn": (410, 0.0235),
    "file_write": (173, 0.028),
    "seashell_click": (79, 0.027),
    "camera_shutter": (206, 0.026),
    "sawing": (114, 0.029),
    "drilling": (152, 0.027),
    "dispatch": (190, 0.036),
    "success": (235, 0.034),
    "cancel": (160, 0.034),
    "timeout": (200, 0.042),
    "error": (209, 0.038),
    "bell": (590, 0.034),
    "chime": (650, 0.031),
    "chime_clean_ring": (289, 0.033),
    "chime_complex_ring": (355, 0.033),
    "chime_improved": (415, 0.032),
}


def _frames(ms: float) -> int:
    return round(ms * RATE / 1000)


def _rise(x: float) -> float:
    """Half a raised cosine, including zero slope at each end."""
    return 0.5 - 0.5 * math.cos(math.pi * min(x, 1.0))


# Material modes as (frequency ratio, relative amplitude, relative damping).
# A short-lived, slightly inharmonic rim over a softer, longer-lived body.
WOOD = ((1, 1, 1), (2.68, 0.31, 2.4), (4.11, 0.12, 4))
FELT = ((1, 1, 1), (2.01, 0.24, 1.8), (3.03, 0.10, 3.2))
GLASS = ((1, 1, 1), (1.004, 0.26, 1.3), (2.72, 0.22, 1.8), (4.18, 0.08, 3))
Modes = tuple[tuple[float, float, float], ...]


class Clip:
    def __init__(self, ms: float) -> None:
        self.samples = [0.0] * _frames(ms)

    def strike(
        self,
        start: int,
        length: float,
        hz: float,
        gain: float = 1.0,
        modes: Modes = FELT,
        *,
        attack: float = 4,
        bend: float = 0.018,
        decay: float = 3.2,
    ) -> None:
        """A mallet strike. Integrate the settling pitch to keep phase continuous."""
        offset = _frames(start)
        count = min(_frames(length), len(self.samples) - offset)
        rise = min(_frames(attack), count / 3)
        fall = count * 0.28
        # The pitch offset decays exponentially in the first part of the note.
        settle = min(0.040, length / 5000)
        audible_modes = [m for m in modes if hz * m[0] * (1 + abs(bend)) < RATE / 2]
        for i in range(count):
            t = i / RATE
            phase = math.tau * hz * (t + bend * settle * (1 - math.exp(-t / settle)))
            envelope = _rise(i / rise) * _rise((count - 1 - i) / fall)
            value = 0.0
            for ratio, level, damping in audible_modes:
                value += (
                    level
                    * math.sin(phase * ratio)
                    * math.exp(-decay * damping * i / count)
                )
            self.samples[offset + i] += gain * envelope * value

    def brush(
        self,
        start: int,
        length: int,
        hz: float,
        gain: float,
        *,
        seed: int,
        attack: float,
        width: float = 0.55,
    ) -> None:
        """Drag a tip over a surface. Drive a band-pass resonator with seeded noise."""
        rng = random.Random(seed)
        omega = math.tau * hz / RATE
        alpha = math.sin(omega) * width / 2
        a = 2 * math.cos(omega) / (1 + alpha)
        b = (1 - alpha) / (1 + alpha)
        # Band-pass zeros at DC and Nyquist. Scale for similar energy across widths.
        drive = math.sqrt(1.5 * alpha) / (1 + alpha)
        x1 = x2 = y1 = y2 = 0.0
        count, rise, offset = _frames(length), _frames(attack), _frames(start)
        for i in range(count):
            x = rng.uniform(-1, 1)
            y = drive * (x - x2) + a * y1 - b * y2
            x2, x1, y2, y1 = x1, x, y1, y
            env = _rise(i / rise) * _rise((count - 1 - i) / (count - rise))
            self.samples[offset + i] += gain * env * math.tanh(y)


def _page_turn(clip: Clip) -> None:
    """Lift a corner, flex the sheet over the spine, then land on the stack."""
    brush = clip.brush
    # A fingertip lifting the corner. Keep a little space before the sweep.
    brush(0, 116, 1220, 0.33, seed=1, attack=35, width=0.32)
    brush(20, 88, 2320, 0.21, seed=31, attack=32)
    brush(55, 83, 730, 0.24, seed=20, attack=23, width=0.28)

    # As the page bows, the rustle gives way to a lower flutter.
    brush(93, 169, 1120, 0.36, seed=23, attack=84, width=0.38)
    brush(115, 188, 2470, 0.23, seed=21, attack=99, width=0.40)
    brush(155, 164, 838, 0.41, seed=39, attack=57, width=0.34)
    brush(177, 130, 549, 0.44, seed=18, attack=42, width=0.30)
    clip.strike(177, 114, 437, 0.38, WOOD, attack=19, bend=0.53)

    # A soft flap and the trailing edge sliding to rest.
    brush(277, 117, 470, 0.44, seed=43, attack=26, width=0.33)
    brush(295, 90, 1040, 0.39, seed=41, attack=16, width=0.45)
    brush(301, 69, 2140, 0.21, seed=4, attack=11)
    brush(340, 70, 730, 0.20, seed=17, attack=12, width=0.33)
    clip.strike(292, 118, 365, 0.45, WOOD, attack=9, bend=0.42, decay=4)

    # Irregular little creases give the sheet texture even on a narrow line.
    creases = (
        (32, 0.17),
        (56, 0.15),
        (87, 0.21),
        (152, 0.14),
        (185, 0.19),
        (203, 0.23),
        (218, 0.22),
        (254, 0.13),
        (306, 0.24),
        (341, 0.14),
    )
    for i, (start, gain) in enumerate(creases):
        brush(start, 23, 1380, gain, seed=46 + i, attack=4)
        clip.strike(
            start, 26, 650 + 60 * (i % 3), gain * 0.8, WOOD, attack=2.5, bend=0.25
        )


def _camera_shutter(clip: Clip) -> None:
    """A reflex camera's release, moving shutter and damped mirror return."""
    hit, brush = clip.strike, clip.brush
    # Short, inharmonic resonances shared by moving parts in the same housing.
    housing: Modes = (
        (1, 1, 1),
        (1.56, 0.69, 1.3),
        (2.47, 0.65, 1.7),
        (3.86, 0.51, 2.1),
        (5.5, 0.40, 3.8),
    )

    # Latch releases, then the mirror flips up against its stop.
    brush(0, 21, 2860, 0.49, seed=12, attack=2, width=0.76)
    hit(1, 21, 1528, 0.57, housing, attack=1, bend=0.13)
    brush(5, 37, 1240, 0.58, seed=7, attack=13, width=0.70)
    brush(12, 33, 656, 0.84, seed=48, attack=10, width=0.67)
    brush(17, 21, 3650, 0.69, seed=6, attack=1.6)
    hit(17, 50, 403, 0.77, housing, attack=1.5, bend=0.21, decay=4.4)
    hit(25, 31, 1163, 0.39, housing, attack=1, bend=-0.09)

    # After the exposure, the curtain zips across with a rising spring sound.
    brush(71, 54, 2080, 0.49, seed=63, attack=27, width=0.73)
    brush(83, 50, 3160, 0.50, seed=54, attack=23, width=0.75)
    hit(79, 56, 1360, 0.69, WOOD, attack=13, bend=-0.64, decay=1.75)
    hit(87, 50, 1750, 0.52, WOOD, attack=12, bend=-0.64, decay=1.88)
    travel = ((83, 0.77), (95, 0.64), (106, 0.41), (115, 0.49), (123, 0.47))
    for i, (start, gain) in enumerate(travel):
        hit(start, 17, 1040 + 86 * i, gain, housing, attack=1, bend=0.21)

    # Heavier return and progressively smaller, closer rebounds.
    brush(112, 44, 541, 0.92, seed=50, attack=18, width=0.73)
    brush(119, 49, 1330, 0.53, seed=70, attack=15, width=0.67)
    hit(130, 66, 338, 0.91, housing, attack=1.5, bend=0.16, decay=4.2)
    brush(131, 29, 3210, 0.73, seed=19, attack=1.7)
    hit(137, 36, 867, 0.60, housing, attack=1.1, bend=0.08)
    rebounds = ((148, 0.60), (160, 0.41), (168, 0.26), (174, 0.20))
    for i, (start, gain) in enumerate(rebounds):
        hit(start, 29, 1380 - i * 195, gain, housing, attack=1, bend=0.06)
        brush(start, 17, 2390, gain * 0.72, seed=26 + i, attack=1.6)

    # Round off coincident transients before levelling the whole mechanism.
    clip.samples = [math.tanh(0.36 * x) for x in clip.samples]


def render(
    name: str, *, duration: float | None = None, frequency: float = 587.33
) -> list[float]:
    """Score in D. Articulation and rhythm carry meaning even on a narrow phone line."""
    ms, rms = SOUNDS[name]
    length = duration * 1000 if name == "bell" and duration is not None else ms
    clip = Clip(length)
    hit, brush = clip.strike, clip.brush

    if name == "page_turn":
        _page_turn(clip)
    elif name == "file_write":
        # Three uneven pencil strokes with a low wooden full stop.
        for i, (start, span) in enumerate(((0, 40), (49, 30), (87, 54))):
            brush(start, span, 1650 + 300 * i, 0.45, seed=20 + i, attack=7)
            hit(start, span, 740, 0.39, WOOD, bend=-0.16)
        hit(107, 66, 370, 0.82, WOOD)
    elif name == "seashell_click":
        hit(0, 79, 740, modes=WOOD, attack=2.8, bend=0.15, decay=3.9)
        brush(0, 24, 2350, 0.38, seed=33, attack=2.7)
        hit(0, 69, 388, 0.4, WOOD, attack=1.5, bend=0.1, decay=4)
    elif name == "camera_shutter":
        _camera_shutter(clip)
    elif name == "sawing":
        # Direct action. One springy, hollow upward scoop.
        hit(0, 114, 880, modes=WOOD, bend=-0.43, attack=9, decay=2.7)
        hit(2, 100, 440, 0.38, WOOD, attack=6, bend=-0.20)
        brush(0, 48, 960, 0.17, seed=41, attack=8)
    elif name == "drilling":
        # A miniature ratchet running up to speed.
        for start, pitch in ((0, 440), (54, 554), (96, 659)):
            hit(start, 56, pitch, modes=WOOD, attack=3)
    elif name == "dispatch":
        # Send a rising fifth out into space. Leave a real gap for phone calls.
        hit(0, 80, 587, 0.84, decay=2.2)
        hit(110, 80, 880, decay=2.1)
    elif name == "success":
        # Answer with the same fifth, now sounded together with its major third.
        hit(0, 235, 587, modes=GLASS, attack=7)
        hit(16, 200, 880, 0.64, attack=12)
        hit(32, 180, 740, 0.54, attack=14)
    elif name == "cancel":
        hit(0, 70, 988, 0.84, decay=2.6)
        hit(90, 70, 494, modes=WOOD, decay=2.6)
    elif name == "timeout":
        # A single slow exhale. Keep the low end above the telephone cutoff.
        hit(0, 200, 388, attack=21, decay=1.5, bend=0.29)
    elif name == "error":
        # Muted double knock, then a short lower echo.
        hit(0, 59, 466, modes=WOOD)
        hit(65, 53, 466, 0.88, WOOD)
        hit(132, 77, 370, 0.76, WOOD)
    elif name == "bell":
        hit(0, length, frequency, modes=GLASS, attack=6, decay=4.3)
        hit(0, length, frequency * 2, 0.23, attack=24, decay=5)
    elif name == "chime":
        hit(0, 490, 740, 0.8, GLASS, attack=12)
        hit(126, 524, 988, modes=GLASS, attack=10)
    elif name == "chime_clean_ring":  # commit
        hit(0, 289, 440, modes=GLASS)
        hit(5, 194, 880, 0.5)
    elif name == "chime_complex_ring":  # push
        for start, pitch in ((0, 494), (68, 740), (135, 988)):
            hit(start, 220, pitch, modes=GLASS, attack=6)
    elif name == "chime_improved":  # PR opened
        hit(0, 240, 1175, 0.72, GLASS)
        hit(88, 327, 880, modes=GLASS)
        hit(90, 280, 587, 0.8)

    return _level(clip.samples, rms, 0.16)


def _level(samples: list[float], rms: float, peak: float) -> list[float]:
    gain = min(
        rms / math.sqrt(sum(x * x for x in samples) / len(samples)),
        peak / max(map(abs, samples)),
    )
    return [gain * x for x in samples]


@lru_cache(maxsize=160)
def _kernel(phase: int, cutoff_hz: int) -> list[float]:
    """Hann-windowed sinc. Cache 80 phases per cutoff for 441:80 resampling."""
    weights = []
    for i in range(-64, 65):
        t = i - phase / VOICE_RATE
        x = math.tau * cutoff_hz / RATE * t
        window = 0.5 + 0.5 * math.cos(math.pi * t / 65)
        weights.append(window * math.sin(x) / x if x else 1.0)
    total = sum(weights)
    return [w / total for w in weights]


def voice_samples(samples: list[float], *, cue: str | None = None) -> list[float]:
    """Resample once, offline. Never let a narrow-band cue dominate speech."""
    # The upper paper rustle sounds raspy on calls. Keep the lower creases
    # and the page's motion, then restore a quiet but audible level.
    cutoff_hz = 1650 if cue == "read" else 3350
    padded = [0.0] * 64 + samples + [0.0] * 65
    result = []
    for i in range(round(len(samples) * VOICE_RATE / RATE)):
        start, phase = divmod(i * RATE, VOICE_RATE)
        taps = _kernel(phase, cutoff_hz)
        result.append(sum(map(float.__mul__, taps, padded[start : start + len(taps)])))
    result[0] = result[-1] = 0.0
    if cue == "read":
        return _level(result, 0.0225, 0.115)
    gain = min(1.0, 0.135 / max(map(abs, result)))
    return [gain * x for x in result]


def write_wav(path: Path, samples: list[float], rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(
            struct.pack(f"<{len(samples)}h", *(round(x * 32767) for x in samples))
        )


def generate_all_sounds(output_dir: Path, voice_dir: Path | None = None) -> None:
    for name in SOUNDS:
        samples = render(name)
        write_wav(output_dir / f"{name}.wav", samples, RATE)
        if voice_dir:
            for cue, source in VOICE.items():
                if name == source:
                    write_wav(
                        voice_dir / f"{cue}.wav",
                        voice_samples(samples, cue=cue),
                        VOICE_RATE,
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sound", choices=[*SOUNDS, "all"], default="all")
    parser.add_argument(
        "-o", "--output", type=Path, help="Directory for all, file for one sound"
    )
    parser.add_argument(
        "--voice-dir", type=Path, help="Also export gptme-voice WAVs (all only)"
    )
    parser.add_argument(
        "-p", "--play", action="store_true", help="Play a single sound after writing"
    )
    parser.add_argument("-d", "--duration", type=float, help="Bell duration in seconds")
    parser.add_argument(
        "-f", "--frequency", type=float, default=587.33, help="Bell fundamental in Hz"
    )
    parser.add_argument("-v", "--volume", type=float, help="Override bell peak (0–1)")
    args = parser.parse_args()
    if args.sound == "all":
        output_dir = args.output or MEDIA
        if args.voice_dir and args.voice_dir.resolve() == output_dir.resolve():
            parser.error("Choose different directories for desktop and voice")
        generate_all_sounds(output_dir, args.voice_dir)
        print(f"Generated {len(SOUNDS)} sounds in {output_dir}")
        return
    if args.voice_dir:
        parser.error("--voice-dir requires --sound all")
    if args.duration is not None and not 0.001 <= args.duration <= 60:
        parser.error("Bell duration must be between 0.001 and 60 seconds")
    if not 0 < args.frequency < RATE / 2 / 1.018:
        parser.error(
            "Bell frequency must be positive and below Nyquist including pitch bend"
        )
    samples = render(args.sound, duration=args.duration, frequency=args.frequency)
    if args.sound == "bell" and args.volume is not None:
        if not 0 <= args.volume <= 1:
            parser.error("Bell volume must be between 0 and 1")
        gain = args.volume / max(map(abs, samples))
        samples = [gain * x for x in samples]
    path = args.output or MEDIA / f"{args.sound}.wav"
    write_wav(path, samples, RATE)
    print(f"Generated {path}")
    if args.play:
        for player in ("afplay", "aplay", "paplay", "play", "ffplay"):
            flags = ["-nodisp", "-autoexit"] if player == "ffplay" else []
            if (
                shutil.which(player)
                and subprocess.run([player, *flags, str(path)], check=False).returncode
                == 0
            ):
                return
        parser.error("No working audio player found")


if __name__ == "__main__":
    main()
