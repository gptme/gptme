#!/usr/bin/env python3
"""Render Felt, gptme's tool and call sounds, using only the standard library.

Times in the score are milliseconds, pitches are Hz. Three gestures use
CC0 recordings from sound_sources. The other cues are synthesized.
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
    "page_turn": (440, 0.0235),
    "file_write": (388, 0.0216),
    "seashell_click": (79, 0.027),
    "camera_shutter": (248, 0.0248),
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


def _source(name: str) -> list[float]:
    """Read a dry mono excerpt. See sound_sources/README.md for the cuts."""
    path = Path(__file__).with_name("sound_sources") / f"{name}.wav"
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path} must be 44.1 kHz mono PCM16")
        count = wav.getnframes()
        data = wav.readframes(count)
    return [s / 32768 for s in struct.unpack(f"<{count}h", data)]


def _filter(samples: list[float], hz: int, *, highpass: bool = False) -> list[float]:
    """Two-pole Butterworth high-pass (rumble) or low-pass (edge)."""
    k = math.tan(math.pi * hz / RATE)
    damping = math.sqrt(2) * k
    norm = 1 / (1 + damping + k * k)
    gain = (1 if highpass else k * k) * norm
    middle = -2 if highpass else 2
    a1, a2 = 2 * (k * k - 1) * norm, (1 - damping + k * k) * norm
    x1 = x2 = y1 = y2 = 0.0
    result = []
    for x in samples:
        y = gain * (x + middle * x1 + x2) - a1 * y1 - a2 * y2
        result.append(y)
        x2, x1, y2, y1 = x1, x, y1, y
    return result


def _fade(samples: list[float], attack: int, release: int) -> None:
    start, end = _frames(attack), _frames(release)
    for i in range(start):
        samples[i] *= _rise(i / (start - 1))
    for i in range(end):
        samples[-1 - i] *= _rise(i / (end - 1))


def _soften(samples: list[float], knee: float = 4) -> list[float]:
    """Round sharp transients before levelling. Knee is in multiples of RMS."""
    scale = knee * math.sqrt(sum(x * x for x in samples) / len(samples))
    return [math.tanh(x / scale) for x in samples]


def _recorded(name: str) -> list[float]:
    ms, rms = SOUNDS[name]
    if name == "page_turn":
        samples = _source("book")
        # Bring the lifted edge forward, duck the scrape, then let the sheet
        # flex and land at its original speed.
        for i, sample in enumerate(samples):
            t = i * 1000 / RATE
            lift = min(1.0, max(0.0, (113 - t) / 33))
            sweep = min(1.0, max(0.0, (t - 134) / 23))
            samples[i] = sample * (0.56 + 1.24 * lift + 0.44 * sweep)
        low, high, warmth = 82, 4150, 0.35
        attack, release = 16, 22
    elif name == "camera_shutter":
        # Open up a short exposure between the release and the return.
        shutter = _source("shutter")
        latch, mirror = shutter[: _frames(46)], shutter[_frames(46) :]
        _fade(latch, 4, 8)
        _fade(mirror, 5, 14)
        samples = latch + [0.0] * (_frames(ms) - len(shutter)) + mirror
        low, high, warmth = 175, 4070, 1.14
        attack, release = 2, 8
    else:
        # One unbroken gesture keeps the changes in pencil pressure audible.
        samples = _source("pencil")
        low, high, warmth = 165, 3550, 0.0
        attack, release = 15, 23

    if len(samples) != _frames(ms):
        raise ValueError(f"Expected {ms} ms for {name}")
    samples = _filter(_filter(samples, low, highpass=True), high)
    if warmth:
        body = _filter(samples, 1210)
        samples = [x + warmth * y for x, y in zip(samples, body)]
    _fade(samples, attack, release)
    return _level(_soften(samples, 4.5 if name == "file_write" else 4), rms, 0.129)


def render(
    name: str, *, duration: float | None = None, frequency: float = 587.33
) -> list[float]:
    """Score in D. Articulation and rhythm carry meaning even on a narrow phone line."""
    if name in ("page_turn", "file_write", "camera_shutter"):
        return _recorded(name)

    ms, rms = SOUNDS[name]
    length = duration * 1000 if name == "bell" and duration is not None else ms
    clip = Clip(length)
    hit, brush = clip.strike, clip.brush

    if name == "seashell_click":
        hit(0, 79, 740, modes=WOOD, attack=2.8, bend=0.15, decay=3.9)
        brush(0, 24, 2350, 0.38, seed=33, attack=2.7)
        hit(0, 69, 388, 0.4, WOOD, attack=1.5, bend=0.1, decay=4)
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


def _resample(samples: list[float], cutoff_hz: int) -> list[float]:
    padded = [0.0] * 64 + samples + [0.0] * 65
    result = []
    for i in range(round(len(samples) * VOICE_RATE / RATE)):
        start, phase = divmod(i * RATE, VOICE_RATE)
        taps = _kernel(phase, cutoff_hz)
        result.append(sum(map(float.__mul__, taps, padded[start : start + len(taps)])))
    result[0] = result[-1] = 0.0
    return result


def voice_samples(samples: list[float], *, cue: str | None = None) -> list[float]:
    """Give recorded sounds a phone mix before converting to PCM16."""
    if cue == "read":
        # Two high-pass stages tame the book's low thump (−6 dB at 350 Hz).
        for _ in range(2):
            samples = _filter(samples, 350, highpass=True)
        # Keep a trace of the upper rustle so it sounds like paper through μ-law.
        body = _resample(samples, 1200)
        edge = _resample(samples, 3250)
        result = [x + 0.09 * y for x, y in zip(body, edge)]
        return _level(_soften(result), 0.0224, 0.126)
    if cue == "camera":
        samples = _filter(samples, 350, highpass=True)
        return _level(_soften(_resample(samples, 3250)), 0.0235, 0.126)

    result = _resample(samples, 3350)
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
