"""Play notification files through the real queue without an audio device."""

import queue
from pathlib import Path

import pytest

from gptme.util import sound


@pytest.mark.parametrize("command_works", [True, False, None])
def test_queued_wav_uses_command_then_sounddevice(
    monkeypatch: pytest.MonkeyPatch, command_works: bool | None
) -> None:
    path = sound.media_path / "page_turn.wav"
    commands: list[tuple[Path, float]] = []
    fallback: list[tuple[object, int, float]] = []

    def command(file: Path, volume: float) -> bool:
        commands.append((file, volume))
        return bool(command_works)

    def device(data: object, rate: int, volume: float) -> None:
        fallback.append((data, rate, volume))

    monkeypatch.setattr(sound, "audio_queue", queue.Queue())
    monkeypatch.setattr(sound, "playback_thread", None)
    monkeypatch.setattr(sound, "current_volume", 0.4)
    monkeypatch.setattr(
        sound, "is_cmd_audio_available", lambda: command_works is not None
    )
    monkeypatch.setattr(sound, "play_with_system_command_blocking", command)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: not command_works)
    monkeypatch.setattr(sound, "load_wav_file", lambda file: (44100, file.read_bytes()))
    monkeypatch.setattr(sound, "play_with_sounddevice", device)

    sound.play_sound_file(path, block=True)
    worker = sound.playback_thread
    assert worker is not None
    sound.audio_queue.put(None)
    worker.join(2)
    assert not worker.is_alive()
    assert sound.audio_queue.unfinished_tasks == 0
    assert commands == ([] if command_works is None else [(path, 0.4)])
    assert fallback == ([] if command_works else [(path.read_bytes(), 44100, 0.4)])
