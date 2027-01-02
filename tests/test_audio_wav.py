"""Play notification files through the real queue without an audio device."""

import queue
from pathlib import Path
from unittest.mock import Mock

import pytest

from gptme.util import sound


@pytest.mark.parametrize(
    ("command_works", "device_rate"),
    [(True, 48000), (False, 48000), (None, 48000), (None, 44100)],
)
def test_queued_wav_uses_command_then_sounddevice(
    monkeypatch: pytest.MonkeyPatch, command_works: bool | None, device_rate: int
) -> None:
    path = sound.media_path / "page_turn.wav"
    commands: list[tuple[Path, float]] = []
    # Distinct buffers expose skipped or out-of-order processing even without
    # the optional audio libraries or a physical output device.
    raw, float32, resampled = object(), object(), object()
    load = Mock(return_value=(44100, raw))
    convert = Mock(return_value=float32)
    output = Mock(return_value=(0, device_rate))
    resample = Mock(return_value=resampled)
    device = Mock()

    def command(file: Path, volume: float, stops: int) -> bool:
        commands.append((file, volume))
        return bool(command_works)

    monkeypatch.setattr(sound, "audio_queue", queue.Queue())
    monkeypatch.setattr(sound, "playback_thread", None)
    monkeypatch.setattr(sound, "current_volume", 0.4)
    monkeypatch.setattr(
        sound, "is_cmd_audio_available", lambda: command_works is not None
    )
    monkeypatch.setattr(sound, "play_with_system_command_blocking", command)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: not command_works)
    monkeypatch.setattr(sound, "load_wav_file", load)
    monkeypatch.setattr(sound, "convert_audio_to_float32", convert)
    monkeypatch.setattr(sound, "get_output_device", output)
    monkeypatch.setattr(sound, "resample_audio", resample)
    monkeypatch.setattr(sound, "play_with_sounddevice", device)

    sound.play_sound_file(path, block=True)
    worker = sound.playback_thread
    assert worker is not None
    sound.audio_queue.put(None)
    worker.join(2)
    assert not worker.is_alive()
    assert sound.audio_queue.unfinished_tasks == 0
    assert commands == ([] if command_works is None else [(path, 0.4)])
    if command_works:
        load.assert_not_called()
        output.assert_not_called()
        device.assert_not_called()
        return

    load.assert_called_once_with(path)
    convert.assert_called_once_with(raw)
    output.assert_called_once_with()
    if device_rate != 44100:
        resample.assert_called_once_with(float32, 44100, device_rate)
        device.assert_called_once_with(
            resampled, device_rate, 0.4, stops=sound.stop_count()
        )
    else:
        resample.assert_not_called()
        device.assert_called_once_with(float32, 44100, 0.4, stops=sound.stop_count())
