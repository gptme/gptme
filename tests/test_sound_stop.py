"""Stopping audio ends it: no other player starts, and nothing queued follows."""

import queue
import sys
import threading
import time
from pathlib import Path

import pytest

from gptme.util import _sound_cmd, sound

# A player that notes its start in the file it is given, then plays for a while.
_PLAYER = (
    "import sys, time; f = open(sys.argv[-1], 'a'); f.write('started\\n'); "
    "f.close(); time.sleep(10)"
)


@pytest.fixture
def players(monkeypatch: pytest.MonkeyPatch) -> None:
    player: _sound_cmd.AudioPlayer = {"cmd": sys.executable, "args": ["-c", _PLAYER]}
    monkeypatch.setattr(_sound_cmd, "AUDIO_PLAYERS", [player, player])


def _wait_for_start(path: Path) -> None:
    deadline = time.monotonic() + 20
    while not (path.exists() and path.read_text(encoding="utf-8")):
        assert time.monotonic() < deadline, "the player did not start"
        time.sleep(0.02)


def test_stop_does_not_start_the_next_player(players: None, tmp_path: Path) -> None:
    log = tmp_path / "x.wav"
    results: list[bool] = []
    thread = threading.Thread(
        target=lambda: results.append(
            _sound_cmd.play_with_system_command_blocking(log, 1.0)
        )
    )
    thread.start()
    _wait_for_start(log)
    _sound_cmd.stop_system_audio()
    thread.join(timeout=20)

    # True: a caller that gets False plays the same sound through sounddevice.
    assert results == [True]
    assert log.read_text(encoding="utf-8") == "started\n"


def test_a_stop_does_not_hold_for_the_next_sound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    quick: _sound_cmd.AudioPlayer = {"cmd": sys.executable, "args": ["-c", "exit(0)"]}
    monkeypatch.setattr(_sound_cmd, "AUDIO_PLAYERS", [quick])
    _sound_cmd.stop_system_audio()
    stops = _sound_cmd._stops
    assert _sound_cmd._run_player([sys.executable, "-c", "exit(3)"], stops) == (3, b"")
    assert _sound_cmd.play_with_system_command_blocking(tmp_path / "x.wav", 1.0)


def test_stop_audio_drops_what_is_queued(
    players: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first, second = tmp_path / "1.wav", tmp_path / "2.wav"
    tasks: queue.Queue = queue.Queue()
    monkeypatch.setattr(sound, "audio_queue", tasks)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: False)
    monkeypatch.setattr(sound, "stop_sounddevice_audio", lambda: None)
    real_stop = sound.stop_system_audio

    def stop_and_let_the_worker_go_on() -> None:
        real_stop()
        time.sleep(0.5)

    monkeypatch.setattr(sound, "stop_system_audio", stop_and_let_the_worker_go_on)
    tasks.put(first)
    tasks.put(second)
    worker = threading.Thread(target=sound._audio_player_thread_fn, daemon=True)
    worker.start()
    _wait_for_start(first)
    try:
        sound.stop_audio()
        assert tasks.empty()
        assert not second.exists()
    finally:
        _sound_cmd.stop_system_audio()
        tasks.put(None)
        worker.join(timeout=20)
    assert not second.exists()


@pytest.mark.parametrize("command_player", [False, True])
def test_stop_while_speech_is_prepared(
    players: None, monkeypatch: pytest.MonkeyPatch, command_player: bool
) -> None:
    """A stop before the player runs holds for the speech that was being prepared."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    tasks: queue.Queue = queue.Queue()
    played: list[str] = []
    monkeypatch.setattr(sound, "audio_queue", tasks)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: True)
    monkeypatch.setattr(sound, "stop_sounddevice_audio", lambda: None)
    monkeypatch.setattr(
        sound, "play_with_sounddevice", lambda *_: played.append("sounddevice")
    )
    monkeypatch.setattr(
        _sound_cmd.subprocess, "Popen", lambda *_, **__: played.append("command")
    )

    def stop_first() -> bool:
        sound.stop_audio()
        return command_player

    monkeypatch.setattr(sound, "is_cmd_audio_available", stop_first)
    tasks.put((np.zeros(8, dtype="float32"), 8000))
    worker = threading.Thread(target=sound._audio_player_thread_fn, daemon=True)
    worker.start()
    tasks.join()
    tasks.put(None)
    worker.join(timeout=20)
    assert played == []
