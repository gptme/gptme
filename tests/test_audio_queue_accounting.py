"""Audio worker queue accounting without accessing an audio device."""

import queue
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from gptme.util import sound


class ObservedQueue(queue.Queue[Any]):
    def __init__(self) -> None:
        super().__init__()
        self.waiting = threading.Event()

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        if self.empty():
            self.waiting.set()
        return super().get(block, timeout)


class Samples:
    shape = (1,)

    def __mul__(self, volume: float) -> "Samples":
        return self


@pytest.mark.parametrize("fail", [False, True])
def test_worker_completes_dequeued_items(
    monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    tasks = ObservedQueue()
    tasks.put((Samples(), 44100))
    monkeypatch.setattr(sound, "audio_queue", tasks)

    def available() -> bool:
        if fail:
            raise RuntimeError("audio backend unavailable")
        return False

    monkeypatch.setattr(sound, "is_cmd_audio_available", available)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: False)
    worker = threading.Thread(target=sound._audio_player_thread_fn, daemon=True)
    worker.start()
    try:
        assert tasks.waiting.wait(2), "worker did not finish processing"
        assert tasks.unfinished_tasks == 0
    finally:
        tasks.put(None)
        worker.join(2)
    assert not worker.is_alive()
    assert tasks.unfinished_tasks == 0, "shutdown sentinel must also be completed"


@pytest.mark.parametrize("speech_first", [False, True])
def test_wait_for_audio_does_not_drain_stalled_cues(
    monkeypatch: pytest.MonkeyPatch, speech_first: bool
) -> None:
    speech_started = threading.Event()
    finish_speech = threading.Event()
    cue_started = threading.Event()
    finish_cue = threading.Event()

    def play(item: Path | Samples, *args: object, **kwargs: object) -> bool:
        if isinstance(item, Samples):
            speech_started.set()
            return finish_speech.wait(5)
        cue_started.set()
        return finish_cue.wait(5)

    monkeypatch.setattr(sound, "audio_queue", queue.Queue())
    monkeypatch.setattr(sound, "playback_thread", None)
    monkeypatch.setattr(sound, "_pending_data", {})
    monkeypatch.setattr(sound, "_data_progress", 0)
    monkeypatch.setattr(sound, "_AUDIO_WAIT_TIMEOUT", 3.0)
    monkeypatch.setattr(sound, "is_cmd_audio_available", lambda: not speech_first)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: speech_first)
    monkeypatch.setattr(sound, "play_with_system_command_blocking", play)
    monkeypatch.setattr(sound, "play_with_sounddevice", play)
    monkeypatch.setattr(sound, "load_wav_file", lambda path: (44100, path))
    monkeypatch.setattr(sound, "_prepare_audio_for_output", lambda data, sr: (data, sr))
    if speech_first:
        sound.play_audio_data(Samples(), 44100)
    sound.play_sound_file(sound.media_path / "page_turn.wav")
    sound.play_sound_file(sound.media_path / "dispatch.wav")
    worker = sound.playback_thread
    assert worker is not None
    waiter = threading.Thread(target=sound.wait_for_audio, daemon=True)
    try:
        assert (speech_started if speech_first else cue_started).wait(2)
        waiter.start()
        if speech_first:
            waiter.join(timeout=0.25)
            assert waiter.is_alive(), "returned while speech was still playing"
            finish_speech.set()
            assert cue_started.wait(2)
        waiter.join(timeout=1)
        assert not waiter.is_alive(), "shutdown waited for a stalled cue"
        assert sound.audio_queue.unfinished_tasks == 2
    finally:
        finish_speech.set()
        finish_cue.set()
        sound.audio_queue.put(None)
        worker.join(timeout=2)
        if waiter.is_alive():
            waiter.join(timeout=2)
    assert not worker.is_alive()
    assert sound.audio_queue.unfinished_tasks == 0


def test_wait_for_audio_is_best_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = Mock()
    worker.is_alive.side_effect = RuntimeError("shutting down")
    monkeypatch.setattr(sound, "playback_thread", worker)
    sound.wait_for_audio()


@pytest.mark.parametrize("stop", [False, True])
def test_audio_wait_tracks_the_last_speech_buffer(
    monkeypatch: pytest.MonkeyPatch, stop: bool
) -> None:
    # Hold the worker so we can exercise the deadline and drain in stages.
    tasks: queue.Queue[Any] = queue.Queue()
    monkeypatch.setattr(sound, "audio_queue", tasks)
    monkeypatch.setattr(sound, "playback_thread", threading.current_thread())
    monkeypatch.setattr(sound, "_pending_data", {})
    monkeypatch.setattr(sound, "_data_progress", 0)
    monkeypatch.setattr(sound, "_AUDIO_WAIT_TIMEOUT", 0.01)
    monkeypatch.setattr(sound, "is_cmd_audio_available", lambda: False)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: True)
    monkeypatch.setattr(sound, "_prepare_audio_for_output", lambda data, sr: (data, sr))
    monkeypatch.setattr(sound, "stop_system_audio", lambda: None)
    monkeypatch.setattr(sound, "stop_sounddevice_audio", lambda: None)
    wait = Mock(wraps=sound._data_done.wait_for)
    monkeypatch.setattr(sound._data_done, "wait_for", wait)

    sound.play_audio_data(Samples(), 44100)
    sound.play_audio_data(Samples(), 44100)
    first = tasks.get_nowait()
    sound._audio_task_done(first)
    sound.wait_for_audio()
    wait.assert_called_once()
    assert wait.call_args.kwargs["timeout"] == 0.01

    if stop:
        sound.stop_audio()
    else:
        monkeypatch.setattr(sound, "play_with_sounddevice", Mock(side_effect=OSError))
        tasks.put(None)
        sound._audio_player_thread_fn()
    assert tasks.unfinished_tasks == 0
    sound.wait_for_audio()
    wait.assert_called_once()


def _speech_only_backend(monkeypatch: pytest.MonkeyPatch, timeout: float) -> None:
    monkeypatch.setattr(sound, "audio_queue", queue.Queue())
    monkeypatch.setattr(sound, "playback_thread", threading.current_thread())
    monkeypatch.setattr(sound, "_pending_data", {})
    monkeypatch.setattr(sound, "_data_progress", 0)
    monkeypatch.setattr(sound, "_AUDIO_WAIT_TIMEOUT", timeout)
    monkeypatch.setattr(sound, "is_cmd_audio_available", lambda: False)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: True)
    monkeypatch.setattr(sound, "_prepare_audio_for_output", lambda data, sr: (data, sr))


def test_shutdown_wait_is_per_buffer_not_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Three buffers that each finish within the timeout, but together exceed it:
    # a long readout must play out instead of being cut at the total deadline.
    _speech_only_backend(monkeypatch, timeout=1.0)
    for _ in range(3):
        sound.play_audio_data(Samples(), 44100)
    items = [sound.audio_queue.get_nowait() for _ in range(3)]
    finished: list[bool] = []

    def drain() -> None:
        for item in items:
            time.sleep(0.6)
            sound._audio_task_done(item)
        finished.append(True)

    player = threading.Thread(target=drain, daemon=True)
    player.start()
    sound.wait_for_audio()
    assert finished, "shutdown gave up while speech was still progressing"
    assert not sound._pending_data
    player.join(1)


def test_blocking_speech_does_not_wait_for_later_cues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speech_started = threading.Event()
    finish_speech = threading.Event()
    cue_started = threading.Event()
    finish_cue = threading.Event()

    def play(item: Path | Samples, *args: object, **kwargs: object) -> bool:
        if isinstance(item, Samples):
            speech_started.set()
            return finish_speech.wait(5)
        cue_started.set()
        return finish_cue.wait(5)

    monkeypatch.setattr(sound, "audio_queue", queue.Queue())
    monkeypatch.setattr(sound, "playback_thread", None)
    monkeypatch.setattr(sound, "_pending_data", {})
    monkeypatch.setattr(sound, "_data_progress", 0)
    monkeypatch.setattr(sound, "_AUDIO_WAIT_TIMEOUT", 3.0)
    monkeypatch.setattr(sound, "is_cmd_audio_available", lambda: False)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: True)
    monkeypatch.setattr(sound, "play_with_sounddevice", play)
    monkeypatch.setattr(sound, "load_wav_file", lambda path: (44100, path))
    monkeypatch.setattr(sound, "_prepare_audio_for_output", lambda data, sr: (data, sr))

    caller = threading.Thread(
        target=sound.play_audio_data, args=(Samples(), 44100, True), daemon=True
    )
    caller.start()
    worker = None
    try:
        assert speech_started.wait(2)
        worker = sound.playback_thread
        assert worker is not None
        sound.play_sound_file(sound.media_path / "page_turn.wav")
        finish_speech.set()
        assert cue_started.wait(2)
        caller.join(1)
        assert not caller.is_alive(), "blocking speech waited for a stalled cue"
    finally:
        finish_speech.set()
        finish_cue.set()
        sound.audio_queue.put(None)
        if worker is not None:
            worker.join(2)
        caller.join(2)


def test_blocking_speech_deadline_resets_while_earlier_speech_plays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Earlier non-blocking chunks outlast the timeout in total; the blocking
    # caller must still wait for its own chunk.
    _speech_only_backend(monkeypatch, timeout=1.0)
    for _ in range(2):
        sound.play_audio_data(Samples(), 44100)
    returned = threading.Event()

    def speak() -> None:
        sound.play_audio_data(Samples(), 44100, True)
        returned.set()

    caller = threading.Thread(target=speak, daemon=True)
    caller.start()
    deadline = time.monotonic() + 2
    while sound.audio_queue.qsize() < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    items = [sound.audio_queue.get_nowait() for _ in range(3)]
    for item in items[:2]:
        time.sleep(0.6)
        sound._audio_task_done(item)
        assert not returned.is_set(), "returned before its own buffer played"
    time.sleep(0.6)
    assert not returned.is_set(), "returned before its own buffer played"
    sound._audio_task_done(items[2])
    assert returned.wait(1)
    caller.join(1)
