"""Stopping audio ends it: no other player starts, and nothing queued follows."""

import queue
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gptme.util import _sound_cmd, _sound_sounddevice, sound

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


@pytest.mark.parametrize("speech", [False, True])
@pytest.mark.parametrize("command_player", [False, True])
def test_stop_between_dequeue_and_preparation(
    players: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    speech: bool,
    command_player: bool,
) -> None:
    """Stop racing with get() must cancel both a WAV cue and a speech buffer."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    dequeued = threading.Event()
    resume = threading.Event()
    stopping = threading.Event()
    stopped = threading.Event()
    played: list[str] = []

    class PausingQueue(queue.Queue[Any]):
        def get(self, block: bool = True, timeout: float | None = None) -> Any:
            item = super().get(block, timeout)
            if item is not None:
                dequeued.set()
                assert resume.wait(20)
            return item

    tasks = PausingQueue()
    monkeypatch.setattr(sound, "audio_queue", tasks)
    monkeypatch.setattr(
        sound, "is_cmd_audio_available", lambda: stopped.wait(20) and command_player
    )
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: True)
    monkeypatch.setattr(sound, "load_wav_file", lambda _: (8000, np.zeros(8)))
    monkeypatch.setattr(sound, "_prepare_audio_for_output", lambda data, sr: (data, sr))
    monkeypatch.setattr(sound, "stop_sounddevice_audio", lambda: None)
    monkeypatch.setattr(
        sound, "play_with_sounddevice", lambda *_, **__: played.append("device")
    )
    # Keep sounddevice's lazy PortAudio lookup on the real subprocess module.
    monkeypatch.setattr(
        _sound_cmd,
        "subprocess",
        SimpleNamespace(
            **(
                vars(_sound_cmd.subprocess)
                | {"Popen": lambda *_, **__: played.append("command")}
            )
        ),
    )
    tasks.put((np.zeros(8, dtype="float32"), 8000) if speech else tmp_path / "cue.wav")
    worker = threading.Thread(target=sound._audio_player_thread_fn, daemon=True)

    def stop() -> None:
        stopping.set()
        sound.stop_audio()
        stopped.set()

    stopper = threading.Thread(target=stop, daemon=True)
    worker.start()
    try:
        assert dequeued.wait(20)
        stopper.start()
        assert stopping.wait(20)
        # On the broken path, stop completes before get() returns. With atomic
        # dequeue/capture it waits until the worker has captured the old count.
        stopped.wait(0.2)
        resume.set()
        assert stopped.wait(20)
        tasks.put(None)
        worker.join(timeout=20)
        assert not worker.is_alive()
        assert played == []
        assert tasks.unfinished_tasks == 0
    finally:
        resume.set()
        _sound_cmd.stop_system_audio()
        if worker.is_alive():
            tasks.put(None)
        worker.join(timeout=20)
        if stopper.ident is not None:
            stopper.join(timeout=20)


def test_stop_an_idle_worker_allows_later_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tasks: queue.Queue[Any] = queue.Queue()
    idle = threading.Event()
    played: list[Path] = []
    wait_for = tasks.not_empty.wait_for

    def wait(predicate: Callable[[], bool], timeout: float | None = None) -> bool:
        idle.set()
        return wait_for(predicate, timeout)

    def play(path: Path, *args: Any, **kwargs: Any) -> bool:
        played.append(path)
        return True

    monkeypatch.setattr(tasks.not_empty, "wait_for", wait)
    monkeypatch.setattr(sound, "audio_queue", tasks)
    monkeypatch.setattr(sound, "is_cmd_audio_available", lambda: True)
    monkeypatch.setattr(sound, "stop_sounddevice_audio", lambda: None)
    monkeypatch.setattr(sound, "play_with_system_command_blocking", play)
    worker = threading.Thread(target=sound._audio_player_thread_fn, daemon=True)
    stopper = threading.Thread(target=sound.stop_audio, daemon=True)
    worker.start()
    try:
        assert idle.wait(20)
        stopper.start()
        stopper.join(timeout=2)
        assert not stopper.is_alive(), "an idle worker blocked stop_audio"
        cue = tmp_path / "cue.wav"
        tasks.put(cue)
        tasks.put(None)
        worker.join(timeout=20)
        assert not worker.is_alive()
        assert played == [cue]
        assert tasks.unfinished_tasks == 0
    finally:
        if worker.is_alive():
            tasks.put(None)
        worker.join(timeout=20)


@pytest.mark.parametrize("speech", [False, True])
@pytest.mark.parametrize("stage", ["prepare", "start"])
def test_stop_at_sounddevice_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, speech: bool, stage: str
) -> None:
    """The real worker must coordinate stop with the backend, not just its call."""
    np = pytest.importorskip("numpy")
    tasks: queue.Queue[Any] = queue.Queue()
    samples = np.zeros(8, dtype="float32")
    tasks.put((samples, 8000) if speech else tmp_path / "cue.wav")
    stopped = threading.Event()
    playing = False
    starts: list[bool] = []

    def stop_device() -> None:
        nonlocal playing
        playing = False

    def stop() -> None:
        sound.stop_audio()
        stopped.set()
        tasks.put(None)

    stopper = threading.Thread(target=stop, daemon=True)

    def output_device() -> tuple[int, int]:
        if stage == "prepare":
            stop()
        return 0, 8000

    def play(*args: Any, **kwargs: Any) -> None:
        nonlocal playing
        if stage == "start":
            stopper.start()
            stopped.wait(0.2)
        starts.append(True)
        playing = True

    def stream() -> SimpleNamespace:
        assert stopped.wait(20)
        # Do not let a broken stop hang the test until the playback timeout.
        return SimpleNamespace(active=False)

    sd = SimpleNamespace(play=play, stop=stop_device, get_stream=stream)
    monkeypatch.setattr(sound, "audio_queue", tasks)
    monkeypatch.setattr(sound, "is_cmd_audio_available", lambda: False)
    monkeypatch.setattr(sound, "is_sounddevice_available", lambda: True)
    monkeypatch.setattr(sound, "load_wav_file", lambda _: (8000, samples))
    monkeypatch.setattr(sound, "_prepare_audio_for_output", lambda data, sr: (data, sr))
    monkeypatch.setattr(
        _sound_sounddevice, "_load_audio_libs", lambda: {"np": np, "sd": sd}
    )
    monkeypatch.setattr(_sound_sounddevice, "get_output_device", output_device)
    worker = threading.Thread(target=sound._audio_player_thread_fn, daemon=True)
    worker.start()
    worker.join(timeout=20)
    if stopper.ident is not None:
        stopper.join(timeout=20)
    assert not worker.is_alive()
    assert stopped.is_set()
    assert starts == ([] if stage == "prepare" else [True])
    assert not playing, "sounddevice started after stop had returned"
    assert tasks.unfinished_tasks == 0


@pytest.mark.slow
def test_stop_tracks_concurrent_command_players(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = (
        "import pathlib, sys, time; p = pathlib.Path(sys.argv[-1]); "
        "p.write_text('started\\n'); "
        "exec('while not p.with_suffix(\".done\").exists(): time.sleep(0.01)')"
    )
    player: _sound_cmd.AudioPlayer = {"cmd": sys.executable, "args": ["-c", script]}
    monkeypatch.setattr(_sound_cmd, "AUDIO_PLAYERS", [player])
    first, second = tmp_path / "first.wav", tmp_path / "second.wav"
    threads = [
        threading.Thread(
            target=_sound_cmd.play_with_system_command_blocking,
            args=(path,),
            daemon=True,
        )
        for path in (first, second)
    ]
    try:
        threads[0].start()
        _wait_for_start(first)
        threads[1].start()
        _wait_for_start(second)
        first.with_suffix(".done").touch()
        threads[0].join(timeout=20)
        assert not threads[0].is_alive()
        _sound_cmd.stop_system_audio()
        threads[1].join(timeout=2)
        assert not threads[1].is_alive(), "the remaining player was no longer tracked"
    finally:
        for path in (first, second):
            path.with_suffix(".done").touch()
        _sound_cmd.stop_system_audio()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=20)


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
        sound, "play_with_sounddevice", lambda *_, **__: played.append("sounddevice")
    )
    # Keep sounddevice's lazy PortAudio lookup on the real subprocess module.
    monkeypatch.setattr(
        _sound_cmd,
        "subprocess",
        SimpleNamespace(
            **(
                vars(_sound_cmd.subprocess)
                | {"Popen": lambda *_, **__: played.append("command")}
            )
        ),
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
