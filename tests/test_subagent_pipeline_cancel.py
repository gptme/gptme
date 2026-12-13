"""Model-free regressions for exact-attempt cancellation and deadline cleanup."""

import subprocess
import threading
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, call

import pytest

from gptme.tools.subagent import api, batch, execution, persistence, types
from gptme.tools.subagent.types import ReturnType, Subagent


def _subprocess_attempt(tmp_path: Path, run: str, started_at: float) -> Subagent:
    logdir = tmp_path / run
    logdir.mkdir(exist_ok=True)
    process = MagicMock(spec=subprocess.Popen, pid=0)
    process.poll.return_value = None
    return Subagent(
        "item-s0",
        run,
        None,
        logdir,
        None,
        process=process,
        execution_mode="subprocess",
        parent_logdir=tmp_path / "parent",
        started_at=started_at,
    )


@pytest.mark.parametrize("reuse_logdir", [False, True])
def test_exact_pipeline_cancel_stops_only_original_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reuse_logdir: bool
) -> None:
    original = _subprocess_attempt(tmp_path, "original", 1)
    replacement = _subprocess_attempt(
        tmp_path, "original" if reuse_logdir else "replacement", 2
    )
    persistence.persist_subagent_meta(original)
    persistence.persist_subagent_meta(replacement)
    registry = [original, replacement]
    monkeypatch.setattr(api, "_subagents", registry)
    monkeypatch.setattr(types, "_subagents", registry)
    replacement_result = ReturnType("success", "replacement result")
    monkeypatch.setitem(types._subagent_results, original.agent_id, replacement_result)
    terminate = MagicMock()
    sweep = MagicMock()
    monkeypatch.setattr(execution, "_terminate_subprocess", terminate)
    monkeypatch.setattr(execution, "_kill_recorded_shell_groups", sweep)

    api._cancel_subagent(original.agent_id, _attempt=original)
    api._cancel_subagent(original.agent_id, _attempt=original)

    terminate.assert_called_once_with(original.process, final_wait_timeout=1)
    assert original.cancel_event.is_set()
    assert not replacement.cancel_event.is_set()
    assert not (replacement.logdir / "control.jsonl").exists()
    assert types._subagent_results[original.agent_id] is replacement_result
    if reuse_logdir:
        sweep.assert_not_called()
    else:
        assert (original.logdir / "control.jsonl").exists()
        if execution._import_fcntl() is not None:
            sweep.assert_called_once()


@pytest.mark.skipif(execution._import_fcntl() is None, reason="needs writer lease")
def test_pipeline_cleanup_does_not_sweep_continuation_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _subprocess_attempt(tmp_path, "original", 1)
    continuation = _subprocess_attempt(tmp_path, "original", 2)
    persistence.persist_subagent_meta(original)
    registry = [original]
    monkeypatch.setattr(api, "_subagents", registry)
    monkeypatch.setattr(types, "_subagents", registry)
    monkeypatch.setattr(types, "_subagent_results", {})
    sweep = MagicMock()
    monkeypatch.setattr(execution, "_kill_recorded_shell_groups", sweep)

    def finish_wait(timeout: float | None = None) -> None:
        assert timeout == 5
        # Simulate a continuation publishing after the CLI has exited.
        persistence.persist_subagent_meta(continuation)
        (original.logdir / "control.jsonl").unlink()
        (original.logdir / execution._SHELL_PGIDS_FILENAME).write_text(
            "continuation owns this"
        )

    cast(MagicMock, original.process).wait.side_effect = finish_wait
    api._cancel_subagent(original.agent_id, _attempt=original)

    sweep.assert_not_called()
    assert not (original.logdir / "control.jsonl").exists()
    assert (original.logdir / execution._SHELL_PGIDS_FILENAME).read_text() == (
        "continuation owns this"
    )


def test_pipeline_cancel_still_reaps_when_result_persistence_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt = _subprocess_attempt(tmp_path, "original", 1)
    persistence.persist_subagent_meta(attempt)
    monkeypatch.setattr(
        api,
        "set_subagent_result_if_absent",
        MagicMock(side_effect=OSError("disk error")),
    )
    terminate = MagicMock()
    monkeypatch.setattr(execution, "_terminate_subprocess", terminate)
    monkeypatch.setattr(execution, "_kill_recorded_shell_groups", MagicMock())

    with pytest.raises(OSError, match="disk error"):
        api._cancel_subagent(attempt.agent_id, _attempt=attempt)

    terminate.assert_called_once_with(attempt.process, final_wait_timeout=1)


def test_pipeline_cancel_bounds_wait_after_force_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt = _subprocess_attempt(tmp_path, "original", 1)
    persistence.persist_subagent_meta(attempt)
    process = cast(MagicMock, attempt.process)
    process.wait.side_effect = [
        subprocess.TimeoutExpired("synthetic process", 5),
        subprocess.TimeoutExpired("synthetic process", 1),
    ]
    monkeypatch.setattr(execution, "_kill_recorded_shell_groups", MagicMock())
    monkeypatch.setattr(types, "_subagents", [attempt])
    monkeypatch.setattr(types, "_subagent_results", {})

    api._cancel_subagent(attempt.agent_id, _attempt=attempt)

    process.terminate.assert_called_once_with()
    process.kill.assert_called_once_with()
    assert process.wait.call_args_list == [call(timeout=5), call(timeout=1)]


def test_pipeline_cancel_racing_subprocess_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launching = threading.Event()
    release_launch = threading.Event()
    process = MagicMock(spec=subprocess.Popen, pid=0)
    process.poll.return_value = None
    termination = MagicMock()
    monkeypatch.setattr(execution, "_terminate_subprocess", termination)
    monkeypatch.setattr(execution, "_monitor_subprocess", MagicMock())

    def launch(**kwargs: object) -> subprocess.Popen:
        launching.set()
        assert release_launch.wait(5)
        return process

    logdir = tmp_path / "log"
    logdir.mkdir()
    monkeypatch.setattr(import_module("gptme.cli.main"), "get_logdir", lambda _: logdir)
    monkeypatch.setattr(execution, "_run_subagent_subprocess", launch)
    monkeypatch.setattr(execution, "_kill_recorded_shell_groups", MagicMock())
    attempt = api._spawn_subagent(
        "pipeline-pending", "synthetic stage", use_subprocess=True, model="test/test"
    )
    assert attempt is not None and attempt.thread is not None
    try:
        assert launching.wait(5)
        assert attempt.process is None
        api._cancel_subagent(attempt.agent_id, _attempt=attempt)
        assert attempt.cancel_event.is_set()
        termination.assert_not_called()
    finally:
        release_launch.set()
        attempt.thread.join(5)
    assert not attempt.thread.is_alive()
    termination.assert_called_once_with(process, final_wait_timeout=1)


def test_pipeline_returns_while_all_subprocess_cleanups_are_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = {
        agent_id: _subprocess_attempt(tmp_path, agent_id, i + 1)
        for i, agent_id in enumerate(("a-s0", "b-s0", "c-s0"))
    }
    waiting = {agent_id: threading.Event() for agent_id in attempts}
    cancelling = {agent_id: threading.Event() for agent_id in attempts}
    release_wait = threading.Event()
    release_cancel = threading.Event()
    done = threading.Event()
    stage_threads: list[threading.Thread] = []
    cleanup_threads: list[threading.Thread] = []
    rows: list[list[dict]] = []
    now = 0.0

    class DeadlineThread(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            # Simulate expiration only after all first stages are registered.
            nonlocal now
            assert all(ready.wait(5) for ready in waiting.values())
            now = 10.0

    def spawn(*, agent_id: str, **kwargs: object) -> Subagent:
        return attempts[agent_id]

    def wait(agent_id: str, **kwargs: object) -> dict:
        stage_threads.append(threading.current_thread())
        waiting[agent_id].set()
        assert release_wait.wait(5)
        return {"status": "success", "result": "too late"}

    def cancel(agent_id: str, *, _attempt: Subagent) -> None:
        assert _attempt is attempts[agent_id]
        cleanup_threads.append(threading.current_thread())
        cancelling[agent_id].set()
        assert release_cancel.wait(10)

    def run() -> None:
        rows.extend(
            batch.subagent_pipeline(
                [(item, "dummy") for item in "abc"],
                lambda item, prev: item,
                lambda item, prev: prev,
                timeout=10,
                use_subprocess=True,
            )
        )
        done.set()

    monkeypatch.setattr(batch, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(
        batch,
        "threading",
        SimpleNamespace(
            Thread=DeadlineThread, Lock=threading.Lock, Event=threading.Event
        ),
    )
    monkeypatch.setattr(batch, "subagent", spawn)
    monkeypatch.setattr(batch, "subagent_wait", wait)
    monkeypatch.setattr(batch, "subagent_cancel", cancel)
    caller = threading.Thread(target=run, daemon=True)
    caller.start()
    try:
        assert done.wait(5), "timeout snapshot waited for the cleanup grace period"
        assert [[stage["status"] for stage in row] for row in rows] == [
            ["timeout", "timeout"] for _ in attempts
        ]
        assert all(attempt.cancel_event.is_set() for attempt in attempts.values())
        assert all(started.wait(5) for started in cancelling.values())
        assert all(not worker.daemon for worker in cleanup_threads)
    finally:
        release_wait.set()
        release_cancel.set()
        caller.join(5)
        for worker in (*stage_threads, *cleanup_threads):
            threading.Thread.join(worker, timeout=5)
