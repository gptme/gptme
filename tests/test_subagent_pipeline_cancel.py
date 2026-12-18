"""Model-free regressions for exact-attempt cancellation and deadline cleanup."""

import os
import signal
import subprocess
import sys
import threading
import time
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


@pytest.mark.parametrize("use_acp", [False, True], ids=["thread", "acp"])
def test_queued_attempt_with_cached_timeout_skips_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_acp: bool
) -> None:
    sem = threading.BoundedSemaphore(1)
    assert sem.acquire(blocking=False)
    waiting_for_slot = threading.Event()

    def get_slot_sem() -> threading.BoundedSemaphore:
        waiting_for_slot.set()
        return sem

    run_thread = MagicMock(side_effect=AssertionError("queued thread executed"))
    acp_client = MagicMock(side_effect=AssertionError("queued ACP executed"))
    monkeypatch.setattr(api, "get_slot_sem", get_slot_sem)
    monkeypatch.setattr(api, "current_workspace", lambda: tmp_path)
    monkeypatch.setattr(execution, "_create_subagent_thread", run_thread)
    monkeypatch.setattr("gptme.acp.client.GptmeAcpClient", acp_client)
    monkeypatch.setattr(
        import_module("gptme.cli.main"), "get_logdir", lambda name: tmp_path / name
    )

    attempt = api._spawn_subagent(
        "cached-queued",
        "Do not execute",
        model=None if use_acp else "test/test",
        use_acp=use_acp,
        acp_command="fake-acp",
        isolated=True,
    )
    assert attempt is not None and attempt.thread is not None
    terminal = ReturnType("timeout", "Timed out while waiting for a slot")
    try:
        assert waiting_for_slot.wait(5)
        assert attempt.worktree_path is not None and attempt.worktree_path.is_dir()
        assert not attempt.cancel_event.is_set()
        # Publish the terminal outcome independently of the cancellation signal.
        assert types.set_subagent_result_if_absent(
            attempt.agent_id, terminal, attempt=attempt
        )
        assert not attempt.cancel_event.is_set()
    finally:
        sem.release()
        attempt.thread.join(5)

    assert not attempt.thread.is_alive()
    assert not attempt.cancel_event.is_set()
    assert attempt.status() == terminal
    run_thread.assert_not_called()
    acp_client.assert_not_called()
    assert not attempt.worktree_path.exists()
    assert sem.acquire(blocking=False)


@pytest.mark.skipif(execution._import_fcntl() is None, reason="needs writer lease")
def test_pipeline_cancel_reaps_and_sweeps_when_control_enqueue_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt = _subprocess_attempt(tmp_path, "original", 1)
    persistence.persist_subagent_meta(attempt)
    process = cast(MagicMock, attempt.process)
    append = MagicMock(side_effect=OSError("control file not writable"))
    sweep = MagicMock()
    monkeypatch.setattr("gptme.tools.subagent.control.append_control_op", append)
    monkeypatch.setattr(execution, "_kill_recorded_shell_groups", sweep)
    monkeypatch.setattr(execution, "_proc_start_ticks", lambda pid: 42)

    api._cancel_subagent(attempt.agent_id, _attempt=attempt)

    append.assert_called_once_with(attempt.logdir, "cancel", agent_id=attempt.agent_id)
    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=5)
    sweep.assert_called_once_with(
        attempt.logdir / execution._SHELL_PGIDS_FILENAME, after_ticks=42
    )


@pytest.mark.parametrize("lease_error", [False, True], ids=["busy", "os-error"])
def test_pipeline_cancel_leaves_sidecar_without_writer_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lease_error: bool
) -> None:
    attempt = _subprocess_attempt(tmp_path, "original", 1)
    persistence.persist_subagent_meta(attempt)
    process = cast(MagicMock, attempt.process)
    sidecar = attempt.logdir / execution._SHELL_PGIDS_FILENAME
    sidecar.write_text("owned by another writer")
    acquire_lease = MagicMock(
        return_value=None,
        side_effect=OSError("lease not writable") if lease_error else None,
    )
    sweep = MagicMock()
    monkeypatch.setattr(execution, "acquire_writer_lease", acquire_lease)
    monkeypatch.setattr(execution, "_kill_recorded_shell_groups", sweep)

    api._cancel_subagent(attempt.agent_id, _attempt=attempt)

    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=5)
    acquire_lease.assert_called_once_with(attempt.logdir)
    sweep.assert_not_called()
    assert sidecar.read_text() == "owned by another writer"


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
        try:
            assert release_cancel.wait(10)
        finally:
            _attempt._pipeline_reap_done.set()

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
    keepers: list[threading.Thread] = []
    try:
        assert done.wait(5), "timeout snapshot waited for the cleanup grace period"
        assert [[stage["status"] for stage in row] for row in rows] == [
            ["timeout", "timeout"] for _ in attempts
        ]
        assert all(attempt.cancel_event.is_set() for attempt in attempts.values())
        assert all(started.wait(5) for started in cancelling.values())
        assert all(worker.daemon for worker in cleanup_threads)
        keepers = [
            worker
            for worker in threading.enumerate()
            if worker.name in {f"pipeline-reap-{agent_id}" for agent_id in attempts}
        ]
        assert len(keepers) == len(attempts)
        assert all(not worker.daemon for worker in keepers)
    finally:
        release_wait.set()
        release_cancel.set()
        caller.join(5)
        for worker in (*stage_threads, *cleanup_threads, *keepers):
            threading.Thread.join(worker, timeout=5)


@pytest.mark.parametrize("mode", ["thread", "acp", "subprocess"])
def test_unstarted_pipeline_step_does_not_hold_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    started = threading.Event()
    release = threading.Event()

    def cancel() -> None:
        started.set()
        release.wait(5)

    attempt = Subagent("item-s0", "stage", None, tmp_path, None)
    object.__setattr__(attempt, "execution_mode", mode)
    stage = batch._PipelineStage(attempt.agent_id, attempt)
    monkeypatch.setattr(stage, "cancel", cancel)

    worker = stage.cancel_in_background()
    try:
        assert started.wait(5)
        assert worker.daemon
        assert attempt.cancel_event.is_set()
        assert not any(t.name == "pipeline-reap-item-s0" for t in threading.enumerate())
    finally:
        release.set()
        worker.join(5)


@pytest.mark.parametrize("published", [False, True], ids=["launch", "cleanup"])
def test_shutdown_guard_does_not_wait_forever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, published: bool
) -> None:
    attempt = Subagent(
        "hung-launch", "stage", None, tmp_path, None, execution_mode="subprocess"
    )
    launch_ready = threading.Event()
    if published:
        launch_ready.set()
    object.__setattr__(attempt, "_launch_ready", launch_ready)
    monkeypatch.setattr(batch, "_PIPELINE_PUBLISH_EXIT_GRACE", 0)
    monkeypatch.setattr(batch, "_PIPELINE_REAP_EXIT_GRACE", 0)
    threads: list[threading.Thread] = []

    class TrackThread(threading.Thread):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            threads.append(self)

    monkeypatch.setattr(
        batch,
        "threading",
        SimpleNamespace(Thread=TrackThread, Event=threading.Event),
    )
    stage = batch._PipelineStage(attempt.agent_id, attempt)
    monkeypatch.setattr(stage, "cancel", lambda: None)

    stage.cancel_in_background()
    assert len(threads) == 2 and threads[0].daemon and not threads[1].daemon
    for worker in threads:
        worker.join(2)
        assert not worker.is_alive()


def test_pipeline_cancel_before_launch_commit_prevents_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checking_cache = threading.Event()
    release_cache = threading.Event()
    original_lookup = Subagent._cached_result
    launch = MagicMock(side_effect=AssertionError("cancelled subprocess launched"))

    def check_cache(attempt: Subagent, *, exact: bool = False) -> ReturnType | None:
        if threading.current_thread() is attempt.thread:
            checking_cache.set()
            assert release_cache.wait(5)
            return None
        return original_lookup(attempt, exact=exact)

    monkeypatch.setattr(Subagent, "_cached_result", check_cache)
    monkeypatch.setattr(execution, "_run_subagent_subprocess", launch)
    monkeypatch.setattr(
        import_module("gptme.cli.main"), "get_logdir", lambda name: tmp_path / name
    )
    attempt = api._spawn_subagent(
        "pipeline-uncommitted", "test stage", use_subprocess=True, model="test/test"
    )
    assert attempt is not None and attempt.thread is not None
    try:
        assert checking_cache.wait(5)
        worker = batch._PipelineStage(attempt.agent_id, attempt).cancel_in_background()
        worker.join(5)
    finally:
        release_cache.set()
        attempt.thread.join(5)
    assert not attempt.thread.is_alive()
    launch.assert_not_called()


def test_pipeline_deadline_before_registration_prevents_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persisting = threading.Event()
    release = threading.Event()
    staged: list[tuple[threading.Thread, Subagent]] = []
    launched = MagicMock(side_effect=AssertionError("late subprocess launched"))
    original_persist = api.persist_subagent_meta

    def persist(subagent: Subagent) -> None:
        staged.append((threading.current_thread(), subagent))
        persisting.set()
        assert release.wait(5)
        original_persist(subagent)

    class DeadlineThread(threading.Thread):
        def join(self, timeout: float | None = None) -> None:
            # Expire the caller's join while registration is still pending.
            assert persisting.wait(5)

    monkeypatch.setattr(api, "persist_subagent_meta", persist)
    monkeypatch.setattr(execution, "_run_subagent_subprocess", launched)
    monkeypatch.setattr(
        import_module("gptme.cli.main"), "get_logdir", lambda name: tmp_path / name
    )
    monkeypatch.setattr(
        batch,
        "threading",
        SimpleNamespace(
            Thread=DeadlineThread, Lock=threading.Lock, Event=threading.Event
        ),
    )

    try:
        rows = batch.subagent_pipeline(
            [("late-register", "test")],
            lambda item, _: item,
            timeout=10,
            use_subprocess=True,
            model="test/test",
        )
        assert rows[0][0]["status"] == "timeout"
    finally:
        release.set()
        for stage_worker, attempt in staged:
            threading.Thread.join(stage_worker, 5)
            assert not stage_worker.is_alive()
            assert attempt.thread is not None
            attempt.thread.join(5)
            assert not attempt.thread.is_alive()
    launched.assert_not_called()


@pytest.mark.slow
@pytest.mark.skipif(os.name != "posix", reason="requires SIGTERM and SIGKILL")
@pytest.mark.parametrize(
    "phase", ["unpublished", "published", "late-return", "healthy"]
)
def test_pipeline_process_is_reaped_before_normal_interpreter_exit(
    tmp_path: Path, phase: str
) -> None:
    # Use an actual interpreter exit and actual child, but replace the LLM CLI's
    # command with a local sleeping process. The parent calls the public API.
    helper = Path(__file__).parent / "fixtures" / "subagent_pipeline_shutdown.py"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    with (
        (tmp_path / "parent.stderr").open("w+") as errors,
        subprocess.Popen(
            [sys.executable, str(helper), str(tmp_path), phase],
            cwd=tmp_path,
            env=env,
            stderr=errors,
        ) as parent,
    ):
        try:
            snapshot = tmp_path / "snapshot"
            until = time.monotonic() + 10
            while not snapshot.exists() and parent.poll() is None:
                assert time.monotonic() < until, "pipeline did not return in time"
                time.sleep(0.01)
            errors.seek(0)
            assert snapshot.exists(), errors.read()
            assert (tmp_path / "ready").exists()
            if phase == "unpublished":
                # The launcher can publish only after the snapshot returns.
                # In late-return mode the API stays blocked until shutdown.
                (tmp_path / "release").touch()
            assert parent.wait(timeout=10 if phase != "healthy" else 2) == 0
            if phase == "healthy":
                assert not (tmp_path / "cancel").exists()
            else:
                cancel = tmp_path / "cancel"
                reaped = tmp_path / "reaped"
                assert cancel.exists(), "parent exited before cancellation began"
                assert cancel.read_text().splitlines() == ["reaper"]
                assert reaped.exists(), "parent exited before the child was reaped"
                assert reaped.read_text() == str(-signal.SIGKILL)
        finally:
            (tmp_path / "release").touch()
            if parent.poll() is None:
                parent.kill()
            parent.wait(timeout=5)
            # A broken implementation would leave the harmless test
            # process alive. It also self-exits if the test is interrupted.
            (tmp_path / "force-exit").touch()
