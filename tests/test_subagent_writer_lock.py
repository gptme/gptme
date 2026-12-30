"""Tests for the subprocess writer-lease mechanism.

The writer lock (subagent-writer.lock) is held exclusively by the child process
for its entire lifetime via an inherited file descriptor. A surviving child after
a parent crash keeps the kernel flock until it exits, allowing is_running() to
detect liveness cross-restart without a stale PID file.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from gptme.tools.subagent.execution import WRITER_LOCK_FILENAME
from gptme.tools.subagent.types import Subagent


def _make_sa(logdir: Path, *, process=None) -> Subagent:
    """Minimal Subagent in subprocess mode, no live process reference (rehydrated)."""
    return Subagent(
        agent_id="lock-test",
        prompt="test",
        thread=None,
        logdir=logdir,
        model=None,
        execution_mode="subprocess",
        process=process,
    )


def _child_holding_lock(
    lock_path: Path, ready_event: threading.Event
) -> subprocess.Popen:
    """Launch a subprocess that holds LOCK_EX on lock_path until killed."""
    # The child opens the lock file and holds LOCK_EX until it exits.
    script = (
        "import fcntl, time, sys; "
        "f = open(sys.argv[1], 'r+b'); "
        "fcntl.flock(f, fcntl.LOCK_EX); "
        "print('locked', flush=True); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    # Wait until the child reports it has the lock.
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert b"locked" in line, f"child did not acquire lock: {line!r}"
    return proc


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_is_running_returns_true_while_child_holds_lock(tmp_path):
    """is_running() must return True when the lock file is held by another process."""
    lock_path = tmp_path / WRITER_LOCK_FILENAME
    lock_path.touch()

    proc = _child_holding_lock(lock_path, threading.Event())
    try:
        sa = _make_sa(tmp_path)
        assert sa.is_running() is True, (
            "expected is_running=True while child holds lock"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_is_running_returns_false_after_child_exits(tmp_path):
    """is_running() must return False once the lock-holding child exits."""
    lock_path = tmp_path / WRITER_LOCK_FILENAME
    lock_path.touch()

    proc = _child_holding_lock(lock_path, threading.Event())
    proc.terminate()
    proc.wait(timeout=5)

    # Give the kernel a moment to release the flock (should be immediate).
    deadline = time.monotonic() + 1.0
    sa = _make_sa(tmp_path)
    while time.monotonic() < deadline:
        if not sa.is_running():
            break
        time.sleep(0.01)
    assert sa.is_running() is False, "expected is_running=False after child exited"


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_is_running_returns_false_when_lock_file_absent(tmp_path):
    """No lock file → subagent was spawned before the lease mechanism; not running."""
    sa = _make_sa(tmp_path)
    assert sa.is_running() is False


def test_is_running_uses_process_poll_when_process_present(tmp_path):
    """When a live process ref is available, poll() takes precedence over the lock file."""
    from unittest.mock import MagicMock

    mock_proc = MagicMock()
    mock_proc.poll.return_value = None  # still running

    # No lock file — but process ref wins.
    sa = _make_sa(tmp_path, process=mock_proc)
    assert sa.is_running() is True

    mock_proc.poll.return_value = 0  # exited
    assert sa.is_running() is False


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_launcher_rejects_busy_lease_without_starting_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A losing parent must not queue a second writer behind the active child."""
    import fcntl

    from gptme.tools.subagent import execution

    lock_path = tmp_path / WRITER_LOCK_FILENAME
    with lock_path.open("w+b") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        monkeypatch.setattr(execution.tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(
            execution.subprocess,
            "Popen",
            lambda *a, **kw: pytest.fail("busy lease must not launch a child"),
        )
        # Bound the old blocking implementation so the regression fails instead
        # of hanging pytest. The fixed implementation returns before release.
        release = threading.Timer(1, lambda: fcntl.flock(holder, fcntl.LOCK_UN))
        release.start()
        try:
            with pytest.raises(BlockingIOError):
                execution._run_subagent_subprocess(
                    "continue",
                    tmp_path,
                    None,
                    tmp_path,
                    resume=True,
                    parent_allow_hosts=None,
                )
            assert not list(tmp_path.glob("gptme-prompt-*.txt"))
        finally:
            release.cancel()
            release.join()


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_real_launcher_hands_lease_to_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise real Popen/pass_fds, without inference or a child-side flock."""
    from gptme.tools.subagent import execution

    ready = tmp_path / "ready"
    release = tmp_path / "release"
    real_popen = subprocess.Popen
    script = (
        "import pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).touch(); "
        "\nwhile not pathlib.Path(sys.argv[2]).exists(): time.sleep(0.01)"
    )

    def launch_stub(cmd: list[str], **kwargs) -> subprocess.Popen:
        return real_popen(
            [sys.executable, "-c", script, str(ready), str(release)], **kwargs
        )

    monkeypatch.setattr(execution.subprocess, "Popen", launch_stub)
    proc = execution._run_subagent_subprocess(
        "continue", tmp_path, None, tmp_path, resume=True, parent_allow_hosts=None
    )
    try:
        deadline = time.monotonic() + 5
        while (
            not ready.exists() and proc.poll() is None and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert ready.exists(), "child did not reach readiness before exit/deadline"
        # Launcher has returned and closed its own descriptor. Only the child's
        # inherited fd can keep this lease held.
        assert _make_sa(tmp_path).is_running()
        release.touch()
        assert proc.wait(timeout=5) == 0
        assert not _make_sa(tmp_path).is_running()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_launcher_failure_releases_lease_and_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Popen failure must not strand the lease or the temporary prompt."""
    from gptme.tools.subagent import execution

    monkeypatch.setattr(execution.tempfile, "tempdir", str(tmp_path))

    def fail_launch(*args, **kwargs) -> subprocess.Popen:
        raise OSError("launch failed")

    monkeypatch.setattr(execution.subprocess, "Popen", fail_launch)
    with pytest.raises(OSError, match="launch failed"):
        execution._run_subagent_subprocess(
            "continue", tmp_path, None, tmp_path, resume=True, parent_allow_hosts=None
        )
    assert not _make_sa(tmp_path).is_running()
    assert not list(tmp_path.glob("gptme-prompt-*.txt"))


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_lease_acquire_and_probe_are_serialized_by_gate(tmp_path: Path) -> None:
    """A liveness probe must never overlap a lease acquisition.

    Otherwise the probe's transient flock reads as a competing writer and
    rejects a valid continuation. Both go through the gate, so while the gate is
    held neither completes; after release both succeed with no writer present.
    """
    import fcntl

    from gptme.tools.subagent import execution

    (tmp_path / WRITER_LOCK_FILENAME).touch()
    results: dict[str, object] = {}

    def probe() -> None:
        results["probe"] = execution.writer_lease_held(tmp_path)

    def acquire() -> None:
        results["lease"] = execution.acquire_writer_lease(tmp_path)

    with (tmp_path / execution.WRITER_GATE_FILENAME).open("a+b") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        threads = [threading.Thread(target=probe), threading.Thread(target=acquire)]
        for t in threads:
            t.start()
        time.sleep(0.2)
        assert results == {}, "probe/acquire must wait on the gate"
        fcntl.flock(gate, fcntl.LOCK_UN)
        for t in threads:
            t.join(timeout=5)
    lease = results["lease"]
    assert lease is not None
    lease.close()  # type: ignore[attr-defined]
    # The acquirer was never rejected by the probe (it would have raised
    # BlockingIOError and left no "lease" result). A probe that ran after the
    # acquisition legitimately reports the now-real writer.
    assert "probe" in results


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_continue_rejected_by_busy_lease_leaves_active_attempt_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected continuation must not publish metadata or a failure outcome."""
    import fcntl

    from gptme.tools.subagent import api, execution
    from gptme.tools.subagent.types import ReturnType

    (tmp_path / "conversation.jsonl").write_text("")
    sa = _make_sa(tmp_path)
    with api._subagents_lock:
        api._subagents.append(sa)
    with api._subagent_results_lock:
        api._subagent_results[sa.agent_id] = ReturnType("success", "done")
    persisted: list[object] = []
    monkeypatch.setattr(api, "persist_subagent_meta", persisted.append)
    monkeypatch.setattr(
        execution,
        "_run_subagent_subprocess",
        lambda *a, **kw: pytest.fail("busy lease must not launch a child"),
    )
    try:
        # Simulate another parent's child (a live holder) appearing right after
        # this caller's is_running() probe: the lease acquisition must refuse.
        holder = (tmp_path / WRITER_LOCK_FILENAME).open("a+b")
        fcntl.flock(holder, fcntl.LOCK_EX)
        monkeypatch.setattr(Subagent, "is_running", lambda self: False)
        with pytest.raises(ValueError, match="still running"):
            api.subagent_continue(sa.agent_id, "again")
        assert persisted == []
        with api._subagents_lock:
            assert api._subagents == [sa]
        with api._subagent_results_lock:
            assert api._subagent_results[sa.agent_id] == ReturnType("success", "done")
    finally:
        holder.close()
        with api._subagents_lock:
            api._subagents[:] = [s for s in api._subagents if s is not sa]
        with api._subagent_results_lock:
            api._subagent_results.pop(sa.agent_id, None)


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_stale_monitor_cannot_publish_into_resumed_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A previous attempt's monitor must not cache its result for the resumed attempt.

    The child exits (lease released, ``poll()`` set) a moment before its monitor
    thread caches the outcome. A continuation that lands in that window starts a
    new generation; the late monitor then writes the OLD result, which makes the
    running new attempt report a stale terminal status.
    """
    from gptme.tools.subagent import api, execution
    from gptme.tools.subagent.types import ReturnType

    (tmp_path / "conversation.jsonl").write_text("")
    old_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    old_proc.wait()
    sa = Subagent(
        agent_id="stale-gen",
        prompt="test",
        thread=None,
        logdir=tmp_path,
        model=None,
        execution_mode="subprocess",
        process=old_proc,
        started_at=time.time() - 10,
    )
    with api._subagents_lock:
        api._subagents.append(sa)

    # Gen 1's monitor is delayed right before it caches its outcome.
    reached = threading.Event()
    proceed = threading.Event()
    real_set = execution.set_subagent_result_if_absent

    def delayed_set(agent_id: str, result: ReturnType, **kwargs: object) -> bool:
        reached.set()
        assert proceed.wait(10)
        return real_set(agent_id, result, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(execution, "set_subagent_result_if_absent", delayed_set)
    monkeypatch.setattr(execution, "_poll_subprocess_progress", lambda *a, **k: None)
    monkeypatch.setattr(api, "persist_subagent_meta", lambda sa: None)

    # Gen 2: the continuation's child is alive and its monitor blocks.
    gen2_alive = threading.Event()
    gen2_release = threading.Event()

    class _LiveProc:
        def poll(self):
            return None

    monkeypatch.setattr(
        execution, "_run_subagent_subprocess", lambda *a, **k: _LiveProc()
    )

    def blocking_monitor(sub: Subagent) -> None:
        gen2_alive.set()
        gen2_release.wait(10)

    stale = threading.Thread(target=execution._monitor_subprocess, args=(sa,))
    try:
        stale.start()
        assert reached.wait(10)
        # Child already exited: continuation is accepted before the outcome lands.
        monkeypatch.setattr(execution, "_monitor_subprocess", blocking_monitor)
        api.subagent_continue(sa.agent_id, "again")
        assert gen2_alive.wait(10)
        proceed.set()
        stale.join(10)
        with api._subagent_results_lock:
            leaked = api._subagent_results.get(sa.agent_id)
        assert leaked is None, f"stale generation cached {leaked!r} for resumed attempt"
    finally:
        proceed.set()
        gen2_release.set()
        stale.join(10)
        with api._subagents_lock:
            api._subagents[:] = [s for s in api._subagents if s.agent_id != sa.agent_id]
        with api._subagent_results_lock:
            api._subagent_results.pop(sa.agent_id, None)


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_continue_with_absent_workspace_fails_and_frees_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deleted workspace ends the attempt as a failure, not a stranded lease."""
    from gptme.tools.subagent import api, execution
    from gptme.tools.subagent.execution import writer_lease_held
    from gptme.tools.subagent.types import ReturnType

    logdir = tmp_path / "log"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text("")
    sa = Subagent(
        agent_id="gone-ws",
        prompt="test",
        thread=None,
        logdir=logdir,
        model=None,
        execution_mode="subprocess",
        workdir=tmp_path / "deleted-workspace",
        started_at=time.time() - 10,
    )
    with api._subagents_lock:
        api._subagents.append(sa)
    with api._subagent_results_lock:
        api._subagent_results[sa.agent_id] = ReturnType("success", "done")
    monkeypatch.setattr(api, "persist_subagent_meta", lambda sa: None)
    monkeypatch.setattr(execution.tempfile, "tempdir", str(tmp_path))
    try:
        api.subagent_continue(sa.agent_id, "again")
        deadline = time.time() + 15
        status = None
        while time.time() < deadline:
            with api._subagent_results_lock:
                cached = api._subagent_results.get(sa.agent_id)
            if cached is not None:
                status = cached.status
                break
            time.sleep(0.05)
        assert status == "failure", f"expected failure, got {status!r}"
        assert not writer_lease_held(logdir)
    finally:
        for t in threading.enumerate():
            if "run_continuation" in t.name:
                t.join(10)
        with api._subagents_lock:
            api._subagents[:] = [s for s in api._subagents if s.agent_id != sa.agent_id]
        with api._subagent_results_lock:
            api._subagent_results.pop(sa.agent_id, None)


@pytest.mark.skipif(sys.platform == "win32", reason="fcntl not available on Windows")
def test_successive_continuations_do_not_let_first_overwrite_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_continuation() must guard its result write with attempt=sa.

    When a second continuation starts before the first one's run_continuation()
    writes its result, the first must not overwrite the second's cache slot.
    The fix: pass attempt=sa to set_subagent_result_if_absent in run_continuation.
    """
    from gptme.tools.subagent import api
    from gptme.tools.subagent.types import ReturnType, set_subagent_result_if_absent

    logdir = tmp_path / "log"
    logdir.mkdir()
    (logdir / "conversation.jsonl").write_text("")

    sa1 = Subagent(
        agent_id="two-conts",
        prompt="first",
        thread=None,
        logdir=logdir,
        model=None,
        execution_mode="subprocess",
        started_at=time.time() - 20,
    )
    sa2 = Subagent(
        agent_id="two-conts",
        prompt="second",
        thread=None,
        logdir=logdir,
        model=None,
        execution_mode="subprocess",
        started_at=time.time() - 5,
    )

    # Simulate: registry holds sa2 (second continuation superseded sa1).
    with api._subagents_lock:
        api._subagents.append(sa2)

    # sa1's run_continuation writes stale result — attempt=sa1 should block it.
    stale = ReturnType("failure", "first continuation stale result")
    wrote = set_subagent_result_if_absent("two-conts", stale, attempt=sa1)
    assert not wrote, (
        "stale first-continuation write must be blocked when sa2 is registered"
    )

    # sa2's run_continuation writes its result — attempt=sa2 should succeed.
    good = ReturnType("success", "second continuation result")
    wrote2 = set_subagent_result_if_absent("two-conts", good, attempt=sa2)
    assert wrote2, "second continuation write must succeed"

    with api._subagent_results_lock:
        cached = api._subagent_results.get("two-conts")
    assert cached is not None and cached.status == "success", (
        f"cached result must be from second continuation, got {cached!r}"
    )

    # Cleanup
    with api._subagents_lock:
        api._subagents[:] = [s for s in api._subagents if s.agent_id != "two-conts"]
    with api._subagent_results_lock:
        api._subagent_results.pop("two-conts", None)
