import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from gptme.logmanager import LogManager
from gptme.logmanager.locking import held_by_another_process


def _probe_other_process(logdir: Path) -> subprocess.CompletedProcess[str]:
    code = (
        "import sys; from pathlib import Path; "
        "from gptme.logmanager import LogManager; "
        "manager = LogManager(logdir=Path(sys.argv[1])); "
        "manager._release_lock()"
    )
    return subprocess.run(
        [sys.executable, "-c", code, str(logdir)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows-specific msvcrt locking behavior")
def test_same_process_conversation_lock_lifetime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-process users must keep the shared Windows lock until the last release."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    logdir = tmp_path / "conversation"

    first = LogManager(logdir=logdir)
    second = LogManager(logdir=logdir)
    try:
        first._release_lock()

        blocked = _probe_other_process(logdir)
        assert blocked.returncode != 0
        assert "Another gptme instance is using" in blocked.stderr
    finally:
        second._release_lock()
        first._release_lock()

    available = _probe_other_process(logdir)
    assert available.returncode == 0, available.stderr


def test_del_swallows_shutdown_attribute_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """__del__ must not raise if release_lock hits globals cleared during
    interpreter shutdown (reproduces the hazard without depending on Windows
    or actual interpreter teardown)."""
    logdir = tmp_path / "conversation"
    manager = LogManager(logdir=logdir)

    def boom(self: LogManager) -> None:
        raise AttributeError("module global cleared during shutdown")

    monkeypatch.setattr(LogManager, "_release_lock", boom)
    manager.__del__()  # must not propagate

    monkeypatch.undo()
    manager._release_lock()


def test_windows_registry_reuse_with_raw_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise Windows registry logic on every platform, not native OS trust."""
    from io import FileIO
    from types import SimpleNamespace

    from gptme.logmanager import manager as module

    first = LogManager(logdir=tmp_path / "conversation", lock=False)
    second = LogManager(logdir=first.logdir, lock=False)
    for manager in (first, second):
        manager._lockfile = manager.logdir / ".lock"
        manager._lockfile.touch(exist_ok=True)
        manager._lock_fd = FileIO(manager._lockfile, "r+")
    unlocks: list[int] = []
    monkeypatch.setattr(module, "os", SimpleNamespace(name="nt", getpid=os.getpid))
    monkeypatch.setattr(LogManager, "_platform_lock", staticmethod(lambda fd: None))
    monkeypatch.setattr(
        LogManager,
        "_platform_unlock",
        staticmethod(lambda fd: unlocks.append(fd.fileno())),
    )
    try:
        assert first._acquire_lock_fd()
        assert not second._acquire_lock_fd()
        state = module._windows_lock_owners[first._lockfile.resolve()]
        assert state.refcount == 2
        assert isinstance(state.fd, FileIO)
        assert first._lockfile.read_text() == str(os.getpid())
        first._release_lock()
        first._release_lock()
        assert state.refcount == 1
        assert not state.fd.closed
        assert not unlocks
        second._release_lock()
        second._release_lock()
        assert state.fd.closed
        assert len(unlocks) == 1
        assert first._lockfile.resolve() not in module._windows_lock_owners
    finally:
        first._release_lock()
        second._release_lock()


def test_partial_constructor_cleanup_is_harmless() -> None:
    manager = LogManager.__new__(LogManager)
    manager.__del__()


def _hold_probe(logdir: Path, seconds: float) -> subprocess.Popen[str]:
    """Hold the lifetime flock from another process, as cleanup discovery does."""
    code = (
        "import sys, time; from pathlib import Path; "
        "from gptme.logmanager.locking import unowned_conversation\n"
        "with unowned_conversation(Path(sys.argv[1])):\n"
        "    print('holding', flush=True); time.sleep(float(sys.argv[2]))\n"
    )
    probe = subprocess.Popen(
        [sys.executable, "-c", code, str(logdir), str(seconds)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert probe.stdout is not None
    assert probe.stdout.readline().strip() == "holding"
    return probe


@pytest.mark.skipif(os.name == "nt", reason="flock probe semantics")
def test_probe_on_own_released_lock_waits_instead_of_skipping_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gptme#5975: our PID left in .lock must not stand in for owning the flock."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    logdir = tmp_path / "conversation"
    LogManager(logdir=logdir)._release_lock()
    assert (logdir / ".lock").read_text() == str(os.getpid())

    probe = _hold_probe(logdir, 0.5)
    owner = LogManager(logdir=logdir)
    try:
        assert probe.wait(timeout=10) == 0
        blocked = _probe_other_process(logdir)
        assert blocked.returncode != 0
        assert "Another gptme instance" in blocked.stderr
    finally:
        owner._release_lock()

    available = _probe_other_process(logdir)
    assert available.returncode == 0, available.stderr


@pytest.mark.skipif(os.name == "nt", reason="flock probe semantics")
def test_probe_holding_own_released_lock_too_long_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.logmanager import manager as module

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(module, "_FOREIGN_LOCK_HOLDER_TIMEOUT", 0.1)
    logdir = tmp_path / "conversation"
    LogManager(logdir=logdir)._release_lock()

    probe = _hold_probe(logdir, 3)
    try:
        with pytest.raises(RuntimeError, match="Another gptme instance"):
            LogManager(logdir=logdir)
    finally:
        probe.kill()
        probe.wait()


@pytest.mark.skipif(os.name == "nt", reason="POSIX lock holder")
def test_server_says_when_a_terminal_holds_the_conversation(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.dirs import get_logs_dir

    url = "/api/v2/conversations/test-held-elsewhere"
    assert client.put(url, json={}).status_code == 200
    logdir = get_logs_dir() / "test-held-elsewhere"
    code = (
        "import fcntl, sys; f = open(sys.argv[1], 'r+'); "
        "fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); sys.stdin.read()"
    )
    lock = logdir / ".lock"
    lock.touch()
    holder = subprocess.Popen(
        [sys.executable, "-c", code, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        response = client.post(url, json={"role": "user", "content": "hi"})
    finally:
        holder.communicate("")
    assert response.status_code == 409
    assert "This conversation is in use" in response.get_json()["error"]


@contextmanager
def _locked_by_child(logdir: Path, pid_text: str):
    if os.name == "nt":
        pytest.skip("POSIX flock test")
    (logdir / ".lock").write_text(pid_text)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, sys; "
                "f = open(sys.argv[1], 'r+'); "
                "fcntl.flock(f, fcntl.LOCK_EX); "
                "sys.stdout.write('ready\\n'); sys.stdout.flush(); "
                "sys.stdin.read()"
            ),
            str(logdir / ".lock"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "ready"
        yield
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait(timeout=5)


@pytest.mark.parametrize(
    "bad_pid",
    ["0", "-1", str(-os.getpgrp()) if hasattr(os, "getpgrp") else "-2"],
)
def test_held_by_another_process_ignores_non_positive_pid(
    tmp_path: Path, bad_pid: str
) -> None:
    """Non-positive PIDs in .lock must not be passed to os.kill()."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    with _locked_by_child(logdir, bad_pid):
        assert not held_by_another_process(logdir)
