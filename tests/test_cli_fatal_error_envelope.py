"""Tests for non-interactive fatal error envelope and exit taxonomy.

When gptme --non-interactive encounters a fatal LLM startup error, it should:
1. Append a terminal error event to conversation.jsonl
2. Exit with a class-specific code (75/76/77/1)
"""

import importlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from io import FileIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import gptme.cli.main as cli

# ---------------------------------------------------------------------------
# Minimal fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def runner(tmp_data_dir: Path) -> CliRunner:
    return CliRunner()


def _fake_config(tmp_path: Path) -> Any:
    return SimpleNamespace(
        chat=SimpleNamespace(
            agent_config=None,
            agent_profile=None,
            tools=["shell", "read"],
            interactive=False,
            tool_format="markdown",
            model="local/test",
            workspace=tmp_path,
            stream=False,
            agent=None,
            gear=None,
            no_confirm=True,
        ),
        project=None,
    )


def _setup_cli_mocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, chat_raises: Exception
) -> None:
    """Patch the minimal set of dependencies so the CLI reaches the chat() call."""
    config = _fake_config(tmp_path)
    monkeypatch.setattr("gptme.config.setup_config_from_cli", lambda **_: config)
    monkeypatch.setattr("gptme.tools.init_tools", lambda _, **kwargs: [])
    monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **_: None)
    monkeypatch.setattr("gptme.telemetry.shutdown_telemetry", lambda: None)

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise chat_raises

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", _raise)


def _provider_error(
    message: str, *, status_code: int | None = None, response: Any = None
) -> Exception:
    attrs: dict[str, Any] = {}
    if status_code is not None:
        attrs["status_code"] = status_code
    if response is not None:
        attrs["response"] = response
    exc_cls = type("ProviderError", (Exception,), attrs)
    return exc_cls(message)


def _read_line_with_timeout(proc: subprocess.Popen[str], timeout: float = 15.0) -> str:
    """Read one stdout line from ``proc`` with a cross-platform deadline."""
    assert proc.stdout is not None
    lines: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        lines.append(proc.stdout.readline())

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    reader.join(timeout)
    if reader.is_alive():
        proc.kill()
        _, stderr = proc.communicate(timeout=5)
        pytest.fail(
            f"Child process timed out after {timeout}s waiting for readiness: {stderr}"
        )
    return lines[0].strip() if lines else ""


def _stop_child(proc: subprocess.Popen[str], timeout: float = 5.0) -> None:
    """Stop a stdin-waiting helper child cleanly, falling back to kill."""
    if proc.poll() is not None:
        return
    try:
        proc.communicate("\n", timeout=timeout)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        proc.kill()
        proc.wait(timeout=timeout)


# ---------------------------------------------------------------------------
# Unit tests for _classify_fatal_error
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "expected_class", "expected_code"),
    [
        # Rate limit via ValueError from subscription LLM (the concrete production case)
        (
            ValueError("Codex API error 429: usage_limit_reached"),
            "rate_limit",
            cli.EXIT_RATE_LIMIT,
        ),
        # Rate limit via openai-style exception type name
        (
            type("RateLimitError", (Exception,), {})("too many requests"),
            "rate_limit",
            cli.EXIT_RATE_LIMIT,
        ),
        # Auth error via type name
        (
            type("AuthenticationError", (Exception,), {})("invalid key"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        # Auth error via 401 in message
        (
            ValueError("Codex API error 401: unauthorized"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        # Model unavailable via 503 in message
        (
            ValueError("Codex API error 503: service unavailable"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        # A model that the ChatGPT login doesn't offer: a 400 with OpenAI's code
        (
            ValueError(
                """Codex API error 400: {"detail":"The 'gpt-x' model is not supported"""
                """ when using Codex with a ChatGPT account.","error":{"type":"""
                """"invalid_request_error","code":"model_not_found"}}"""
            ),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        # Rate limit via bare "429 Too Many Requests" (no keyword suffix)
        (
            ValueError("429 Too Many Requests"),
            "rate_limit",
            cli.EXIT_RATE_LIMIT,
        ),
        # Auth error via bare "401 Client Error: Unauthorized" (no "api error" phrase)
        (
            ValueError(
                "401 Client Error: Unauthorized for url: https://api.example.com"
            ),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        # Model unavailable via SDK-native exception type (openai/anthropic style)
        (
            type("NotFoundError", (Exception,), {})("model not found"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        # ServiceUnavailableError (503) maps to model_unavailable
        (
            type("ServiceUnavailableError", (Exception,), {})("service down"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        # InternalServerError (HTTP 500/502/504) falls through to generic exit 1
        (
            type("InternalServerError", (Exception,), {})("upstream 500"),
            "generic",
            1,
        ),
        # Generic fallback
        (
            RuntimeError("something unexpected"),
            "generic",
            1,
        ),
        # Regression: substrings inside longer numbers must NOT misfire
        (
            RuntimeError("Another gptme instance (PID 14032) is using /tmp/logs/foo"),
            "generic",
            1,
        ),
        (
            RuntimeError("Context limit exceeded: 140352 tokens"),
            "generic",
            1,
        ),
        (
            RuntimeError("Request timed out after 4013 ms"),
            "generic",
            1,
        ),
        (
            RuntimeError("Request timed out after 5030 ms"),
            "generic",
            1,
        ),
        (
            RuntimeError("Found 4040 items"),
            "generic",
            1,
        ),
        (
            RuntimeError("Model claude-opus-4-7-20260401 failed"),
            "generic",
            1,
        ),
        (
            RuntimeError("Rate limit reset in 4290 ms"),
            "generic",
            1,
        ),
        # Regression: standalone non-status quantities (PID / tokens / ms) must NOT misfire
        (
            RuntimeError("Another gptme instance (PID 403) is using /tmp/logs/foo"),
            "generic",
            1,
        ),
        (
            RuntimeError("Another gptme instance (PID 1234) is using /tmp/logs/404"),
            "generic",
            1,
        ),
        (
            RuntimeError("Context limit exceeded: 403 tokens"),
            "generic",
            1,
        ),
        (
            RuntimeError("Request timed out after 401 ms"),
            "generic",
            1,
        ),
        (
            RuntimeError("Worker PID 403 exited unexpectedly"),
            "generic",
            1,
        ),
        (
            RuntimeError("Failed to bind port 401 on localhost"),
            "generic",
            1,
        ),
        (
            RuntimeError("Parse error at line 404"),
            "generic",
            1,
        ),
        # Regression: parse positions, ports, paths and grouped numbers
        (
            json.JSONDecodeError("Expecting value", " " * 403, 403),
            "generic",
            1,
        ),
        (
            ValueError("Expecting value: line 1 column 404 (char 9)"),
            "generic",
            1,
        ),
        (
            RuntimeError("Failed to connect to 127.0.0.1:503"),
            "generic",
            1,
        ),
        (
            RuntimeError("Failed to connect to localhost:401"),
            "generic",
            1,
        ),
        (
            FileNotFoundError("No such file: /srv/data/404"),
            "generic",
            1,
        ),
        (
            RuntimeError(r"No such file: C:\data\404"),
            "generic",
            1,
        ),
        (
            RuntimeError("Crash at file.py:404"),
            "generic",
            1,
        ),
        (
            RuntimeError("Processed 1,404 records"),
            "generic",
            1,
        ),
        # A compact status field is still a status despite the preceding colon
        (
            RuntimeError('{"error":{"code":401}}'),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        (
            RuntimeError("status_code:503"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        # Genuine standalone / HTTP-status messages must still classify properly
        (
            RuntimeError("401 Unauthorized"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        (
            RuntimeError("HTTP 403"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        (
            RuntimeError("HTTP 403 Forbidden"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        (
            RuntimeError("status 401"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        (
            RuntimeError("status 404"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        (
            RuntimeError("status 503"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        (
            ValueError("HTTP 404 Not Found"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        (
            ValueError("Error code: 403 - permission denied"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        (
            ValueError("HTTP/1.1 503 Service Unavailable"),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        (
            ValueError("401"),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        # Structured provider status_code / response.status_code attributes
        (
            _provider_error("bad token", status_code=401),
            "auth_error",
            cli.EXIT_AUTH_ERROR,
        ),
        (
            _provider_error(
                "HTTP 401 upstream hint",
                response=SimpleNamespace(status_code=503),
            ),
            "model_unavailable",
            cli.EXIT_MODEL_UNAVAIL,
        ),
        (
            _provider_error("rate limit exceeded", status_code=429),
            "rate_limit",
            cli.EXIT_RATE_LIMIT,
        ),
        (
            _provider_error("HTTP 401", status_code=500),
            "generic",
            1,
        ),
    ],
)
def test_classify_fatal_error(
    exc: Exception, expected_class: str, expected_code: int
) -> None:
    error_class, exit_code = cli._classify_fatal_error(exc)
    assert error_class == expected_class
    assert exit_code == expected_code


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (RuntimeError("Another gptme instance is using /tmp/logs/foo"), True),
        (
            RuntimeError("Another gptme instance (PID 1234) is using /tmp/logs/foo"),
            True,
        ),
        (RuntimeError("boom"), False),
        (RuntimeError("invalid config"), False),
    ],
)
def test_is_conversation_lock_error(exc: Exception, expected: bool) -> None:
    assert cli._is_conversation_lock_error(exc) is expected


# ---------------------------------------------------------------------------
# Unit tests for _write_terminal_error_to_log
# ---------------------------------------------------------------------------


def test_write_terminal_error_creates_jsonl_event(tmp_path: Path) -> None:
    """_write_terminal_error_to_log appends a valid JSON event to conversation.jsonl."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"

    cli._write_terminal_error_to_log(logdir, "rate_limit", 75, "quota exhausted")

    assert log_file.exists()
    event = json.loads(log_file.read_text().strip())
    assert event["role"] == "system"
    assert "rate_limit" in event["content"]
    assert "quota exhausted" in event["content"]
    assert event["metadata"]["error"] is True
    assert event["metadata"]["error_class"] == "rate_limit"
    assert event["metadata"]["exit_code"] == 75


def test_write_terminal_error_appends_to_existing_log(tmp_path: Path) -> None:
    """_write_terminal_error_to_log appends without truncating existing content."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    log_file.write_text('{"role":"user","content":"ping"}\n')

    cli._write_terminal_error_to_log(logdir, "auth_error", 76, "bad token")

    lines = log_file.read_text().strip().splitlines()
    assert len(lines) == 2
    user_event = json.loads(lines[0])
    assert user_event["role"] == "user"
    err_event = json.loads(lines[1])
    assert err_event["metadata"]["error_class"] == "auth_error"


def test_write_terminal_error_with_real_logmanager_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ownership registry covers POSIX too, not only Windows locks."""
    from gptme.logmanager import LogManager
    from gptme.logmanager import manager as logmanager_mod
    from gptme.message import Message

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    logdir = tmp_path / "owned"
    manager = LogManager(logdir=logdir)
    try:
        manager.append(Message("user", "ping"))
        assert (logdir / ".lock").resolve() in logmanager_mod._windows_lock_owners
        cli._write_terminal_error_to_log(logdir, "rate_limit", 75, "quota exhausted")
        events = [
            json.loads(line)
            for line in (logdir / "conversation.jsonl").read_text().splitlines()
        ]
        assert events[0]["content"] == "ping"
        assert events[-1]["metadata"]["exit_code"] == 75
        assert events[-1]["metadata"]["error_class"] == "rate_limit"
    finally:
        manager._release_lock()


def test_write_terminal_error_missing_logdir_is_silent(tmp_path: Path) -> None:
    """_write_terminal_error_to_log does not raise if logdir doesn't exist."""
    logdir = tmp_path / "nonexistent"
    cli._write_terminal_error_to_log(logdir, "generic", 1, "boom")
    # Should complete without raising


def test_write_terminal_error_skips_when_lifecycle_lock_held(tmp_path: Path) -> None:
    """Writer must not race conversation startup before .lock is created."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    original_content = '{"role":"user","content":"existing"}\n'
    log_file.write_text(original_content)

    holder_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from gptme.logmanager.locking import conversation_lifecycle_lock\n"
        "with conversation_lifecycle_lock(Path(sys.argv[1])):\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(logdir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = _read_line_with_timeout(holder)
        if ready != "LOCKED":
            holder.kill()
            _, stderr = holder.communicate(timeout=5)
            pytest.fail(f"Lifecycle lock holder failed to start ({ready!r}): {stderr}")

        # No .lock exists yet, simulating failure before LogManager.load.
        assert not (logdir / ".lock").exists()
        cli._write_terminal_error_to_log(logdir, "generic", 1, "should not race")
        assert log_file.read_text() == original_content
    finally:
        _stop_child(holder)

    # Once the lifecycle gate is released, writing succeeds.
    cli._write_terminal_error_to_log(logdir, "generic", 1, "after release")
    lines = log_file.read_text().strip().splitlines()
    assert len(lines) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX flock holder")
def test_write_terminal_error_skips_foreign_lock_with_colliding_pid(
    tmp_path: Path,
) -> None:
    """A foreign flock holder whose recorded PID equals ours must still block.

    Two containers sharing a logs dir can both run as PID 1, so the PID text in
    ``.lock`` cannot identify the in-process owner.
    """
    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    original_content = '{"role":"user","content":"existing"}\n'
    log_file.write_text(original_content)
    lockfile = logdir / ".lock"
    lockfile.write_text(str(os.getpid()))

    holder_code = (
        "import fcntl, sys\n"
        "f = open(sys.argv[1], 'r+')\n"
        "fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "print('LOCKED', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(lockfile)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = _read_line_with_timeout(holder)
        if ready != "LOCKED":
            holder.kill()
            _, stderr = holder.communicate(timeout=5)
            pytest.fail(f"Lock holder failed to start ({ready!r}): {stderr}")

        cli._write_terminal_error_to_log(logdir, "generic", 1, "must not append")
        assert log_file.read_text() == original_content
    finally:
        _stop_child(holder)


def test_write_terminal_error_holds_lifecycle_lock_through_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lifecycle lock must stay held across stale-.lock check and append."""
    from contextlib import contextmanager

    import gptme.logmanager.locking as locking_mod

    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    (logdir / ".lock").write_text("999999")

    events: list[str] = []
    real_lock = locking_mod.conversation_lifecycle_lock

    @contextmanager
    def _tracking_lifecycle_lock(path: Path, *, blocking: bool = True):
        events.append(f"enter:{blocking}")
        with real_lock(path, blocking=blocking):
            yield
        events.append("exit")

    monkeypatch.setattr(
        locking_mod, "conversation_lifecycle_lock", _tracking_lifecycle_lock
    )

    real_open = open

    def _tracking_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if Path(file) == log_file and "a" in mode:
            events.append("append")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _tracking_open)

    cli._write_terminal_error_to_log(logdir, "generic", 1, "stale lock append")
    assert events == ["enter:False", "append", "exit"]
    assert log_file.exists()


def test_write_terminal_error_respects_windows_msvcrt_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the Windows _msvcrt locking path on every platform."""
    from gptme.logmanager import manager as logmanager_mod

    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    original_content = '{"role":"user","content":"active"}\n'
    log_file.write_text(original_content)
    lockfile = logdir / ".lock"
    lockfile.write_text(str(os.getpid() + 1))
    lock_stat = lockfile.stat()
    lock_id = (lock_stat.st_dev, lock_stat.st_ino)

    calls: list[tuple[tuple[int, int], int]] = []
    lock_held_by_other = True

    class _FakeMsvcrt:
        LK_NBLCK = 2
        LK_UNLCK = 0

        @staticmethod
        def locking(fd: int, mode: int, nbytes: int) -> None:
            st = os.fstat(fd)
            fid = (st.st_dev, st.st_ino)
            calls.append((fid, mode))
            if lock_held_by_other and mode == _FakeMsvcrt.LK_NBLCK and fid == lock_id:
                raise PermissionError("locked by another Windows process")

    monkeypatch.setattr(logmanager_mod, "fcntl", None)
    monkeypatch.setattr(logmanager_mod, "_msvcrt", _FakeMsvcrt)

    # Held by another Windows process -> must refuse to append.
    cli._write_terminal_error_to_log(logdir, "generic", 1, "must not write")
    assert log_file.read_text() == original_content
    assert any(fid == lock_id and mode == _FakeMsvcrt.LK_NBLCK for fid, mode in calls)

    # Same-process Windows owner in _windows_lock_owners -> must allow append
    # even when a second handle cannot lock or read byte 0.
    calls.clear()
    dummy_fd = FileIO(lockfile, "r+")
    lock_key = lockfile.resolve()
    try:
        with logmanager_mod._windows_lock_owners_guard:
            logmanager_mod._windows_lock_owners[lock_key] = (
                logmanager_mod._WindowsLockState(dummy_fd)
            )
        cli._write_terminal_error_to_log(logdir, "auth_error", 76, "same-process win")
        lines = log_file.read_text().strip().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[1])["metadata"]["error_class"] == "auth_error"
    finally:
        with logmanager_mod._windows_lock_owners_guard:
            logmanager_mod._windows_lock_owners.pop(lock_key, None)
        dummy_fd.close()

    # Unlocked Windows .lock -> acquires and unlocks both gate and .lock, then writes.
    calls.clear()
    lock_held_by_other = False
    cli._write_terminal_error_to_log(logdir, "rate_limit", 75, "unlocked win")
    lines = log_file.read_text().strip().splitlines()
    assert len(lines) == 3
    assert (lock_id, _FakeMsvcrt.LK_NBLCK) in calls
    assert (lock_id, _FakeMsvcrt.LK_UNLCK) in calls


def test_write_terminal_error_refuses_when_no_locking_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If neither fcntl nor msvcrt is available, fail closed instead of appending."""
    from gptme.logmanager import manager as logmanager_mod

    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    original_content = '{"role":"user","content":"active"}\n'
    log_file.write_text(original_content)
    (logdir / ".lock").write_text(str(os.getpid() + 1))

    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.setattr(logmanager_mod, "fcntl", None)
    monkeypatch.setattr(logmanager_mod, "_msvcrt", None)

    cli._write_terminal_error_to_log(logdir, "generic", 1, "must not write")
    assert log_file.read_text() == original_content


@pytest.mark.parametrize(
    "raw_lock_bytes",
    [
        b"\xff\xfe",  # invalid UTF-8 -> UnicodeDecodeError
        "²".encode(),  # str.isdigit() is True, int() raises ValueError
        b"not-a-pid",
    ],
)
def test_write_terminal_error_corrupt_lock_pid_skips_without_raising(
    tmp_path: Path, raw_lock_bytes: bytes
) -> None:
    """Corrupt/unreadable .lock content must skip the write and never mask the error."""
    from gptme.logmanager import LogManager

    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    original_content = '{"role":"user","content":"active"}\n'
    log_file.write_text(original_content)
    lockfile = logdir / ".lock"
    lockfile.write_bytes(raw_lock_bytes)

    holder_fd = FileIO(lockfile, "r+")
    try:
        holder_fd.seek(0)
        LogManager._platform_lock(holder_fd)
        cli._write_terminal_error_to_log(logdir, "generic", 1, "must not write")
    finally:
        LogManager._platform_unlock(holder_fd)
        holder_fd.close()

    assert log_file.read_text() == original_content


def test_write_terminal_error_retries_briefly_when_prompt_queue_holds_lifecycle_lock(
    tmp_path: Path,
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
) -> None:
    """A transient ``gptme chats send`` lifecycle lock must not drop fatal error records."""
    from gptme.logmanager import manager as logmanager_mod

    conv_name = "busy-send-conv"
    logdir = cli.get_logs_dir() / conv_name
    logdir.mkdir(parents=True, exist_ok=True)
    log_file = logdir / "conversation.jsonl"
    log_file.write_text('{"role":"user","content":"ping"}\n')
    lockfile = logdir / ".lock"
    lockfile.write_text(str(os.getpid()))

    # Simulate the failing non-interactive run actively owning logdir/.lock.
    owner_fd = FileIO(lockfile, "r+")
    owner_fd.seek(0)
    logmanager_mod.LogManager._platform_lock(owner_fd)
    lock_key = lockfile.resolve()
    with logmanager_mod._windows_lock_owners_guard:
        logmanager_mod._windows_lock_owners[lock_key] = (
            logmanager_mod._WindowsLockState(owner_fd)
        )

    # Simulate a concurrent `gptme chats send` holding _prompt_queue_lock
    # (which acquires conversation_lifecycle_lock) while enqueueing a prompt.
    sender_code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from gptme.prompt_queue import _prompt_queue_lock, get_prompt_queue_path\n"
        "logdir = Path(sys.argv[1])\n"
        "with _prompt_queue_lock(logdir):\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.readline()\n"
        "    with get_prompt_queue_path(logdir).open('a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps({'content': 'follow-up'}) + '\\n')\n"
    )
    sender = subprocess.Popen(
        [sys.executable, "-c", sender_code, str(logdir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    release_thread: threading.Thread | None = None
    try:
        ready = _read_line_with_timeout(sender)
        if ready != "LOCKED":
            sender.kill()
            _, stderr = sender.communicate(timeout=5)
            pytest.fail(f"Prompt sender failed to start ({ready!r}): {stderr}")

        def _release_sender_after_delay() -> None:
            time.sleep(0.08)
            assert sender.stdin is not None
            try:
                sender.stdin.write("\n")
                sender.stdin.flush()
            except OSError:
                pass

        config = _fake_config(tmp_path)
        monkeypatch.setattr("gptme.config.setup_config_from_cli", lambda **_: config)
        monkeypatch.setattr("gptme.tools.init_tools", lambda *_, **__: [])
        monkeypatch.setattr("gptme.telemetry.init_telemetry", lambda **_: None)
        monkeypatch.setattr("gptme.telemetry.shutdown_telemetry", lambda: None)

        def _fail_while_sender_holds_gate(*args: Any, **kwargs: Any) -> None:
            nonlocal release_thread
            release_thread = threading.Thread(
                target=_release_sender_after_delay, daemon=True
            )
            release_thread.start()
            raise ValueError("Codex API error 429: usage_limit_reached")

        monkeypatch.setattr(
            importlib.import_module("gptme.chat"),
            "chat",
            _fail_while_sender_holds_gate,
        )

        result = runner.invoke(
            cli.main, ["--non-interactive", "--name", conv_name, "ping"]
        )
        assert result.exit_code == cli.EXIT_RATE_LIMIT, result.output

        if release_thread is not None:
            release_thread.join(timeout=5)
        sender.wait(timeout=5)
        assert sender.returncode == 0

        events = [
            json.loads(line)
            for line in log_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        error_events = [e for e in events if e.get("metadata", {}).get("error")]
        assert error_events, "Fatal error record was dropped while chats send held lock"
        assert error_events[-1]["metadata"]["error_class"] == "rate_limit"
        assert error_events[-1]["metadata"]["exit_code"] == cli.EXIT_RATE_LIMIT
        assert (logdir / "prompt-queue.jsonl").exists()
    finally:
        _stop_child(sender)
        with logmanager_mod._windows_lock_owners_guard:
            logmanager_mod._windows_lock_owners.pop(lock_key, None)
        logmanager_mod.LogManager._platform_unlock(owner_fd)
        owner_fd.close()


def test_write_terminal_error_retry_respects_foreign_owner_after_lifecycle_release(
    tmp_path: Path,
) -> None:
    """After waiting out a busy lifecycle gate, foreign .lock ownership must still skip."""
    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    original_content = '{"role":"user","content":"existing"}\n'
    log_file.write_text(original_content)

    # Child simulates another gptme instance starting up: holds the lifecycle
    # lock, creates and acquires .lock with its own PID, then releases the
    # lifecycle lock while keeping .lock held.
    starter_code = (
        "import os, sys\n"
        "from io import FileIO\n"
        "from pathlib import Path\n"
        "from gptme.logmanager import LogManager\n"
        "from gptme.logmanager.locking import conversation_lifecycle_lock\n"
        "logdir = Path(sys.argv[1])\n"
        "lockfile = logdir / '.lock'\n"
        "lock_fd = None\n"
        "with conversation_lifecycle_lock(logdir):\n"
        "    print('GATE_LOCKED', flush=True)\n"
        "    sys.stdin.readline()\n"
        "    lockfile.write_text(str(os.getpid()), encoding='utf-8')\n"
        "    lock_fd = FileIO(lockfile, 'r+')\n"
        "    lock_fd.seek(0)\n"
        "    LogManager._platform_lock(lock_fd)\n"
        "print('OWNED', flush=True)\n"
        "sys.stdin.readline()\n"
        "LogManager._platform_unlock(lock_fd)\n"
        "lock_fd.close()\n"
    )
    starter = subprocess.Popen(
        [sys.executable, "-c", starter_code, str(logdir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = _read_line_with_timeout(starter)
        if ready != "GATE_LOCKED":
            starter.kill()
            _, stderr = starter.communicate(timeout=5)
            pytest.fail(f"Starter failed to lock gate ({ready!r}): {stderr}")

        def _advance_starter() -> None:
            time.sleep(0.05)
            assert starter.stdin is not None
            try:
                starter.stdin.write("\n")
                starter.stdin.flush()
            except OSError:
                pass

        advancer = threading.Thread(target=_advance_starter, daemon=True)
        advancer.start()
        cli._write_terminal_error_to_log(logdir, "rate_limit", 75, "must not write")
        advancer.join(timeout=5)

        assert _read_line_with_timeout(starter) == "OWNED"
        assert log_file.read_text() == original_content
    finally:
        _stop_child(starter)


def test_write_terminal_error_skips_when_logdir_deleted_before_lock_acquired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If cleanup removes logdir while waiting for the lifecycle gate, do not recreate it."""
    from contextlib import contextmanager

    import gptme.logmanager.locking as locking_mod

    logdir = tmp_path / "conv"
    logdir.mkdir()
    real_lock = locking_mod.conversation_lifecycle_lock

    @contextmanager
    def _delete_before_entering(path: Path, *, blocking: bool = True):
        shutil.rmtree(path, ignore_errors=True)
        with real_lock(path, blocking=blocking):
            yield

    monkeypatch.setattr(
        locking_mod, "conversation_lifecycle_lock", _delete_before_entering
    )

    cli._write_terminal_error_to_log(logdir, "generic", 1, "deleted during wait")
    assert not logdir.exists()


def test_write_terminal_error_unregistered_same_pid_lock_and_unlock_error_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unregistered same-PID lock holders block; unlock errors are ignored."""
    from gptme.logmanager import manager as logmanager_mod

    logdir = tmp_path / "conv"
    logdir.mkdir()
    log_file = logdir / "conversation.jsonl"
    lockfile = logdir / ".lock"
    lockfile.write_text(str(os.getpid()))

    # Case 1: .lock is locked by an open handle in this process that is not
    # registered in _windows_lock_owners. The PID text matching ours proves
    # nothing (containers sharing a logs dir can both be PID 1) -> no append.
    holder_fd = FileIO(lockfile, "r+")
    try:
        holder_fd.seek(0)
        logmanager_mod.LogManager._platform_lock(holder_fd)
        cli._write_terminal_error_to_log(logdir, "auth_error", 76, "same pid ignored")
    finally:
        logmanager_mod.LogManager._platform_unlock(holder_fd)
        holder_fd.close()

    assert not log_file.exists()

    # Case 2: .lock is unlocked (acquired by writer), and _platform_unlock raises
    # on cleanup -> error is swallowed and the record still lands cleanly.
    lock_stat = lockfile.stat()
    lock_id = (lock_stat.st_dev, lock_stat.st_ino)
    real_unlock = logmanager_mod.LogManager._platform_unlock
    unlock_calls = 0

    def _flaky_unlock(fd: Any) -> None:
        nonlocal unlock_calls
        st = os.fstat(fd.fileno())
        real_unlock(fd)
        if (st.st_dev, st.st_ino) == lock_id:
            unlock_calls += 1
            raise OSError("simulated unlock failure")

    monkeypatch.setattr(
        logmanager_mod.LogManager, "_platform_unlock", staticmethod(_flaky_unlock)
    )
    cli._write_terminal_error_to_log(logdir, "rate_limit", 75, "unlock error ignored")
    assert unlock_calls == 1
    lines = log_file.read_text().strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["metadata"]["error_class"] == "rate_limit"


# ---------------------------------------------------------------------------
# Integration: CLI exit codes and conversation log
# ---------------------------------------------------------------------------


def test_rate_limit_exits_75_and_writes_error_event(
    tmp_path: Path,
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
) -> None:
    """A 429 usage_limit_reached exception → exit 75 + terminal error in conversation.jsonl."""
    _setup_cli_mocks(
        monkeypatch,
        tmp_path,
        chat_raises=ValueError("Codex API error 429: usage_limit_reached"),
    )
    result = runner.invoke(
        cli.main, ["--non-interactive", "--name", "test-rate-limit", "ping"]
    )

    assert result.exit_code == cli.EXIT_RATE_LIMIT, result.output

    # The conversation log should contain the terminal error event
    log_file = cli.get_logs_dir() / "test-rate-limit" / "conversation.jsonl"
    assert log_file.exists(), f"conversation.jsonl not found at {log_file}"
    events = [
        json.loads(line) for line in log_file.read_text().strip().splitlines() if line
    ]
    error_events = [e for e in events if e.get("metadata", {}).get("error")]
    assert error_events, "No error event written to conversation.jsonl"
    assert error_events[-1]["metadata"]["error_class"] == "rate_limit"
    assert error_events[-1]["metadata"]["exit_code"] == cli.EXIT_RATE_LIMIT


def test_auth_error_exits_76(
    tmp_path: Path,
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
) -> None:
    """A 401 error → exit 76."""
    _setup_cli_mocks(
        monkeypatch,
        tmp_path,
        chat_raises=ValueError("Codex API error 401: unauthorized"),
    )
    result = runner.invoke(
        cli.main, ["--non-interactive", "--name", "test-auth-err", "ping"]
    )
    assert result.exit_code == cli.EXIT_AUTH_ERROR


def test_generic_error_exits_1(
    tmp_path: Path,
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
) -> None:
    """An unclassified exception still exits 1 (backward-compatible default)."""
    _setup_cli_mocks(
        monkeypatch,
        tmp_path,
        chat_raises=RuntimeError("unexpected internal failure"),
    )
    result = runner.invoke(
        cli.main, ["--non-interactive", "--name", "test-generic-err", "ping"]
    )
    assert result.exit_code == 1


def test_fatal_error_prints_resume_hint(
    tmp_path: Path,
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """After a crash the conversation is saved: tell the user how to resume it."""
    handlers: list = []
    monkeypatch.setattr(cli.atexit, "register", handlers.append)
    _setup_cli_mocks(monkeypatch, tmp_path, chat_raises=RuntimeError("boom"))
    result = runner.invoke(
        cli.main, ["--non-interactive", "--name", "test-crash-hint", "ping"]
    )
    assert result.exit_code != 0

    # the saved log is nonempty (the terminal error event), so the exit
    # handler registered by the CLI prints the resume command
    for handler in handlers:
        handler()
    assert "gptme --name test-crash-hint" in capsys.readouterr().out


def test_lock_refusal_does_not_append_to_conversation_log(
    tmp_path: Path,
    tmp_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: CliRunner,
) -> None:
    """A lock-refused non-interactive run must exit 1 and leave conversation.jsonl untouched."""
    logdir = cli.get_logs_dir() / "locked-unit-conv"
    logdir.mkdir(parents=True, exist_ok=True)
    log_file = logdir / "conversation.jsonl"
    original_content = '{"role":"user","content":"active session"}\n'
    log_file.write_text(original_content)

    # Use a PID containing "403" to also guard against exit-code misclassification.
    _setup_cli_mocks(
        monkeypatch,
        tmp_path,
        chat_raises=RuntimeError(
            f"Another gptme instance (PID 14032) is using {logdir}"
        ),
    )
    result = runner.invoke(
        cli.main, ["--non-interactive", "--name", "locked-unit-conv", "ping"]
    )

    assert result.exit_code == 1
    assert log_file.read_text() == original_content


@pytest.mark.slow
def test_lock_refusal_with_live_holder_leaves_conversation_log_untouched(
    tmp_path: Path,
) -> None:
    """Real subprocess lock refusal must not write to the holder's conversation.jsonl."""
    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    env = os.environ.copy()
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("GPTME_LOGS_HOME", None)
    env["XDG_DATA_HOME"] = str(data_dir)
    env["XDG_STATE_HOME"] = str(state_dir)
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    env["HOME"] = str(tmp_path)
    env["OPENAI_BASE_URL"] = "http://127.0.0.1:1/v1"
    env["OPENAI_API_KEY"] = "dummy"

    logdir = data_dir / "gptme" / "logs" / "locked-live-conv"
    logdir.mkdir(parents=True, exist_ok=True)
    log_file = logdir / "conversation.jsonl"
    original_content = json.dumps({"role": "user", "content": "active session"}) + "\n"
    log_file.write_text(original_content)

    holder_code = (
        "import sys; "
        "from pathlib import Path; "
        "from gptme.logmanager import LogManager; "
        "m = LogManager(logdir=Path(sys.argv[1]), lock=True); "
        "print('LOCKED', flush=True); "
        "sys.stdin.readline(); "
        "m._release_lock()"
    )
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(logdir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        ready = _read_line_with_timeout(holder)
        if ready != "LOCKED":
            holder.kill()
            _, stderr = holder.communicate(timeout=5)
            pytest.fail(f"Lock holder failed to start ({ready!r}): {stderr}")

        # Direct call to _write_terminal_error_to_log must also respect the live lock.
        cli._write_terminal_error_to_log(logdir, "generic", 1, "should not be written")
        assert log_file.read_text() == original_content

        # Full non-interactive CLI run refused on the lock.
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "gptme",
                "--non-interactive",
                "--name",
                "locked-live-conv",
                "-m",
                "local/test",
                "ping",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=30,
        )
        assert proc.returncode == 1, proc.stderr
        assert "Another gptme instance" in proc.stderr
        assert log_file.read_text() == original_content
    finally:
        _stop_child(holder)


def _refused(model: str, text: str, status: int = 404) -> Exception:
    """The error ``reply()`` raises when the provider refuses ``model``."""
    import requests

    from gptme.llm.credential_errors import tag_provider

    response = requests.Response()
    response.status_code = status
    error = requests.HTTPError(text, response=response)
    error._gptme_from_llm_reply = True  # type: ignore[attr-defined]
    tag_provider(error, model)
    return error


@pytest.fixture
def saved_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A config.toml with openai/gpt-4o-mini as its saved default model."""
    import gptme.config as config_mod
    import gptme.config.user as user_mod

    config_file = tmp_path / "config.toml"
    config_file.write_text('[env]\nMODEL = "openai/gpt-4o-mini"\n')
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("GPTME_MODEL", raising=False)
    monkeypatch.setattr(user_mod, "config_path", str(config_file))
    monkeypatch.setattr(config_mod, "config_path", str(config_file))
    config = config_mod.Config(user=config_mod.load_user_config(str(config_file)))
    monkeypatch.setattr(config_mod, "get_config", lambda: config)
    return config_file


def test_retired_model_says_what_to_do(saved_model: Path) -> None:
    from gptme.llm.credential_errors import describe_provider_failure
    from gptme.llm.models import get_recommended_model

    text = "The model `gpt-4o-mini` does not exist"
    message = describe_provider_failure(_refused("openai/gpt-4o-mini", text))
    # The web UI shows only the first line at the prompt.
    assert f"openai/{get_recommended_model('openai')}" in message.splitlines()[0]
    assert text in message
    assert str(saved_model) in message

    # Not the saved model, so the config file is not where to change it.
    message = describe_provider_failure(
        _refused("openai/gpt-4o", "The model `gpt-4o` does not exist")
    )
    assert "retired gpt-4o," in message
    assert str(saved_model) not in message


def test_retired_model_with_a_config_broken_since_the_start(saved_model: Path) -> None:
    """The open chat and the server report the refusal, not the config file."""
    from gptme.config import get_config
    from gptme.llm.credential_errors import describe_provider_failure

    text = "The model `gpt-4o-mini` does not exist"
    get_config()  # loaded while the file was fine
    saved_model.write_text("[models\n", encoding="utf-8")
    message = describe_provider_failure(_refused("openai/gpt-4o-mini", text))
    assert "retired gpt-4o-mini," in message
    assert text in message


@pytest.mark.parametrize(
    ("status", "text"),
    [
        (400, "Bad request from key {key}: messages is empty"),
        (500, "Internal error ({key})"),
        (404, "The model `gpt-4o-mini` does not exist for {key}"),
        (500, "requires more system memory than is available, key {key}"),
    ],
)
def test_provider_text_is_shown_without_the_key(
    saved_model: Path, status: int, text: str
) -> None:
    """A server can repeat the key in any error, not only when it refuses it."""
    from gptme.llm.credential_errors import describe_provider_failure
    from gptme.llm.sent_keys import SENT_KEYS_ATTR

    key = "sk-test-0123456789abcdef"
    error = _refused("openai/gpt-4o-mini", text.format(key=key), status)
    setattr(error, SENT_KEYS_ATTR, [key])
    message = describe_provider_failure(error)
    assert key not in message
    assert text.format(key="[REDACTED]") in message


@pytest.mark.parametrize("status", [400, 401, 404, 500])
@pytest.mark.parametrize("key", ["x", "ab", "abc"])
@pytest.mark.parametrize(
    "text",
    [
        "key%3D{key}",
        "token={key}suffix",
        "gpt-4o-mini requires more system memory than is available: key%3D{key}",
    ],
)
def test_short_sent_credentials_are_removed_from_provider_errors(
    saved_model: Path, status: int, key: str, text: str
) -> None:
    from gptme.llm.credential_errors import describe_provider_failure
    from gptme.llm.sent_keys import SENT_KEYS_ATTR

    error = _refused("openai/gpt-4o-mini", text.format(key=key), status)
    setattr(error, SENT_KEYS_ATTR, [key])
    message = describe_provider_failure(error)
    assert text.format(key=key) not in message
    assert text.format(key="[REDACTED]").replace(key, "[REDACTED]") in message


@pytest.mark.parametrize(
    ("text", "key", "shown"),
    [
        # Configured credentials are hidden even inside ordinary words.
        ("context exceeded", "x", "conte[REDACTED]t e[REDACTED]ceeded"),
        ("bad key: x.", "x", "bad key: [REDACTED]."),
        ("key%3Dabc", "abc", "key%3D[REDACTED]"),
        # Key length does not establish whether it is a password.
        ("invalid key_hunter2", "hunter2", "invalid key_[REDACTED]"),
        ("key%3Dletmein", "letmein", "key%3D[REDACTED]"),
        (repr("key:\n123456"), "123456", repr("key:\n[REDACTED]")),
    ],
)
def test_keys_are_removed_regardless_of_length(text: str, key: str, shown: str) -> None:
    from gptme.llm.credential_errors import redact_keys

    assert redact_keys(text, [key]) == shown


@pytest.mark.parametrize("verbose", [False, True])
def test_fatal_error_log_names_another_model(
    saved_model: Path, caplog: pytest.LogCaptureFixture, verbose: bool
) -> None:
    """The advice reaches the user, whatever else is logged with it."""
    from gptme.cli.fatal_error import _log_fatal_error

    error = _refused("openai/gpt-4o-mini", "The model `gpt-4o-mini` does not exist")
    _log_fatal_error(error, verbose=verbose)
    assert "may have retired gpt-4o-mini" in caplog.text


@pytest.mark.parametrize("suffix", ["", ":high"])
def test_model_the_chatgpt_login_refuses(saved_model: Path, suffix: str) -> None:
    """ChatGPT's backend answers 400, not 404."""
    from gptme.llm.credential_errors import describe_provider_failure
    from gptme.llm.models import get_recommended_model

    text = (
        'Codex API error 400: {"detail":"The \'gpt-5.4\' model is not supported '
        'when using Codex with a ChatGPT account."}'
    )
    error = _refused(f"openai-subscription/gpt-5.4{suffix}", text, 400)
    first = describe_provider_failure(error).splitlines()[0]
    assert "retired gpt-5.4," in first
    recommended = get_recommended_model("openai-subscription")
    assert f"openai-subscription/{recommended}" in first


def test_default_model_the_chatgpt_login_refuses(saved_model: Path) -> None:
    """The advice must not name the model that was just refused."""
    from gptme.llm.credential_errors import describe_missing_model
    from gptme.llm.models import get_recommended_model

    name = get_recommended_model("openai-subscription")
    text = (
        f"The '{name}' model is not supported when using Codex with a ChatGPT account"
    )
    message = describe_missing_model(_refused(f"openai-subscription/{name}", text, 400))
    assert message
    assert "such as openai-subscription/gpt-6-luna" in message


def test_retired_model_through_gptme_ai(saved_model: Path) -> None:
    """The backend gets, and names, the model without its prefix."""
    from gptme.llm.credential_errors import describe_missing_model

    message = describe_missing_model(
        _refused("gptme/anthropic/claude-old", "404: model: claude-old")
    )
    assert message
    assert "gptme may have retired anthropic/claude-old," in message


@pytest.mark.parametrize("provider", ["local", "my-own-server"])
def test_own_server_without_the_model(saved_model: Path, provider: str) -> None:
    from gptme.llm.credential_errors import describe_provider_failure

    text = 'model "llama3" not found, try pulling it first'
    assert describe_provider_failure(_refused(f"{provider}/llama3", text)) == text


def test_retired_model_with_a_pinned_host(saved_model: Path) -> None:
    from gptme.llm.credential_errors import describe_missing_model

    message = describe_missing_model(
        _refused("openrouter/z-ai/glm-5@z-ai", "No endpoints found for z-ai/glm-5.")
    )
    assert message
    assert "retired z-ai/glm-5," in message


@pytest.mark.parametrize(
    ("used", "missing"),
    [
        ("gpt-4o", "gpt-4o-mini"),
        ("gpt-5", "gpt-5.6-sol"),
        ("glm-5", "glm-5:free"),
        ("4o-mini", "gpt-4o-mini"),
    ],
)
def test_missing_model_with_a_longer_name(
    saved_model: Path, used: str, missing: str
) -> None:
    """A 404 for a sibling, such as the summary model, is not about this one."""
    from gptme.llm.credential_errors import describe_missing_model

    error = _refused(f"openai/{used}", f"The model `{missing}` does not exist")
    assert describe_missing_model(error) is None


def test_other_errors_get_no_model_advice(saved_model: Path) -> None:
    from gptme.llm.credential_errors import describe_missing_model

    model = "openai/gpt-4o-mini"
    assert describe_missing_model(_refused(model, "404 page not found")) is None
    assert describe_missing_model(_refused(model, "gpt-4o-mini: bad", 400)) is None
    # A tool's own error is not tagged with a model.
    assert describe_missing_model(ValueError("404: gpt-4o-mini")) is None


@pytest.mark.parametrize("name", ["ALL_PROXY", "https_proxy"])
def test_socks_proxy_error_names_the_variable(monkeypatch, name):
    """GNOME sets socks://, and httpx's error did not say where it came from."""
    for proxy_var in ("all_proxy", "http_proxy", "https_proxy"):
        monkeypatch.delenv(proxy_var, raising=False)
        monkeypatch.delenv(proxy_var.upper(), raising=False)
    monkeypatch.setenv(name, "socks://user:hunter2@127.0.0.1:1080")

    message = cli._format_fatal_error(
        ValueError("Unknown scheme for proxy URL URL('socks://127.0.0.1:1080')")
    )

    assert message == (
        f"Unsupported proxy scheme socks:// in {name}. Use socks5:// instead."
    )
