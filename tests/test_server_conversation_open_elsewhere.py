"""The server must not answer a conversation that a terminal has open.

Steps and tools load the log with ``lock=False``. Without a check, server and
terminal both answer an unanswered turn, and both can run its tool call.
"""

import gc
import os
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.logmanager import LogManager
from gptme.logmanager.locking import held_by_another_process
from gptme.message import Message
from gptme.server.session_models import SessionManager, ToolExecution
from gptme.tools import ToolUse

_OWN = (
    "import sys; from pathlib import Path; from gptme.logmanager import LogManager; "
    "manager = LogManager.load(Path(sys.argv[1]), create=True); "
    "print('open', flush=True); sys.stdin.read()"
)
_PROBE = (
    "import sys; from pathlib import Path; "
    "from gptme.logmanager.locking import unowned_conversation\n"
    "with unowned_conversation(Path(sys.argv[1])):\n"
    "    print('open', flush=True); sys.stdin.read()"
)


@contextmanager
def other_process(logdir: Path, code: str = _OWN) -> Iterator[None]:
    """Run ``code`` on the conversation in a second process, as a terminal does."""
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(logdir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "open"
        yield
    finally:
        process.communicate("")


@pytest.fixture
def conversation(client, tmp_path, monkeypatch) -> Iterator[tuple[str, Path, str]]:
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    url = "/api/v2/conversations/shared"
    response = client.put(url, json={"prompt": "test"})
    assert response.status_code == 200
    session_id = response.get_json()["session_id"]
    content = "```shell\necho hi\n```"
    response = client.post(url, json={"role": "assistant", "content": content})
    assert response.status_code == 200
    yield url, tmp_path / "shared", session_id
    SessionManager.remove_session(session_id)


@pytest.mark.parametrize("action", ["step", "rerun", "confirm", "edit", "auto", "skip"])
def test_refuses_while_open_in_a_terminal(client, conversation, action) -> None:
    url, logdir, session_id = conversation
    session = SessionManager.get_session(session_id)
    assert session is not None
    tool = ToolExecution(tool_id="t", tooluse=ToolUse("shell", [], "echo hi"))
    if action not in ("step", "rerun"):
        session.pending_tools["t"] = tool
    pending = dict(session.pending_tools)
    log = (logdir / "conversation.jsonl").read_bytes()
    path = action if action in ("step", "rerun") else "tool/confirm"
    body = {
        "session_id": session_id,
        "tool_id": "t",
        "action": action,
        "content": "echo edited",
        "model": "local/test",
    }

    module = "gptme.server.api_v2_sessions"
    with (
        patch(f"{module}.start_tool_execution") as execute,
        patch(f"{module}._start_step_thread", return_value=True) as generate,
    ):
        with other_process(logdir):
            response = client.post(f"{url}/{path}", json=body)
        assert response.status_code == 409, response.get_json()
        assert "open in another gptme process" in response.get_json()["error"]
        execute.assert_not_called()
        generate.assert_not_called()
        assert session.pending_tools == pending
        assert not session.handled_tools
        assert not session.generating
        assert (logdir / "conversation.jsonl").read_bytes() == log

        # The terminal is closed: the same request goes through.
        if action == "step":
            # No worker runs behind the mock, so don't wait for its first token.
            generate.side_effect = lambda **kwargs: SessionManager.add_event(
                "shared", {"type": "generation_progress", "token": "x"}
            )
        response = client.post(f"{url}/{path}", json=body)
        assert response.status_code == 200, response.get_json()


@pytest.mark.parametrize("wake", ["watch", "shell"])
def test_wake_waits_while_open_in_a_terminal(conversation, monkeypatch, wake) -> None:
    import gptme.server.session_models as models

    _, logdir, session_id = conversation
    monkeypatch.setattr(models, "_resolve_watch_wake_model", lambda _: "local/test")
    log = (logdir / "conversation.jsonl").read_bytes()
    message = Message("system", "job finished")

    def request() -> bool:
        if wake == "watch":
            return SessionManager.request_watch_wake("shared", message)
        return SessionManager.request_shell_wake(
            "shared", message, branch="main", session_id=session_id
        )

    with patch("gptme.server.session_step._start_step_thread") as generate:
        with other_process(logdir):
            assert request() is False
        generate.assert_not_called()
        assert (logdir / "conversation.jsonl").read_bytes() == log
        assert request() is True
        generate.assert_called_once()


def test_deferred_wake_arrives_once_the_terminal_is_closed(
    conversation, monkeypatch
) -> None:
    import gptme.server.session_models as models
    from gptme.server.session_step import _run_peer_wake_check
    from gptme.tools.watch import requeue_watch_event

    _, logdir, _ = conversation
    monkeypatch.setattr(models, "_resolve_watch_wake_model", lambda _: "local/test")
    requeue_watch_event(logdir.resolve(), "w1", "build finished")
    with patch("gptme.server.session_step._start_step_thread") as generate:
        with other_process(logdir):
            SessionManager.retry_deferred_watch_wakes("shared")
            for _ in range(SessionManager._REPAIRED_WAKE_MAX_POLLS + 1):
                _run_peer_wake_check()
            generate.assert_not_called()
        _run_peer_wake_check()
        generate.assert_called_once()
    assert "build finished" in (logdir / "conversation.jsonl").read_text()


def test_own_lock_and_short_probes_are_not_another_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logdir = tmp_path / "conversation"
    assert not held_by_another_process(logdir)

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    manager = LogManager(logdir=logdir)
    try:
        assert not held_by_another_process(logdir)
        # The probe must not have released or replaced our lock.
        assert (logdir / ".lock").read_text() == str(os.getpid())
    finally:
        manager._release_lock()
    assert not held_by_another_process(logdir)

    if os.name != "nt":
        # `gptme-util chats clean` holds the lock for a moment while it looks.
        with other_process(logdir, _PROBE):
            assert not held_by_another_process(logdir)
        (logdir / ".lock").write_text("")  # touched, but no owner yet
        with other_process(logdir, _PROBE):
            assert not held_by_another_process(logdir)

    with other_process(logdir):
        assert held_by_another_process(logdir)
    assert not held_by_another_process(logdir)


def _can_open(logdir: Path) -> bool:
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    process = subprocess.run(
        [sys.executable, "-c", _OWN, str(logdir)],
        input="",
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert process.returncode == 0 or "Another gptme instance" in process.stderr
    return process.returncode == 0


@pytest.mark.parametrize("content", ["hello", "/tokens"], ids=["message", "command"])
def test_terminal_can_open_after_a_web_message(
    client, conversation, monkeypatch, content
) -> None:
    url, logdir, _ = conversation
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    response = client.post(url, json={"role": "user", "content": content})
    assert response.status_code == 200
    assert _can_open(logdir)


def test_terminal_is_refused_only_while_the_server_works(
    client, conversation, monkeypatch
) -> None:
    url, logdir, session_id = conversation
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    working, finish = threading.Event(), threading.Event()

    def step(**kwargs) -> None:
        SessionManager.add_event("shared", {"type": "generation_progress"})
        working.set()
        assert finish.wait(30)

    with patch("gptme.server.session_step.step", side_effect=step):
        body = {"session_id": session_id, "model": "local/test"}
        try:
            assert client.post(f"{url}/step", json=body).status_code == 200
            assert working.wait(10)
            assert not _can_open(logdir)
        finally:
            finish.set()
        deadline = time.monotonic() + 10
        while not (opened := _can_open(logdir)) and time.monotonic() < deadline:
            time.sleep(0.05)
    assert opened


def test_step_dispatch_is_refused_when_a_terminal_opens_after_admission(
    conversation, monkeypatch
) -> None:
    """The terminal wins the lock after admission: no worker, no stuck reservation."""
    from gptme.server import session_step

    _, logdir, session_id = conversation
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    session = SessionManager.get_session(session_id)
    assert session is not None
    with (
        other_process(logdir),
        patch("gptme.server.session_step.threading.Thread") as thread,
        pytest.raises(RuntimeError, match="opened elsewhere"),
    ):
        session_step._start_step_thread(
            "shared", session, "local/test", logdir, stream=False
        )
    thread.assert_not_called()
    assert not session.generating
    assert session._writer_workers == 0


def test_refused_rerun_leaves_no_tools_waiting(
    client, conversation, monkeypatch
) -> None:
    """The terminal wins the lock after admission: the batch is taken back."""
    url, logdir, session_id = conversation
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setitem(client.application.config, "PROPAGATE_EXCEPTIONS", False)
    session = SessionManager.get_session(session_id)
    assert session is not None
    session.auto_confirm_count = 1
    body = {"session_id": session_id}
    with (
        other_process(logdir),
        patch("gptme.server.api_v2_common.held_by_another_process", return_value=False),
    ):
        assert client.post(f"{url}/rerun", json=body).status_code == 500
    assert not session.pending_tools
    assert not session.generating
    assert session.auto_confirm_count == 0

    # The terminal is closed: the same request goes through.
    with patch("gptme.server.api_v2_sessions.start_tool_execution") as execute:
        response = client.post(f"{url}/rerun", json=body)
    assert response.status_code == 200, response.get_json()
    execute.assert_called_once()


def test_refused_confirm_can_be_clicked_again(
    client, conversation, monkeypatch
) -> None:
    """The terminal wins the lock after admission: the approval is taken back."""
    url, logdir, session_id = conversation
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setitem(client.application.config, "PROPAGATE_EXCEPTIONS", False)
    session = SessionManager.get_session(session_id)
    assert session is not None
    tool = ToolExecution(tool_id="t", tooluse=ToolUse("shell", [], "echo hi"))
    session.pending_tools["t"] = tool
    body = {"session_id": session_id, "tool_id": "t", "action": "confirm"}
    with (
        other_process(logdir),
        patch("gptme.server.api_v2_common.held_by_another_process", return_value=False),
    ):
        assert client.post(f"{url}/tool/confirm", json=body).status_code == 500
    assert session.pending_tools == {"t": tool}
    assert not session.handled_tools
    assert not session._executing_tools

    with patch("gptme.server.api_v2_sessions.start_tool_execution") as execute:
        response = client.post(f"{url}/tool/confirm", json=body)
    assert response.get_json()["message"] == "Tool confirmed"
    execute.assert_called_once()


@pytest.mark.parametrize(
    ("auto", "left"),
    [((True, True), []), ((True, False), ["b"]), ((False, False), ["a", "b"])],
)
def test_failed_dispatch_takes_back_only_auto_confirmed_tools(
    conversation, auto, left
) -> None:
    """A tool that is up to the user stays, so that they can still approve it."""
    from gptme.config import ChatConfig
    from gptme.server import session_step
    from gptme.server.approval_policy import SOURCE_TURN

    _, logdir, session_id = conversation
    session = SessionManager.get_session(session_id)
    assert session is not None
    for tool_id, auto_confirm in zip(("a", "b"), auto, strict=True):
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("shell", [], "echo hi"),
            auto_confirm=auto_confirm,
            approval_source=SOURCE_TURN if auto_confirm else None,
            step_seq=session.step_seq,
        )
    with (
        patch(
            "gptme.server.session_step.threading.Thread",
            side_effect=RuntimeError("can't start new thread"),
        ),
        patch("gptme.server.session_step.save_pending_approvals") as save,
        pytest.raises(RuntimeError, match="start new thread"),
    ):
        session_step.start_tool_execution(
            "shared", session, "a", None, "local/test", ChatConfig(workspace=logdir)
        )
    assert list(session.pending_tools) == left
    # What was taken back must not return as a waiting approval after a restart.
    if len(left) < 2:
        save.assert_called_with("shared")
    assert not session._executing_tools
    # A grant that was never used up must not appear: it would let a later tool
    # run without approval.
    assert session.auto_confirm_count == 0


def test_unlocking_at_exit_does_not_keep_managers_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with LogManager.preserve_current():
        manager = weakref.ref(LogManager(logdir=tmp_path / "conversation"))
    gc.collect()
    assert manager() is None
