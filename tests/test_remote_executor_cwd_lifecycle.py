"""Caller-level regressions for remote cwd handoff and server teardown."""

import contextvars
import threading
from pathlib import Path

import pytest

from gptme.tools.remote_executor import RemoteExecutor
from gptme.tools.shell import execute_shell_impl
from gptme.util.workspace import (
    current_workspace,
    get_sandbox_root,
    start_workspace_context,
)

pytestmark = pytest.mark.slow
# Reuse the real subprocess daemon, not a fake RemoteExecutor.
pytest_plugins = ["test_remote_executor"]


@pytest.mark.parametrize("remote", [False, True], ids=["local", "remote"])
def test_remote_cd_reaches_file_and_python_tools(
    executor: tuple[RemoteExecutor, Path], monkeypatch: pytest.MonkeyPatch, remote: bool
) -> None:
    pytest.importorskip("ipykernel")
    from gptme.tools.python import execute_python
    from gptme.tools.python_kernel import reset_backend
    from gptme.tools.read import execute_read
    from gptme.tools.remote_executor import ENV_VAR
    from gptme.tools.shell import get_shell

    client, ws = executor
    sub = ws / "sub"
    sub.mkdir()
    (sub / "report.txt").write_text("remote-directory-report")
    if remote:
        monkeypatch.setenv(ENV_VAR, f"unix://{client.socket_path}")
    else:
        monkeypatch.delenv(ENV_VAR, raising=False)

    def run() -> None:
        start_workspace_context(ws, ws)
        list(execute_shell_impl("cd sub", None, 30))
        assert current_workspace() == sub
        assert get_sandbox_root() == ws
        messages = list(execute_read(None, [], {"path": "report.txt"}))
        assert any("remote-directory-report" in m.content for m in messages)
        try:
            messages = list(
                execute_python("from pathlib import Path; print(Path.cwd())", [], {})
            )
            assert any(str(sub) in m.content for m in messages)
        finally:
            if not remote:
                reset_backend()
                get_shell().close()

    contextvars.Context().run(run)


def test_remote_cd_is_published_for_the_next_server_worker(
    executor: tuple[RemoteExecutor, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.server import session_cwd
    from gptme.server.session_models import SessionManager
    from gptme.tools import shell_background
    from gptme.tools.remote_executor import ENV_VAR

    client, ws = executor
    sub = ws / "sub"
    sub.mkdir()
    conversation = "remote-cwd-worker-handoff"
    monkeypatch.setenv(ENV_VAR, f"unix://{client.socket_path}")
    monkeypatch.setattr(
        shell_background, "_current_conversation_id", lambda: conversation
    )
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])
    session = SessionManager.create_session(conversation)

    def first_worker() -> None:
        snapshot = session_cwd.start_cwd(conversation, "main", ws)
        list(execute_shell_impl("cd sub", None, 30))
        session_cwd.publish_cwd(
            conversation, "main", session, session.step_seq, snapshot, "cd"
        )

    def second_worker() -> None:
        session_cwd.start_cwd(conversation, "main", ws)
        assert current_workspace() == sub
        assert get_sandbox_root() == ws

    try:
        contextvars.Context().run(first_worker)
        contextvars.Context().run(second_worker)
    finally:
        SessionManager.remove_session(session.id)


def test_remote_state_release_blocks_only_its_own_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.server.session_models import SessionManager
    from gptme.tools import remote_executor

    conversation = "remote-cleanup-reconnect"
    other = "remote-cleanup-bystander"
    closing = threading.Event()
    allow_close = threading.Event()
    stepped = threading.Event()
    other_created = threading.Event()
    errors: list[BaseException] = []
    monkeypatch.setattr("gptme.server.session_models.trigger_hook", lambda *a, **kw: [])

    def release(session: str) -> None:
        assert session == conversation
        closing.set()
        assert allow_close.wait(5)

    monkeypatch.setattr(remote_executor, "release_remote_session", release)
    old = SessionManager.create_session(conversation)

    def remove() -> None:
        try:
            SessionManager.remove_session(old.id)
        except BaseException as exc:
            errors.append(exc)

    def step_after_reconnect() -> None:
        # A reconnect's steps take the conversation lock, like api_v2_sessions.
        SessionManager.create_session(conversation)
        with SessionManager.conversation_lock(conversation):
            stepped.set()

    def bystander() -> None:
        SessionManager.create_session(other)
        other_created.set()

    cleanup = threading.Thread(target=remove)
    replacement = threading.Thread(target=step_after_reconnect)
    unrelated = threading.Thread(target=bystander)
    cleanup.start()
    try:
        assert closing.wait(5)
        replacement.start()
        unrelated.start()
        # A hung executor must not stall SessionManager for other conversations.
        assert other_created.wait(2), "close_session held the process-wide lock"
        assert not stepped.wait(0.3), "a reconnect step overtook close_session"
    finally:
        allow_close.set()
        cleanup.join(5)
        for thread in (replacement, unrelated):
            if thread.ident is not None:
                thread.join(5)
        monkeypatch.setattr(
            remote_executor, "release_remote_session", lambda session: None
        )
        for name in (conversation, other):
            for session in SessionManager.get_sessions_for_conversation(name):
                SessionManager.remove_session(session.id)
    assert not cleanup.is_alive() and not replacement.is_alive()
    assert errors == []
    assert stepped.is_set()
