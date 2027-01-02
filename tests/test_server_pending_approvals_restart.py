"""An approval waiting when the server restarts comes back, and never runs by itself.

Approvals used to live only in ``ConversationSession.pending_tools``, so a
restart dropped the card without a word.
"""

import json
import os
import threading
import time
import uuid
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from test_server_conversation_open_elsewhere import other_process

from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server.approval_policy import save_approval_policy
from gptme.server.session_models import SessionManager
from gptme.tools import ToolUse

# The server ends a markdown reply at its first tool; native replies hold a batch.
MARKDOWN = "One command:\n\n```shell\necho a\n```\n"
NATIVE = (
    '@shell(call_a): {"command": "echo a"}\n\n@shell(call_b): {"command": "echo b"}'
)


def _waiting(client, reply: str = NATIVE, tool_format: str = "tool"):
    """Run one step whose reply asks for tools; return the conversation id."""
    from gptme.server.session_step import step

    conversation_id = f"restart-approval-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    config = ChatConfig.load_or_create(manager.logdir, ChatConfig())
    config.tool_format = tool_format  # type: ignore[assignment]
    config.save()
    manager.append(Message("user", "run both"))
    session.generating = True
    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch(
            "gptme.server.session_step._chat_complete",
            side_effect=lambda *a, **k: (reply, None),
        ),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
        patch("gptme.server.session_step.assess_tool_risk", return_value=None),
    ):
        step(
            conversation_id,
            session,
            "anthropic/claude-sonnet-4-5",
            manager.workspace,
            stream=False,
        )
    assert session.pending_tools, session.last_error
    return conversation_id


def _restart(conversation_id: str) -> None:
    """Drop every in-memory trace of the conversation, as a process exit does."""
    with SessionManager._lock:
        for session_id in SessionManager._conversation_sessions.pop(
            conversation_id, set()
        ):
            SessionManager._sessions.pop(session_id, None)
        SessionManager._conversation_locks.pop(conversation_id, None)


def _connect(client, conversation_id: str) -> dict:
    """Open the event stream and return its `connected` snapshot."""
    response = client.get(f"/api/v2/conversations/{conversation_id}/events")
    assert response.status_code == 200
    try:
        for chunk in response.response:
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            event = json.loads(text.removeprefix("data: "))
            if event["type"] == "connected":
                return event
    finally:
        response.close()
    raise AssertionError("no connected event")


def _run(client, conversation_id: str, connected: dict, tool_id: str, action="confirm"):
    """Answer one tool; return (response, commands that ran)."""
    ran: list[str] = []
    threads: list[threading.Thread] = []

    def execute(self, *args, **kwargs):
        ran.append((self.kwargs or {}).get("command") or self.content)
        yield Message("system", "ran", call_id=self.call_id)

    from gptme.server import session_step

    def start(*args, **kwargs):
        thread = session_step.start_tool_execution(*args, **kwargs)
        threads.append(thread)
        return thread

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.api_v2_sessions.start_tool_execution", side_effect=start),
        patch("gptme.server.session_step._start_step_thread"),
        patch.object(ToolUse, "execute", execute),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/tool/confirm",
            json={
                "session_id": connected["session_id"],
                "tool_id": tool_id,
                "action": action,
            },
        )
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()
    return response, ran


@pytest.mark.parametrize(
    ("reply", "tool_format", "count"), [(MARKDOWN, "markdown", 1), (NATIVE, "tool", 2)]
)
def test_waiting_approvals_return_after_restart(client, reply, tool_format, count):
    conversation_id = _waiting(client, reply, tool_format)
    before = _connect(client, conversation_id)["pending_tools"]
    assert len(before) == count
    assert all("confirmation_header" not in t["tooluse"] for t in before)

    _restart(conversation_id)
    after = _connect(client, conversation_id)["pending_tools"]

    assert [t["tool_id"] for t in after] == [t["tool_id"] for t in before]
    for old, new in zip(before, after):
        header = new["tooluse"].pop("confirmation_header")
        assert header.startswith("Not run")
        assert new["tooluse"] == old["tooluse"]
        assert new["auto_confirm"] is False
    # The step ran with streaming off, and so will its continuation.
    (session,) = SessionManager.get_sessions_for_conversation(conversation_id)
    assert [t.stream for t in session.pending_tools.values()] == [False] * count
    # A second viewer sees the same cards, not copies.
    again = _connect(client, conversation_id)["pending_tools"]
    assert [t["tool_id"] for t in again] == [t["tool_id"] for t in before]


def test_the_warning_returns_with_the_approval(client, monkeypatch, tmp_path):
    """Without it, a restored card for a secret looks like a harmless one."""
    monkeypatch.delenv("GPTME_GUARDRAILS", raising=False)
    monkeypatch.delenv("HOOK_ALLOWLIST", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    conversation_id = _waiting(client, NATIVE.replace("echo a", "cat ~/.ssh/id_rsa"))

    def warnings() -> list[str | None]:
        pending = _connect(client, conversation_id)["pending_tools"]
        return [t["tooluse"].get("guardrail_warning") for t in pending]

    before = warnings()
    assert "id_rsa" in (before[0] or "")
    assert before[1] is None
    _restart(conversation_id)
    assert warnings() == before


def test_a_restored_save_shows_what_it_changes_now(client):
    """The file can have changed while the call waited, so the old diff won't do."""
    from gptme.server import session_cwd

    call = '@save(call_a): {"path": "notes.txt", "content": "new\\n"}'
    conversation_id = _waiting(client, call)
    notes = LogManager.load(conversation_id, lock=False).workspace / "notes.txt"

    def diff() -> str | None:
        (pending,) = _connect(client, conversation_id)["pending_tools"]
        return pending["tooluse"].get("diff")

    assert diff() is None  # a new file
    for old in ("old", "older"):
        notes.write_text(f"{old}\n")
        _restart(conversation_id)
        assert (diff() or "").splitlines() == [f"-{old}", "+new"]
        # The next round is a new process, which knows no directory either.
        session_cwd._states.pop((conversation_id, "main"), None)


def test_a_restored_save_follows_the_published_workspace(client, monkeypatch, tmp_path):
    """Where the next call starts is the published pair, not the recorded workspace."""
    call = '@save(call_a): {"path": "notes.txt", "content": "new\\n"}'
    conversation_id = _waiting(client, call)
    moved = tmp_path / "moved"
    moved.mkdir()
    (moved / "notes.txt").write_text("moved\n")
    monkeypatch.setattr(
        "gptme.server.pending_approvals.published_cwd",
        lambda conversation, branch: (moved, moved),
    )
    _restart(conversation_id)
    (pending,) = _connect(client, conversation_id)["pending_tools"]
    assert pending["tooluse"]["diff"].splitlines() == ["-moved", "+new"]


@pytest.mark.parametrize("dropped", [False, True])
def test_a_warning_found_later_returns_too(client, monkeypatch, dropped):
    """The check runs again once the calls wait: after a ``cd``, or for tmux on rerun."""
    from gptme.server import session_step

    conversation_id = _waiting(client)
    (session,) = SessionManager.get_sessions_for_conversation(conversation_id)

    def check(tooluse):
        if dropped and SessionManager.get_sessions_for_conversation(conversation_id):
            _restart(conversation_id)  # the idle chat leaves memory during the check
        return "Secret path"

    monkeypatch.setattr(session_step, "guardrail_warning", check)
    session_step.refresh_guardrail_warnings(conversation_id, session, "main")
    if not dropped:
        _restart(conversation_id)

    pending = _connect(client, conversation_id)["pending_tools"]
    warnings = [t["tooluse"].get("guardrail_warning") for t in pending]
    # A dropped session no longer owns the record, so its calls stay as saved.
    assert warnings == [None if dropped else "Secret path"] * 2


def test_restored_approval_needs_a_click_each_even_under_session_policy(client):
    """Neither the reconnect nor a sibling's approval may start a restored call."""
    conversation_id = _waiting(client)
    with SessionManager.conversation_lock(conversation_id):
        save_approval_policy(conversation_id, "session")
    _restart(conversation_id)
    connected = _connect(client, conversation_id)
    first, second = connected["pending_tools"]
    assert not first["auto_confirm"]
    assert not second["auto_confirm"]

    response, ran = _run(client, conversation_id, connected, first["tool_id"])
    assert response.status_code == 200, response.json
    assert ran == ["echo a"]
    # Clicking again does not run it again.
    response, ran = _run(client, conversation_id, connected, first["tool_id"])
    assert response.json["message"] == "Tool already handled"
    assert ran == []

    # A second restart returns only the call that has not started.
    _restart(conversation_id)
    connected = _connect(client, conversation_id)
    assert [t["tool_id"] for t in connected["pending_tools"]] == [second["tool_id"]]
    _, ran = _run(client, conversation_id, connected, second["tool_id"])
    assert ran == ["echo b"]
    _restart(conversation_id)
    assert _connect(client, conversation_id)["pending_tools"] == []


def test_second_restored_call_can_be_approved_while_the_first_runs(client):
    from gptme.server import session_step

    conversation_id = _waiting(client)
    _restart(conversation_id)
    tools = [t["tool_id"] for t in _connect(client, conversation_id)["pending_tools"]]
    first_runs, finish = threading.Event(), threading.Event()
    ran: list[str] = []
    threads: list[threading.Thread] = []

    def execute(self, *args, **kwargs):
        ran.append(self.kwargs["command"])
        if len(ran) == 1:
            first_runs.set()
            assert finish.wait(10)
        yield Message("system", "ran", call_id=self.call_id)

    def start(*args, **kwargs):
        threads.append(session_step.start_tool_execution(*args, **kwargs))
        return threads[-1]

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.api_v2_sessions.start_tool_execution", side_effect=start),
        patch("gptme.server.session_step._start_step_thread") as generate,
        patch.object(ToolUse, "execute", execute),
    ):
        for tool_id in tools:
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/tool/confirm",
                json={"tool_id": tool_id, "action": "confirm"},
            )
            assert response.json["message"] == "Tool confirmed"
            assert first_runs.wait(10)
        finish.set()
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()
    assert ran == ["echo a", "echo b"]
    generate.assert_called_once()
    assert _connect(client, conversation_id)["pending_tools"] == []


def test_call_killed_while_running_is_not_offered_as_not_run(client):
    """The record is dropped before the tool starts, so a crash cannot lie."""
    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    first, second = connected["pending_tools"]
    seen: list[list[str]] = []

    from gptme.server.pending_approvals import _record_path

    def execute(self, *args, **kwargs):
        record = json.loads(_record_path(conversation_id).read_text())
        seen.append([call["tool_id"] for call in record["calls"]])
        yield Message("system", "ran")

    owner = next(
        s
        for s in SessionManager.get_sessions_for_conversation(conversation_id)
        if s.pending_tools
    )
    from gptme.server.session_step import start_tool_execution

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step.assess_tool_risk", return_value=None),
        patch.object(ToolUse, "execute", execute),
    ):
        start_tool_execution(
            conversation_id,
            owner,
            first["tool_id"],
            None,
            "local/test",
            ChatConfig(),
        ).join(10)
    assert seen == [[second["tool_id"]]]


def test_call_does_not_start_while_the_record_still_lists_it(client):
    """Starting anyway could offer a call that ran as "not run" after a crash."""
    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    first = connected["pending_tools"][0]["tool_id"]
    with patch(
        "gptme.server.session_step.forget_pending_approval",
        side_effect=OSError("read-only state dir"),
    ):
        _, ran = _run(client, conversation_id, connected, first)
    assert ran == []
    assert first in [
        t["tool_id"] for t in _connect(client, conversation_id)["pending_tools"]
    ]
    _, ran = _run(client, conversation_id, connected, first)
    assert ran[0] == "echo a"  # the read-only sibling may follow by itself


def test_a_failed_record_update_keeps_the_waiting_siblings(client):
    """A full disk for the new record must not delete the old one that lists them all."""
    from gptme.server import pending_approvals

    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    first = connected["pending_tools"][0]["tool_id"]
    record = pending_approvals._record_path(conversation_id)
    assert record.exists()
    with patch(
        "gptme.server.pending_approvals.tempfile.mkstemp",
        side_effect=OSError(28, "No space left on device"),
    ):
        _, ran = _run(client, conversation_id, connected, first)
    assert ran == []  # the call stays pending, as when the record can't be updated
    assert record.exists()
    _restart(conversation_id)
    waiting = [t["tool_id"] for t in _connect(client, conversation_id)["pending_tools"]]
    assert first in waiting and len(waiting) == len(connected["pending_tools"])


@pytest.mark.parametrize("how", ["interrupt", "skip", "delete-session"])
def test_answered_approval_does_not_return(client, how):
    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    owner = next(
        s
        for s in SessionManager.get_sessions_for_conversation(conversation_id)
        if s.pending_tools
    )
    if how == "interrupt":
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": owner.id},
        )
        assert response.status_code == 200
    elif how == "delete-session":
        assert client.delete(f"/api/v2/sessions/{owner.id}").status_code == 200
    else:
        with patch(
            "gptme.server.api_v2_sessions._start_step_thread", return_value=True
        ):
            for tool in connected["pending_tools"]:
                response = client.post(
                    f"/api/v2/conversations/{conversation_id}/tool/confirm",
                    json={"tool_id": tool["tool_id"], "action": "skip"},
                )
                assert response.status_code == 200, response.json
    _restart(conversation_id)
    assert _connect(client, conversation_id)["pending_tools"] == []


@pytest.mark.parametrize("change", ["user", "assistant", "edited", "removed"])
def test_history_that_moved_on_drops_the_approval(client, change, caplog):
    """Another process may have continued or edited the log meanwhile."""
    conversation_id = _waiting(client)
    _restart(conversation_id)
    manager = LogManager.load(conversation_id, lock=False)
    messages = manager.log.messages
    if change in ("user", "assistant"):
        manager.append(Message(change, "later"))
    elif change == "edited":
        manager.edit([*messages[:-1], messages[-1].replace(content="nothing to run")])
    else:
        manager.edit(messages[:-1])
    assert _connect(client, conversation_id)["pending_tools"] == []
    # Dropped by the check, not by an error on the way.
    assert "Could not restore" not in caplog.text


def test_answered_native_call_is_not_offered_again(client):
    conversation_id = _waiting(client)
    _restart(conversation_id)
    LogManager.load(conversation_id, lock=False).append(
        Message("system", "a", call_id="call_a")
    )
    pending = _connect(client, conversation_id)["pending_tools"]
    assert [t["tooluse"]["kwargs"]["command"] for t in pending] == ["echo b"]


def _terminal(conversation_id: str, *messages: Message) -> None:
    """Leave the log and lock file as a terminal does that opened and closed it."""
    manager = LogManager.load(conversation_id, lock=False)
    for message in messages:
        manager.append(message)
    (manager.logdir / ".lock").write_text(str(os.getppid()))


def test_approval_the_terminal_dealt_with_while_the_server_was_down_is_not_offered(
    client,
):
    """A terminal may have answered one call between the restart and the viewer."""
    conversation_id = _waiting(client)
    _restart(conversation_id)
    _terminal(conversation_id, Message("system", "interrupted", call_id="call_a"))
    # The other call is untouched, also after the next restart.
    for _ in range(2):
        pending = _connect(client, conversation_id)["pending_tools"]
        assert [t["tooluse"]["kwargs"]["command"] for t in pending] == ["echo b"]
        _restart(conversation_id)


def test_a_terminal_that_went_on_leaves_no_card_after_a_restart(client):
    from gptme.server.pending_approvals import _record_path, has_saved_approvals

    conversation_id = _waiting(client)
    _restart(conversation_id)
    assert has_saved_approvals(conversation_id)
    _terminal(conversation_id, Message("user", "forget it"))
    # The task list asks before anybody opens the conversation: the record is still there
    assert _record_path(conversation_id).is_file()
    assert not has_saved_approvals(conversation_id)
    assert _connect(client, conversation_id)["pending_tools"] == []


@pytest.mark.parametrize("broken", ["{", '{"calls": [{}]}'])
def test_looking_at_a_broken_record_does_not_warn(client, caplog, broken):
    """The task list looks every few seconds; the restore warns, and only once."""
    from gptme.server.pending_approvals import _record_path, has_saved_approvals

    conversation_id = _waiting(client)
    _restart(conversation_id)
    _record_path(conversation_id).write_text(broken)
    caplog.clear()
    assert not has_saved_approvals(conversation_id)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert _connect(client, conversation_id)["pending_tools"] == []
    assert "Could not restore" in caplog.text


def test_a_terminal_that_only_looked_leaves_the_cards(client):
    conversation_id = _waiting(client)
    _restart(conversation_id)
    _terminal(conversation_id)
    assert len(_connect(client, conversation_id)["pending_tools"]) == 2


def test_a_command_typed_while_a_card_is_open_does_not_hide_it(client, monkeypatch):
    """Only the server writes to the log while a card waits, so Execute still runs."""
    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    first = connected["pending_tools"][0]["tool_id"]
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the log lock off
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "/tokens"},
    )
    assert response.status_code == 200, response.json
    response, ran = _run(client, conversation_id, connected, first)
    assert response.status_code == 200, response.json
    # A live batch runs together once one call is approved.
    assert ran[0] == "echo a"


def test_a_terminal_is_refused_while_a_call_waits_and_let_in_after(client, monkeypatch):
    """The server owns the conversation exactly as long as a card is open."""
    from gptme.dirs import get_logs_dir
    from gptme.server import pending_approvals
    from gptme.server.pending_approvals import save_pending_approvals

    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    logdir = get_logs_dir() / conversation_id
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the log lock off
    # The step ran with the lock off, so its hold is empty: take a real one.
    pending_approvals._holds.pop(conversation_id).close()
    with SessionManager.conversation_lock(conversation_id):
        save_pending_approvals(conversation_id)
    assert not _can_open(logdir)

    # The model's next reply would hold the conversation again; leave it out.
    with patch("gptme.server.api_v2_sessions._start_step_thread", return_value=True):
        for tool in connected["pending_tools"]:
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/tool/confirm",
                json={
                    "session_id": connected["session_id"],
                    "tool_id": tool["tool_id"],
                    "action": "skip",
                },
            )
            assert response.status_code == 200, response.json
    assert _can_open(logdir)


@pytest.mark.parametrize("answered", [True, False])
@pytest.mark.parametrize("action", ["confirm", "skip"])
def test_a_call_answered_in_a_terminal_is_not_run_again(
    client, monkeypatch, answered, action
):
    """The terminal had the conversation first, answered the calls and closed."""
    from gptme.dirs import get_logs_dir
    from gptme.server import pending_approvals

    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    tool_ids = [tool["tool_id"] for tool in connected["pending_tools"]]
    logdir = get_logs_dir() / conversation_id
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the log lock off
    pending_approvals._holds.pop(conversation_id).close()
    with other_process(logdir):
        with SessionManager.conversation_lock(conversation_id):
            pending_approvals.save_pending_approvals(conversation_id)
        assert conversation_id not in pending_approvals._holds
        response, ran = _run(client, conversation_id, connected, tool_ids[0])
        assert response.status_code == 409
        assert not ran
        if answered:
            manager = LogManager.load(conversation_id, lock=False)
            for call_id in ("call_a", "call_b"):
                manager.append(Message("system", "ran there", call_id=call_id))
            manager.append(Message("assistant", "Done."))
            manager.write()

    log = (logdir / "conversation.jsonl").read_bytes()
    for tool_id in tool_ids if answered else tool_ids[:1]:
        response, ran = _run(client, conversation_id, connected, tool_id, action)
        if answered:
            if tool_id == tool_ids[0]:
                assert response.status_code == 409
                assert "already answered" in response.json["error"]
            else:  # the first click removed both cards
                assert response.status_code == 404
            assert not ran
            assert (logdir / "conversation.jsonl").read_bytes() == log
        else:  # nobody answered it there, so the card still counts
            assert response.status_code == 200, response.json
            assert bool(ran) == (action == "confirm")
    if answered:
        assert not _connect(client, conversation_id)["pending_tools"]
        assert conversation_id not in pending_approvals._holds
        assert conversation_id not in pending_approvals._opened_elsewhere


def test_a_sibling_answered_in_a_terminal_does_not_run_along(client, monkeypatch):
    """Approving one call runs the batch, so its answered calls go first."""
    from gptme.dirs import get_logs_dir
    from gptme.server import pending_approvals

    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the log lock off
    pending_approvals._holds.pop(conversation_id).close()
    with other_process(get_logs_dir() / conversation_id):
        with SessionManager.conversation_lock(conversation_id):
            pending_approvals.save_pending_approvals(conversation_id)
        manager = LogManager.load(conversation_id, lock=False)
        manager.append(Message("system", "ran there", call_id="call_b"))
        manager.write()

    first = connected["pending_tools"][0]["tool_id"]
    with patch("gptme.server.api_v2_sessions._publish_tool_state") as publish:
        response, ran = _run(client, conversation_id, connected, first)
    assert response.status_code == 200, response.json
    assert ran == ["echo a"]
    publish.assert_called_with(conversation_id)


def test_the_log_is_read_only_once_the_terminal_is_gone(client, monkeypatch):
    """A terminal that is still open could write its result after the check."""
    from gptme.dirs import get_logs_dir
    from gptme.server import pending_approvals

    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the log lock off
    pending_approvals._holds.pop(conversation_id).close()
    held = []
    load = LogManager.load

    def spy(*args, **kwargs):
        held.append(conversation_id in pending_approvals._holds)
        return load(*args, **kwargs)

    tool_id = connected["pending_tools"][0]["tool_id"]
    with patch("gptme.server.pending_approvals.LogManager.load", side_effect=spy):
        with other_process(get_logs_dir() / conversation_id):
            with SessionManager.conversation_lock(conversation_id):
                pending_approvals.save_pending_approvals(conversation_id)
            response, ran = _run(client, conversation_id, connected, tool_id)
            assert response.status_code == 409
            assert "Close it there" in response.json["error"]
            assert not ran
            assert not held
        response, ran = _run(client, conversation_id, connected, tool_id)
    assert response.status_code == 200, response.json
    assert held[0]


@pytest.mark.parametrize("answered", [True, False])
def test_a_markdown_call_run_in_a_terminal_is_not_run_again(
    client, monkeypatch, answered
):
    """Its result carries no call ID, and the terminal closed before a new reply."""
    from gptme.dirs import get_logs_dir
    from gptme.server import pending_approvals

    conversation_id = _waiting(client, MARKDOWN, "markdown")
    connected = _connect(client, conversation_id)
    (tool,) = connected["pending_tools"]
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # it turns the log lock off
    pending_approvals._holds.pop(conversation_id).close()
    with other_process(get_logs_dir() / conversation_id):
        with SessionManager.conversation_lock(conversation_id):
            pending_approvals.save_pending_approvals(conversation_id)
        if answered:
            manager = LogManager.load(conversation_id, lock=False)
            manager.append(Message("system", "ran there"))
            manager.write()

    response, ran = _run(client, conversation_id, connected, tool["tool_id"])
    assert response.status_code == (409 if answered else 200), response.json
    assert len(ran) == (0 if answered else 1)


def test_the_last_waiting_call_keeps_the_hold_while_its_record_stays(client):
    """If the record can't be deleted the call still waits, so no terminal may answer it."""
    from gptme.server import pending_approvals

    conversation_id = _waiting(client)
    connected = _connect(client, conversation_id)
    first, last = (t["tool_id"] for t in connected["pending_tools"])
    owner = next(
        session
        for session in SessionManager.get_sessions_for_conversation(conversation_id)
        if session.pending_tools
    )
    with SessionManager.conversation_lock(conversation_id):
        del owner.pending_tools[first]
        pending_approvals.save_pending_approvals(conversation_id)
        with (
            patch.object(
                pending_approvals.Path, "unlink", side_effect=OSError(5, "io")
            ),
            pytest.raises(OSError, match="io"),
        ):
            pending_approvals.forget_pending_approval(conversation_id, last)
        assert conversation_id in pending_approvals._holds
        pending_approvals.forget_pending_approval(conversation_id, last)
        assert conversation_id not in pending_approvals._holds


def _can_open(logdir) -> bool:
    """Whether a second process (a terminal) may open the conversation."""
    import subprocess
    import sys

    code = (
        "import sys; from pathlib import Path; from gptme.logmanager import LogManager;"
        " LogManager.load(Path(sys.argv[1]), create=True)"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    process = subprocess.run(
        [sys.executable, "-c", code, str(logdir)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert process.returncode == 0 or "Another gptme instance" in process.stderr
    return process.returncode == 0


@pytest.mark.parametrize("restarted", [False, True])
def test_model_learns_that_a_restored_call_never_ran(client, restarted):
    """The card said "Not run", so the model must not hear "may have run"."""
    from gptme.server.pending_approvals import _discard_pending_approvals
    from gptme.server.session_step import _repair_dangling_calls

    conversation_id = _waiting(client)
    if restarted:
        _restart(conversation_id)
        _connect(client, conversation_id)
    LogManager.load(conversation_id, lock=False).append(Message("user", "go on"))
    with SessionManager.conversation_lock(conversation_id):
        assert _discard_pending_approvals(conversation_id)
        assert _repair_dangling_calls(conversation_id, "main")
    messages = LogManager.load(conversation_id, lock=False).log.messages
    results = [m.content for m in messages if m.call_id]
    assert len(results) == 2
    assert all(r.startswith("Not run:") is restarted for r in results)


def test_hook_message_saved_before_the_approval_keeps_it(client):
    """Hooks may append user context between the reply and its approvals."""
    conversation_id = _waiting(client)
    _restart(conversation_id)
    manager = LogManager.load(conversation_id, lock=False)
    reply = manager.log.messages[-1]
    manager.append(
        Message(
            "user",
            "hook context",
            timestamp=reply.timestamp + timedelta(microseconds=1),
        )
    )
    assert len(_connect(client, conversation_id)["pending_tools"]) == 2


@pytest.mark.parametrize(
    "content", ["not json", "[]", '{"calls": [{}]}', '{"calls": 1}']
)
def test_unreadable_record_restores_nothing(client, content):
    from gptme.server.pending_approvals import _record_path

    conversation_id = _waiting(client)
    _restart(conversation_id)
    _record_path(conversation_id).write_text(content)
    assert _connect(client, conversation_id)["pending_tools"] == []


@pytest.mark.parametrize("broken", ["missing field", "missing branch"])
def test_one_broken_call_does_not_drop_the_others(client, broken):
    from gptme.server.pending_approvals import _record_path

    conversation_id = _waiting(client)
    first, second = _connect(client, conversation_id)["pending_tools"]
    path = _record_path(conversation_id)
    record = json.loads(path.read_text())
    assert record["calls"][0]["tool_id"] == first["tool_id"]
    if broken == "missing field":
        del record["calls"][0]["reply_sha256"]
    else:
        record["calls"][0]["branch"] = "gone"
    path.write_text(json.dumps(record))

    _restart(conversation_id)
    for _ in range(2):  # the rewritten record keeps the good call too
        after = _connect(client, conversation_id)["pending_tools"]
        assert [t["tool_id"] for t in after] == [second["tool_id"]]
        _restart(conversation_id)


def test_reconnect_during_session_delete_does_not_save_the_approvals(client):
    """A viewer that connects just before DELETE takes the lock changes nothing."""
    conversation_id = _waiting(client)
    (owner,) = SessionManager.get_sessions_for_conversation(conversation_id)
    assert owner.pending_tools
    conversation_lock = SessionManager.conversation_lock
    connected: list[dict] = []
    viewers: list[threading.Thread] = []

    def reconnect():
        viewer = client.application.test_client()
        connected.append(_connect(viewer, conversation_id))

    def reconnect_first(*args):
        if not viewers:
            viewers.append(threading.Thread(target=reconnect))
            viewers[0].start()
            viewers[0].join(10)
        return conversation_lock(*args)

    with patch.object(SessionManager, "conversation_lock", side_effect=reconnect_first):
        response = client.delete(f"/api/v2/sessions/{owner.id}")
    assert response.status_code == 200, response.json
    assert len(connected) == 1
    _restart(conversation_id)
    assert _connect(client, conversation_id)["pending_tools"] == []


def test_deleted_conversation_leaves_no_record(client):
    from gptme.server.pending_approvals import _record_path

    conversation_id = _waiting(client)
    path = _record_path(conversation_id)
    assert path.is_file()
    assert path.stat().st_mode & 0o077 == 0
    _restart(conversation_id)
    response = client.delete(f"/api/v2/conversations/{conversation_id}")
    assert response.status_code == 200, response.json
    assert not path.exists()


class _OpenPage:
    """A page that keeps its event stream open."""

    def __init__(self, client, conversation_id: str):
        self.response = client.get(f"/api/v2/conversations/{conversation_id}/events")
        self.stream = iter(self.response.response)

    def until(self, kind: str) -> dict:
        # Between events the stream only pings, every 15 s, so one late ping is
        # enough to know that the event isn't coming.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            chunk = next(self.stream)
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            event = json.loads(text.removeprefix("data: "))
            if event["type"] == kind:
                return event
        raise AssertionError(f"no {kind} event")


@pytest.mark.parametrize(
    ("reply", "tool_format"), [(MARKDOWN, "markdown"), (NATIVE, "tool")]
)
def test_card_on_a_reloaded_page_outlives_the_idle_sweep(client, reply, tool_format):
    """The call belongs to the first page's session, which has no client left."""
    from gptme.server.session_step import _run_health_check

    conversation_id = _waiting(client, reply, tool_format)
    (owner,) = SessionManager.get_sessions_for_conversation(conversation_id)
    page = _OpenPage(client, conversation_id)
    try:
        connected = page.until("connected")
        for session in SessionManager.get_sessions_for_conversation(conversation_id):
            session.last_activity -= timedelta(hours=2)
        _run_health_check()

        refresh = f"/api/v2/conversations/{conversation_id}/events/refresh"
        assert client.post(refresh).status_code == 200
        shown = page.until("tool_state")["pending_tools"]
        assert shown == connected["pending_tools"] != []

        response, ran = _run(client, conversation_id, connected, shown[0]["tool_id"])
        assert response.status_code == 200, response.json
        assert ran[0].strip() == "echo a"
    finally:
        page.response.close()


def test_idle_sweep_takes_a_waiting_call_once_no_page_is_open(client):
    from gptme.server.session_step import _run_health_check

    conversation_id = _waiting(client)
    (owner,) = SessionManager.get_sessions_for_conversation(conversation_id)
    page = _OpenPage(client, conversation_id)
    waiting = page.until("connected")["pending_tools"]
    owner.last_activity -= timedelta(hours=2)
    _run_health_check()
    assert SessionManager.get_session(owner.id) is owner

    page.response.close()
    _run_health_check()
    assert SessionManager.get_session(owner.id) is None
    again = _connect(client, conversation_id)["pending_tools"]
    assert [t["tool_id"] for t in again] == [t["tool_id"] for t in waiting]


def test_rest_of_an_auto_approved_batch_asks_after_a_failed_save(client):
    """The worker that would have run the next call is gone, so nothing else will."""
    from gptme.server import session_step

    reply = (
        '@shell(call_a): {"command": "echo a"}\n\n'
        '@save(call_b): {"path": "notes.txt", "content": "new line"}'
    )
    conversation_id = _waiting(client, reply)
    (session,) = SessionManager.get_sessions_for_conversation(conversation_id)
    first, second = session.pending_tools.values()
    for tool in (first, second):
        tool.auto_confirm = True
    newer = replace(second, tool_id="newer", step_seq=session.step_seq + 1)
    session.pending_tools["newer"] = newer
    manager = LogManager.load(conversation_id, lock=False)
    config = ChatConfig.load_or_create(manager.logdir, ChatConfig())
    (manager.workspace / "notes.txt").write_text("old line\n")
    page = _OpenPage(client, conversation_id)
    disk_full = OSError(28, "No space left on device")
    ran = []

    def execute(self, *args, **kwargs):
        ran.append(self.kwargs.get("command"))
        yield Message("system", "ran", call_id=self.call_id)

    try:
        page.until("connected")
        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch.object(ToolUse, "execute", execute),
            patch.object(LogManager, "append", side_effect=disk_full),
            patch.object(threading, "excepthook"),
        ):
            thread = session_step.start_tool_execution(
                conversation_id,
                session,
                first.tool_id,
                None,
                "anthropic/claude-sonnet-4-5",
                config,
            )
            thread.join(10)
            assert not thread.is_alive()
        assert ran == ["echo a"]

        (shown,) = page.until("tool_state")["pending_tools"]
        assert shown["tool_id"] == second.tool_id
        # The card also gets the diff that a queued save doesn't carry.
        (shown,) = page.until("tool_state")["pending_tools"]
        assert "+new line" in shown["tooluse"]["diff"]
        # A newer turn's worker still owes this one its run.
        assert newer.auto_confirm
        del session.pending_tools["newer"]

        # It is an ordinary approval now: one click runs it.
        connected = {"session_id": session.id}
        response, ran = _run(client, conversation_id, connected, second.tool_id)
        assert (response.status_code, len(ran)) == (200, 1)
    finally:
        page.response.close()


@pytest.mark.parametrize("reserved", [False, True])
def test_failed_card_publish_does_not_skip_worker_cleanup(client, reserved):
    """A second failure must neither hide the disk error nor keep the chat busy."""
    from gptme.server import session_step

    conversation_id = _waiting(client)
    (session,) = SessionManager.get_sessions_for_conversation(conversation_id)
    first, second = session.pending_tools.values()
    second.auto_confirm = True
    session.generating = reserved
    config = ChatConfig.from_logdir(LogManager.load(conversation_id, lock=False).logdir)
    disk_full = OSError(28, "No space left on device")

    def execute(self, *args, **kwargs):
        yield Message("system", "ran", call_id=self.call_id)

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch.object(ToolUse, "execute", execute),
        patch.object(LogManager, "append", side_effect=disk_full),
        patch(
            "gptme.server.api_v2_sessions._publish_tool_state",
            side_effect=RuntimeError("event publication failed"),
        ) as publish,
        patch.object(threading, "excepthook") as uncaught,
    ):
        thread = session_step.start_tool_execution(
            conversation_id,
            session,
            first.tool_id,
            None,
            "anthropic/claude-sonnet-4-5",
            config,
            reserved=reserved,
        )
        thread.join(10)
        assert not thread.is_alive()

    publish.assert_called()
    uncaught.assert_called_once()
    assert uncaught.call_args.args[0].exc_value is disk_full
    assert not session.generating
    assert not session._executing_tools
    assert not second.auto_confirm
    # Reconnect sees an answerable card despite the failed live event.
    connected = _connect(client, conversation_id)
    assert [t["tool_id"] for t in connected["pending_tools"]] == [second.tool_id]
    response, ran = _run(client, conversation_id, connected, second.tool_id)
    assert response.status_code == 200, response.json
    assert [command.strip() for command in ran] == ["echo b"]
