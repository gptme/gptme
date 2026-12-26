"""Opening a conversation says that a restart ended its running command.

The call used to stay unanswered until the user sent another message, so the
conversation ended on a command that seemed to run forever.
"""

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("flask", reason="flask not installed; install -E server")

from test_server_conversation_open_elsewhere import other_process
from test_server_pending_approvals_restart import _restart, _waiting

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server import session_step
from gptme.server.session_models import SessionManager

CALL = '@shell(call_a): {"command": "sleep 600"}'


@pytest.fixture
def ended(client):
    """A conversation whose last call was running when the server ended."""

    def make(age: timedelta = timedelta(hours=1), *later: Message) -> str:
        conversation_id = f"ended-command-{uuid.uuid4().hex[:8]}"
        response = client.put(
            f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
        )
        assert response.status_code == 200
        manager = LogManager.load(conversation_id, lock=False)
        manager.append(Message("user", "run it"))
        manager.append(
            Message(
                "assistant",
                CALL,
                timestamp=datetime.now(tz=timezone.utc) - age,
                metadata={"tool_format": "tool"},
            )
        )
        for message in later:
            manager.append(message)
        _restart(conversation_id)
        return conversation_id

    return make


def _open(client, conversation_id: str) -> list[dict]:
    """Open the event stream; return its events through the first batch of events.

    The ping before that batch only confirms the connection.
    """
    response = client.get(f"/api/v2/conversations/{conversation_id}/events")
    assert response.status_code == 200
    events: list[dict] = []
    try:
        for chunk in response.response:
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            events.append(json.loads(text.removeprefix("data: ")))
            if [e["type"] for e in events].count("ping") == 2:
                return [e for e in events if e["type"] != "ping"]
    finally:
        response.close()
    raise AssertionError("the stream ended")


def _results(conversation_id: str) -> list[str]:
    log = LogManager.load(conversation_id, lock=False).log.messages
    return [m.content for m in log if m.call_id == "call_a"]


def test_opening_closes_the_ended_command_and_tells_the_client(client, ended):
    conversation_id = ended()
    events = _open(client, conversation_id)

    [result] = _results(conversation_id)
    assert "the gptme server restarted" in result
    # The web UI keeps a result that starts like this visible (stepGrouping.ts).
    assert result.startswith(
        "Tool call interrupted before it returned a result: the process"
    )
    # The client loaded the log before it connected, so it needs the event.
    edit = events[-1]
    assert edit["type"] == "conversation_edited"
    assert edit["log"][-1]["content"] == result

    _open(client, conversation_id)
    assert len(_results(conversation_id)) == 1


def test_a_call_of_this_process_is_left_alone(client, ended):
    conversation_id = ended(-timedelta(hours=1))
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []


def test_an_old_turn_is_not_rewritten(client, ended):
    conversation_id = ended(timedelta(hours=1), Message("user", "never mind"))
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []


def test_a_terminal_that_has_it_open_keeps_its_call(client, ended):
    conversation_id = ended()
    with other_process(LogManager.load(conversation_id, lock=False).logdir):
        assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []


def test_an_approval_that_still_waits_is_not_closed(client, monkeypatch):
    conversation_id = _waiting(client)
    _restart(conversation_id)
    monkeypatch.setattr(
        session_step,
        "_PROCESS_STARTED",
        datetime.now(tz=timezone.utc) + timedelta(hours=1),
    )
    assert _open(client, conversation_id)[-1]["type"] == "connected"
    assert _results(conversation_id) == []
    [session] = SessionManager.get_sessions_for_conversation(conversation_id)
    assert session.pending_tools


def test_a_failed_repair_does_not_break_the_stream(client, ended, monkeypatch):
    conversation_id = ended()

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(session_step, "_repair_dangling_calls", fail)
        assert _open(client, conversation_id)[0]["type"] == "connected"
    # The next connection tries again.
    _open(client, conversation_id)
    assert len(_results(conversation_id)) == 1
