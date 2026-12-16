"""Verify pending tool approval state when editing message history."""

import random

import pytest

pytest.importorskip("flask")

from flask.testing import FlaskClient  # fmt: skip


def _conversation_with_pending_tool(client: FlaskClient, name: str, tool_id: str):
    """Create a conversation whose assistant asked for approval, then wait."""
    from gptme.server.session_models import SessionManager, ToolExecution
    from gptme.tools import ToolUse

    convname = f"test-pending-{name}-{random.randint(0, 1000000)}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={
            "messages": [
                {"role": "system", "content": "you are a test assistant"},
                {"role": "user", "content": "please run it"},
                {
                    "role": "assistant",
                    "content": "Running:\n```shell\necho hi\n```",
                },
            ]
        },
    )
    assert response.status_code == 200

    log = client.get(f"/api/v2/conversations/{convname}").get_json()["log"]
    user_idx = next(
        i
        for i, m in enumerate(log)
        if m["role"] == "user" and "please run" in m["content"]
    )
    assistant_idx = next(
        i
        for i, m in enumerate(log)
        if m["role"] == "assistant" and "echo hi" in m["content"]
    )
    sessions = SessionManager.get_sessions_for_conversation(convname)
    assert sessions
    session = sessions[0]
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id, tooluse=ToolUse("shell", [], "echo hi")
    )
    return convname, user_idx, assistant_idx, session


def _assert_pending_approval_discarded(
    client: FlaskClient, convname: str, tool_id: str, session, cursor: int
):
    assert tool_id not in session.pending_tools
    assert tool_id in session.handled_tools
    events, _ = session.read_events(cursor)
    snapshots = [event for event in events if event["type"] == "tool_state"]
    assert snapshots, "edit/delete must publish a tool_state snapshot"
    assert snapshots[-1]["pending_tools"] == []
    late = client.post(
        f"/api/v2/conversations/{convname}/tool/confirm",
        json={
            "session_id": session.id,
            "tool_id": tool_id,
            "action": "confirm",
        },
    )
    assert late.status_code == 200
    assert late.get_json()["message"] == "Tool already handled"


def test_api_v2_truncate_discards_pending_approval(client: FlaskClient):
    """Truncating away the assistant call must revoke its approval card."""
    convname, user_idx, _, session = _conversation_with_pending_tool(
        client, "truncate", "pending-truncate"
    )
    cursor = session.events_count

    response = client.patch(
        f"/api/v2/conversations/{convname}/messages/{user_idx}?truncate=1",
        json={},
    )
    assert response.status_code == 200

    _assert_pending_approval_discarded(
        client, convname, "pending-truncate", session, cursor
    )


def test_api_v2_delete_discards_pending_approval(client: FlaskClient):
    """Deleting the assistant call must revoke its approval card."""
    convname, _, assistant_idx, session = _conversation_with_pending_tool(
        client, "delete", "pending-delete"
    )
    cursor = session.events_count

    response = client.delete(
        f"/api/v2/conversations/{convname}/messages/{assistant_idx}",
    )
    assert response.status_code == 200

    _assert_pending_approval_discarded(
        client, convname, "pending-delete", session, cursor
    )


@pytest.mark.parametrize("endpoint", ["edit", "delete"])
@pytest.mark.parametrize("queued", ["auto", "approved"])
def test_api_v2_edit_delete_preserves_queued_execution(
    client: FlaskClient, endpoint: str, queued: str
):
    """A tool already owed an execution must not be dropped by edit/delete."""
    from gptme.server.session_models import ToolExecution
    from gptme.tools import ToolUse

    convname, user_idx, assistant_idx, session = _conversation_with_pending_tool(
        client, f"{endpoint}-queued-{queued}", "manual"
    )
    session.pending_tools[queued] = ToolExecution(
        tool_id=queued,
        tooluse=ToolUse("shell", [], "echo hi"),
        auto_confirm=queued == "auto",
    )
    if queued == "approved":
        session.remember_handled_tool(queued)
    try:
        if endpoint == "edit":
            response = client.patch(
                f"/api/v2/conversations/{convname}/messages/{user_idx}?truncate=1",
                json={},
            )
        else:
            response = client.delete(
                f"/api/v2/conversations/{convname}/messages/{assistant_idx}",
            )
        assert response.status_code == 409
        assert set(session.pending_tools) == {"manual", queued}
    finally:
        session.pending_tools.clear()
