"""A tool whose result cannot be persisted still gets one tool_complete event."""

import threading
import uuid
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("flask")

from gptme.config import ChatConfig  # fmt: skip
from gptme.message import Message  # fmt: skip
from gptme.server.session_models import SessionManager, ToolExecution  # fmt: skip
from gptme.server.session_step import start_tool_execution  # fmt: skip
from gptme.tools.base import ToolSpec, ToolUse  # fmt: skip


def create_conversation(client) -> dict:
    convname = f"test-tool-complete-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert response.status_code == 200
    return {
        "conversation_id": convname,
        "session_id": response.get_json()["session_id"],
    }


pytestmark = [pytest.mark.timeout(10)]


def test_tool_complete_sent_when_result_persist_fails(client, monkeypatch):
    spec = ToolSpec(
        name="okay",
        desc="",
        execute=lambda code, args, kwargs: Message("system", "ran"),
        block_types=["okay"],
    )
    monkeypatch.setattr("gptme.tools.get_tool", {"okay": spec}.get)
    conv = create_conversation(client)
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    tool_id = str(uuid.uuid4())
    session.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id,
        tooluse=ToolUse("okay", [], "run", call_id="call_1"),
        auto_confirm=True,
    )
    session.generating = True
    session.step_seq = 1

    events: list[dict] = []
    real_add = SessionManager.add_event

    def spy(conversation_id, event):
        if event.get("type") in ("tool_executing", "tool_complete"):
            events.append(event)
        return real_add(conversation_id, event)

    errors: list[type] = []
    old_hook = threading.excepthook
    threading.excepthook = lambda args: errors.append(args.exc_type)
    try:
        with (
            patch.object(SessionManager, "add_event", staticmethod(spy)),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step.LogManager.load",
                return_value=MagicMock(
                    log=MagicMock(messages=[]),
                    master_log=MagicMock(messages=[]),
                    current_branch="main",
                ),
            ),
            patch(
                "gptme.server.session_step._append_and_notify",
                side_effect=OSError("disk full"),
            ),
            patch("gptme.server.session_step._start_step_thread") as start_step,
        ):
            thread = start_tool_execution(
                conv["conversation_id"],
                session,
                tool_id,
                None,
                "mock/model",
                ChatConfig(model="mock/model"),
                reserved=True,
            )
            thread.join(timeout=5)
    finally:
        threading.excepthook = old_hook

    assert not thread.is_alive()
    assert [e["type"] for e in events] == ["tool_executing", "tool_complete"]
    assert events[1]["status"] == "failed" and events[1]["success"] is False
    # The worker's failure path is unchanged: it still fails and releases.
    assert errors == [OSError]
    start_step.assert_not_called()
    assert session.generating is False
