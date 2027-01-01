"""Tests for V2 session API endpoints.

Tests validation paths, error handling, and request/response contracts
for step, interrupt, rerun, elicit/respond, and tool/confirm endpoints.
These are unit-level tests using the Flask test client — they don't
require API keys or LLM calls.
"""

import dataclasses
import json
import math
import threading
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

# Skip if flask not installed
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from typing import TYPE_CHECKING, Any, cast

from flask.testing import FlaskClient  # fmt: skip

from gptme.server.session_models import (  # fmt: skip
    SessionManager,
    ToolExecution,
)
from gptme.tools import ToolUse  # fmt: skip

if TYPE_CHECKING:
    from gptme.server.api_v2_common import ElicitPendingEvent

pytestmark = [pytest.mark.timeout(10)]


def create_conversation(client: FlaskClient) -> dict:
    """Create a V2 conversation with a session."""
    convname = f"test-sessions-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{convname}",
        json={"prompt": "You are an AI assistant for testing."},
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data is not None
    return {"conversation_id": convname, "session_id": data["session_id"]}


@pytest.fixture
def conv(client: FlaskClient):
    """Create a conversation with session."""
    return create_conversation(client)


@pytest.fixture
def conv_pair(client: FlaskClient):
    """Create two conversations with sessions for cross-conversation tests."""
    conv1 = create_conversation(client)
    conv2 = create_conversation(client)
    return conv1, conv2


class TestSteerValidation:
    @pytest.mark.parametrize(
        "body", [[], None, {}, {"content": 7}, {"content": " "}, {"content": "/help"}]
    )
    def test_bad_body(self, conv, client: FlaskClient, body):
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/steer", json=body
        )
        assert response.status_code == 400

    def test_lone_surrogate_content_is_400_not_500(self, conv, client: FlaskClient):
        """A JSON escape like "\\udcff" decodes to a lone surrogate.

        Such content cannot be written as UTF-8, so queue_prompt rejects it. The
        endpoint must answer 400 instead of surfacing an unhandled 500, and
        nothing may reach the durable steer queue.
        """
        from gptme.dirs import get_logs_dir
        from gptme.prompt_queue import drain_steer_prompts

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True
        session.generating_branch = "main"
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/steer",
            data=json.dumps({"content": "change course \udcff"}),
            content_type="application/json",
        )
        assert response.status_code == 400
        assert "UTF-8" in response.get_json()["error"]
        assert drain_steer_prompts(get_logs_dir() / conv["conversation_id"]) == []

    def test_new_message_keeps_undelivered_steer_first(self, conv, client: FlaskClient):
        from gptme.dirs import get_logs_dir
        from gptme.prompt_queue import queue_prompt

        cid = conv["conversation_id"]
        queue_prompt(get_logs_dir() / cid, "earlier steer", steer=True)
        response = client.post(
            f"/api/v2/conversations/{cid}",
            json={"role": "user", "content": "next message"},
        )
        assert response.status_code == 200
        history = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
        assert [m["content"] for m in history if m["role"] == "user"][-2:] == [
            "earlier steer",
            "next message",
        ]

    def test_final_reply_delivers_steer_despite_revoked_worker(
        self, conv, client: FlaskClient, tmp_path, monkeypatch
    ):
        """Fast regression: no-api PR CI must exercise the old-epoch path too."""
        from datetime import datetime, timedelta, timezone

        from gptme.dirs import get_logs_dir
        from gptme.message import Message
        from gptme.prompt_queue import drain_steer_prompts, queue_prompt
        from gptme.server import session_step

        monkeypatch.chdir(tmp_path)
        cid = conv["conversation_id"]
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        started_before = datetime.now(timezone.utc)
        old_generation = started_before - timedelta(hours=1)
        session.step_seq = 2
        session.generating = True
        session.generating_since = old_generation
        session.generating_branch = "main"
        session._executing_tools.add("revoked-worker")
        session._executing_tool_epochs["revoked-worker"] = 1

        def reply(*args, **kwargs):
            queue_prompt(get_logs_dir() / cid, "steer after reply", steer=True)
            return iter(["First answer."])

        with (
            patch.object(session_step, "_stream", side_effect=reply),
            patch.object(session_step, "prepare_execution_environment"),
            patch.object(session_step, "trigger_hook", return_value=[]),
            patch.object(
                session_step,
                "prepare_messages",
                return_value=[Message("user", "start")],
            ),
            patch.object(session_step, "_try_auto_name_and_notify"),
            patch.object(session_step, "start_cwd"),
            patch.object(
                session_step, "_start_step_thread", return_value=True
            ) as start,
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            session_step.step(cid, session, "mock/model", tmp_path, step_seq=2)
        assert start.call_count == 1
        assert start.call_args.kwargs["step_seq"] == 3
        assert session.generating_since is not None
        assert session.generating_since >= started_before
        assert not drain_steer_prompts(get_logs_dir() / cid)
        history = client.get(f"/api/v2/conversations/{cid}").get_json()["log"]
        assert history[-1]["content"] == "steer after reply"

    def test_missing_conversation(self, client: FlaskClient):
        response = client.post(
            "/api/v2/conversations/not-a-real-conversation/steer",
            json={"content": "hello"},
        )
        assert response.status_code == 404

    def test_invalid_conversation_id(self, client: FlaskClient):
        response = client.post(
            "/api/v2/conversations/../steer", json={"content": "hello"}
        )
        assert response.status_code == 400

    @pytest.mark.parametrize("current_epoch", [False, True])
    def test_executing_tool_must_own_epoch(
        self, conv, client: FlaskClient, current_epoch
    ):
        from gptme.dirs import get_logs_dir
        from gptme.prompt_queue import drain_steer_prompts

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session._executing_tools.add("worker")
        session._executing_tool_branches["worker"] = "main"
        session._executing_tool_epochs["worker"] = session.step_seq - int(
            not current_epoch
        )
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/steer",
            json={"content": "hello"},
        )
        assert response.status_code == (200 if current_epoch else 409)
        prompts = drain_steer_prompts(get_logs_dir() / conv["conversation_id"])
        assert bool(prompts) == current_epoch


# --- Cross-conversation ownership tests ---


class TestCrossConversationOwnership:
    """Session from conversation A must be rejected on conversation B's endpoints."""

    def test_step_cross_conversation_rejected(self, conv_pair, client: FlaskClient):
        """Using a session from conv A on conv B's step endpoint returns 403."""
        conv1, conv2 = conv_pair
        response = client.post(
            f"/api/v2/conversations/{conv2['conversation_id']}/step",
            json={"session_id": conv1["session_id"]},
        )
        assert response.status_code == 403
        assert "does not belong to conversation" in response.get_json()["error"]

    def test_events_cross_conversation_rejected(self, conv_pair, client: FlaskClient):
        """Using a session from conv A on conv B's events endpoint returns 403."""
        conv1, conv2 = conv_pair
        response = client.get(
            f"/api/v2/conversations/{conv2['conversation_id']}/events"
            f"?session_id={conv1['session_id']}"
        )
        assert response.status_code == 403
        assert "does not belong to conversation" in response.get_json()["error"]

    def test_tool_confirm_cross_conversation_rejected(
        self, conv_pair, client: FlaskClient
    ):
        """Using a session from conv A on conv B's tool/confirm returns 403."""
        conv1, conv2 = conv_pair
        response = client.post(
            f"/api/v2/conversations/{conv2['conversation_id']}/tool/confirm",
            json={
                "session_id": conv1["session_id"],
                "tool_id": "some-id",
                "action": "confirm",
            },
        )
        assert response.status_code == 403
        assert "does not belong to conversation" in response.get_json()["error"]

    def test_rerun_cross_conversation_rejected(self, conv_pair, client: FlaskClient):
        """Using a session from conv A on conv B's rerun endpoint returns 403."""
        conv1, conv2 = conv_pair
        response = client.post(
            f"/api/v2/conversations/{conv2['conversation_id']}/rerun",
            json={"session_id": conv1["session_id"]},
        )
        assert response.status_code == 403
        assert "does not belong to conversation" in response.get_json()["error"]

    def test_interrupt_cross_conversation_rejected(
        self, conv_pair, client: FlaskClient
    ):
        """Using a session from conv A on conv B's interrupt returns 403."""
        conv1, conv2 = conv_pair
        response = client.post(
            f"/api/v2/conversations/{conv2['conversation_id']}/interrupt",
            json={"session_id": conv1["session_id"]},
        )
        assert response.status_code == 403
        assert "does not belong to conversation" in response.get_json()["error"]

    def test_step_nonexistent_conversation_404(self, conv_pair, client: FlaskClient):
        """Valid session + nonexistent conversation path returns 404, not 403."""
        conv1, _ = conv_pair
        response = client.post(
            "/api/v2/conversations/nonexistent-conv-id/step",
            json={"session_id": conv1["session_id"]},
        )
        assert response.status_code == 404

    def test_events_nonexistent_conversation_404(self, conv_pair, client: FlaskClient):
        """Valid session + nonexistent conversation path returns 404, not 403."""
        conv1, _ = conv_pair
        response = client.get(
            "/api/v2/conversations/nonexistent-conv-id/events"
            f"?session_id={conv1['session_id']}"
        )
        assert response.status_code == 404

    def test_tool_confirm_nonexistent_conversation_404(
        self, conv_pair, client: FlaskClient
    ):
        """Valid session + nonexistent conversation path returns 404, not 403."""
        conv1, _ = conv_pair
        response = client.post(
            "/api/v2/conversations/nonexistent-conv-id/tool/confirm",
            json={
                "session_id": conv1["session_id"],
                "tool_id": "some-id",
                "action": "confirm",
            },
        )
        assert response.status_code == 404

    def test_interrupt_nonexistent_conversation_404(
        self, conv_pair, client: FlaskClient
    ):
        """Valid session + nonexistent conversation path returns 404, not 403."""
        conv1, _ = conv_pair
        response = client.post(
            "/api/v2/conversations/nonexistent-conv-id/interrupt",
            json={"session_id": conv1["session_id"]},
        )
        assert response.status_code == 404


# --- Nonexistent conversation tests for endpoints missing coverage ---


class TestStepNonexistentConversation:
    """Step endpoint: nonexistent conversation returns 404."""

    def test_step_nonexistent_conversation_returns_404(self, conv, client: FlaskClient):
        """Step on nonexistent conversation returns 404."""
        response = client.post(
            "/api/v2/conversations/nonexistent-conv-id/step",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 404


class TestEventsNonexistentConversation:
    """Events endpoint: nonexistent conversation returns 404."""

    def test_events_nonexistent_conversation_returns_404(
        self, conv, client: FlaskClient
    ):
        """Events on nonexistent conversation returns 404."""
        response = client.get(
            "/api/v2/conversations/nonexistent-conv-id/events"
            f"?session_id={conv['session_id']}"
        )
        assert response.status_code == 404


class TestToolConfirmNonexistentConversation:
    """Tool/confirm endpoint: nonexistent conversation returns 404."""

    def test_tool_confirm_nonexistent_conversation_returns_404(
        self, conv, client: FlaskClient
    ):
        """Tool/confirm on nonexistent conversation returns 404."""
        response = client.post(
            "/api/v2/conversations/nonexistent-conv-id/tool/confirm",
            json={
                "session_id": conv["session_id"],
                "tool_id": "some-id",
                "action": "confirm",
            },
        )
        assert response.status_code == 404


class TestInterruptNonexistentConversation:
    """Interrupt endpoint: nonexistent conversation returns 404."""

    def test_interrupt_nonexistent_conversation_returns_404(
        self, conv, client: FlaskClient
    ):
        """Interrupt on nonexistent conversation returns 404."""
        response = client.post(
            "/api/v2/conversations/nonexistent-conv-id/interrupt",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 404


# --- Step endpoint tests ---


class TestStepEndpoint:
    """Test POST /api/v2/conversations/<id>/step validation."""

    @pytest.mark.usefixtures("no_step_startup_wait")
    @pytest.mark.parametrize("peer_session", [False, True])
    def test_step_supersedes_unanswered_approvals(
        self, conv, client: FlaskClient, peer_session
    ):
        """Replying instead of approving (or after an A2A turn) must not block."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        owner = (
            SessionManager.create_session(conv["conversation_id"])
            if peer_session
            else session
        )
        owner.pending_tools["approval"] = ToolExecution(
            tool_id="approval", tooluse=ToolUse("shell", [], "pwd"), step_seq=5
        )
        session.step_seq = 5
        cursor = session.events_count
        url = f"/api/v2/conversations/{conv['conversation_id']}"
        with patch("gptme.server.api_v2_sessions._start_step_thread") as start:
            response = client.post(
                f"{url}/step",
                json={"session_id": session.id, "model": "openai/gpt-4o-mini"},
            )
        assert response.status_code == 200
        start.assert_called_once()
        assert not owner.pending_tools
        events, _ = session.read_events(cursor)
        snapshots = [event for event in events if event["type"] == "tool_state"]
        assert cast("dict", snapshots[-1])["pending_tools"] == []
        # The old batch cannot be revived into the new turn.
        late = client.post(
            f"{url}/tool/confirm",
            json={"session_id": owner.id, "tool_id": "approval", "action": "confirm"},
        )
        assert late.get_json()["message"] == "Tool already handled"

    @pytest.mark.parametrize("queued", ["auto", "approved"])
    @pytest.mark.parametrize("endpoint", ["step", "rerun"])
    def test_new_turn_preserves_queued_execution(
        self, conv, client: FlaskClient, endpoint, queued
    ):
        """A tool already owed an execution must not be dropped or split."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        for tool_id in ("manual", queued):
            session.pending_tools[tool_id] = ToolExecution(
                tool_id=tool_id,
                tooluse=ToolUse("shell", [], "pwd"),
                auto_confirm=tool_id == "auto",
            )
        if queued == "approved":
            session.remember_handled_tool(queued)
        epoch = session.step_seq
        try:
            with patch("gptme.server.api_v2_sessions._start_step_thread") as start:
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/{endpoint}",
                    json={"session_id": session.id, "model": "openai/gpt-4o-mini"},
                )
            assert response.status_code == 409
            assert set(session.pending_tools) == {"manual", queued}
            assert session.step_seq == epoch
            start.assert_not_called()
        finally:
            session.pending_tools.clear()

    def test_refresh_approvals_is_an_ordered_event(self, conv, client: FlaskClient):
        """Refreshing approvals leaves the existing event cursor usable."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.pending_tools["approval"] = ToolExecution(
            tool_id="approval", tooluse=ToolUse("shell", [], "pwd")
        )
        session.pending_tools["auto"] = ToolExecution(
            tool_id="auto", tooluse=ToolUse("shell", [], "pwd"), auto_confirm=True
        )
        session.pending_tools["approved"] = ToolExecution(
            tool_id="approved", tooluse=ToolUse("shell", [], "pwd")
        )
        session.remember_handled_tool("approved")
        session._executing_tools.add("running")
        cursor = session.events_count
        SessionManager.add_event(conv["conversation_id"], {"type": "step_complete"})
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/events/refresh"
        )
        assert response.status_code == 200
        events, _ = session.read_events(cursor)
        assert [event["type"] for event in events] == ["step_complete", "tool_state"]
        from gptme.server.api_v2_common import ToolStateEvent

        snapshot = cast(ToolStateEvent, events[-1])
        assert [tool["tool_id"] for tool in snapshot["pending_tools"]] == ["approval"]
        assert snapshot["generating"] is True

    def test_snapshots_list_executing_tools_across_sessions(
        self, conv, client: FlaskClient
    ):
        """Both snapshots name every executing tool, whichever session runs it."""
        conversation_id = conv["conversation_id"]
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        peer = SessionManager.create_session(conversation_id)
        session._executing_tools.add("run-a")
        peer._executing_tools.update({"run-b", "revoked"})
        peer._revoked_tools.add("revoked")
        try:
            cursor = session.events_count
            client.post(f"/api/v2/conversations/{conversation_id}/events/refresh")
            events, _ = session.read_events(cursor)
            (snapshot,) = [e for e in events if e["type"] == "tool_state"]
            assert cast("dict", snapshot)["executing_tools"] == ["run-a", "run-b"]

            stream = client.get(
                f"/api/v2/conversations/{conversation_id}/events"
                f"?session_id={session.id}",
                buffered=False,
            )
            try:
                connected = json.loads(
                    next(stream.iter_encoded()).decode().removeprefix("data: ")
                )
            finally:
                stream.close()
            assert connected["type"] == "connected"
            assert connected["executing_tools"] == ["run-a", "run-b"]
        finally:
            session._executing_tools.clear()
            peer._executing_tools.clear()
            peer._revoked_tools.clear()

    def test_snapshots_report_empty_executing_set_when_idle(
        self, conv, client: FlaskClient
    ):
        """An empty list is authoritative: nothing is running."""
        conversation_id = conv["conversation_id"]
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        cursor = session.events_count
        client.post(f"/api/v2/conversations/{conversation_id}/events/refresh")
        events, _ = session.read_events(cursor)
        (snapshot,) = [e for e in events if e["type"] == "tool_state"]
        assert cast("dict", snapshot)["executing_tools"] == []

    def test_missing_session_id(self, conv, client: FlaskClient):
        """Step without session_id returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "session_id" in data["error"]

    def test_invalid_session_id(self, conv, client: FlaskClient):
        """Step with nonexistent session_id returns 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={"session_id": "nonexistent-session-id"},
        )
        assert response.status_code == 404

    @pytest.mark.parametrize("bad_session_id", [["boom"], {"boom": 1}, 0, False])
    def test_non_string_session_id(
        self, conv, client: FlaskClient, bad_session_id: object
    ):
        """Truthy/falsy non-string session_id values must return 400, not 500."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={"session_id": bad_session_id},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "session_id must be a string"

    @pytest.mark.parametrize(
        "whitespace_id",
        ["   ", "\t", "\n", " \t\n "],
    )
    def test_whitespace_only_session_id(
        self, conv, client: FlaskClient, whitespace_id: str
    ):
        """Whitespace-only session_id should be rejected with 400, not 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={"session_id": whitespace_id},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "session_id is required"

    def test_invalid_use_acp_type(self, conv, client: FlaskClient):
        """Step with non-boolean use_acp returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "use_acp": "true",  # string, not bool
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "use_acp" in data["error"]

    def test_invalid_stream_type(self, conv, client: FlaskClient):
        """Step with non-boolean stream returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "stream": "false",  # string, not bool
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "stream" in data["error"]

    def test_invalid_auto_confirm_type(self, conv, client: FlaskClient):
        """Step with invalid auto_confirm type returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "auto_confirm": "yes",  # string, not bool/int
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "auto_confirm" in data["error"]

    @pytest.mark.parametrize("bad_model", [["bad-model"], {"bad": "model"}, 123])
    def test_invalid_model_type(self, conv, client: FlaskClient, bad_model: object):
        """Step with non-string model returns 400 without starting generation."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        assert session.generating is False

        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": bad_model,
            },
        )

        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "model" in data["error"]
        assert session.generating is False

    def test_unroutable_model_rejected_and_not_saved(self, conv, client: FlaskClient):
        """An unknown provider gets 400 and is not saved (gptme/gptme#6193).

        Saving it would make every later step fail on the stored model.
        """
        cid = conv["conversation_id"]
        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": conv["session_id"], "model": "nonexistent/zz"},
        )

        assert response.status_code == 400
        data = response.get_json()
        assert data == {"error": "Unknown provider: nonexistent"}
        saved = client.get(f"/api/v2/conversations/{cid}/config").get_json()
        assert saved["chat"].get("model") != "nonexistent/zz"

    def test_stored_unroutable_model_returns_400(self, conv, client: FlaskClient):
        """A model already stored on the conversation gets 400, not a worker 500."""
        from gptme.config import ChatConfig
        from gptme.dirs import get_logs_dir

        cid = conv["conversation_id"]
        logdir = get_logs_dir() / cid
        cfg = ChatConfig.load_or_create(logdir, ChatConfig())
        cfg.model = "nonexistent/zz"
        cfg.save()

        response = client.post(
            f"/api/v2/conversations/{cid}/step",
            json={"session_id": conv["session_id"]},
        )

        assert response.status_code == 400
        assert response.get_json() == {"error": "Unknown provider: nonexistent"}

    def test_no_model_returns_400(self, conv, client: FlaskClient):
        """Step without model when no default model set returns 400."""
        with (
            patch("gptme.server.api_v2_sessions.get_default_model", return_value=None),
            patch(
                "gptme.server.api_v2_sessions.ChatConfig.load_or_create"
            ) as mock_config,
            patch(
                "gptme.server.api_v2_sessions.Config.from_workspace"
            ) as mock_ws_config,
        ):
            from gptme.config import ChatConfig
            from gptme.dirs import get_logs_dir

            cfg = ChatConfig(_logdir=get_logs_dir() / conv["conversation_id"])
            cfg.model = None
            mock_config.return_value = cfg
            mock_ws_config.return_value = MagicMock(
                get_env=MagicMock(return_value=None)
            )

            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/step",
                json={"session_id": conv["session_id"]},
            )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "model" in data["error"].lower()

    def test_generation_already_in_progress(self, conv, client: FlaskClient):
        """Step while already generating returns 409."""
        # Set the session to generating state
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True

        try:
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/step",
                json={
                    "session_id": conv["session_id"],
                    "model": "test/model",
                },
            )
            assert response.status_code == 409
            data = response.get_json()
            assert data is not None
            assert "already in progress" in data["error"].lower()
        finally:
            session.generating = False

    def test_step_loads_config_and_reserves_under_conversation_lock(
        self, conv, client: FlaskClient
    ):
        """Config snapshot and generation reservation share the mutation lock."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        lock = MagicMock()
        lock.__enter__.side_effect = lambda: setattr(lock, "held", True)
        lock.__exit__.side_effect = lambda *_: setattr(lock, "held", False)

        with (
            patch.object(SessionManager, "conversation_lock", return_value=lock),
            patch.object(
                session,
                "step_lock",
                MagicMock(
                    __enter__=MagicMock(
                        side_effect=lambda: setattr(
                            lock, "step_entered_while_held", lock.held
                        )
                    )
                ),
            ),
            patch("gptme.server.api_v2_sessions.get_default_model", return_value=None),
            patch(
                "gptme.server.api_v2_sessions.ChatConfig.load_or_create"
            ) as mock_config,
            patch(
                "gptme.server.api_v2_sessions.Config.from_workspace"
            ) as mock_ws_config,
        ):
            from gptme.config import ChatConfig

            cfg = ChatConfig()
            cfg.model = None

            def load_config(*_args, **_kwargs):
                lock.config_loaded_while_held = lock.held
                return cfg

            mock_config.side_effect = load_config
            mock_ws_config.return_value = MagicMock(
                get_env=MagicMock(return_value=None)
            )
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/step",
                json={"session_id": conv["session_id"]},
            )

        assert response.status_code == 400
        assert lock.config_loaded_while_held is True
        assert lock.step_entered_while_held is True

    @pytest.mark.parametrize(
        "bad_value",
        [
            "hot",
            ["0.5"],
            {"v": 0.5},
            True,
            False,
        ],
    )
    def test_invalid_temperature_type_returns_400(
        self, conv, client: FlaskClient, bad_value: object
    ):
        """Non-numeric or boolean temperature returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": "test/model",
                "temperature": bad_value,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "temperature" in data["error"]

    @pytest.mark.parametrize("out_of_range", [-0.1, 2.1, -1.0, 10.0])
    def test_temperature_out_of_range_returns_400(
        self, conv, client: FlaskClient, out_of_range: float
    ):
        """temperature outside [0.0, 2.0] returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": "test/model",
                "temperature": out_of_range,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "temperature" in data["error"]

    @pytest.mark.parametrize("non_finite", [math.nan, math.inf, -math.inf])
    def test_temperature_non_finite_returns_400(
        self, conv, client: FlaskClient, non_finite: float
    ):
        """NaN/Inf bypass range comparisons; Flask's JSON decoder accepts them."""
        payload = json.dumps(
            {
                "session_id": conv["session_id"],
                "model": "test/model",
                "temperature": non_finite,
            },
            allow_nan=True,
        )
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            data=payload,
            content_type="application/json",
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "temperature" in data["error"]

    @pytest.mark.parametrize("huge", [10**400, -(10**400)])
    def test_temperature_overflow_int_returns_400(
        self, conv, client: FlaskClient, huge: int
    ):
        """JSON integers larger than float range must 400, not 500."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": "test/model",
                "temperature": huge,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "temperature" in data["error"]

    @pytest.mark.parametrize(
        "bad_value",
        [
            "nucleus",
            ["0.9"],
            {"v": 0.9},
            True,
            False,
        ],
    )
    def test_invalid_top_p_type_returns_400(
        self, conv, client: FlaskClient, bad_value: object
    ):
        """Non-numeric or boolean top_p returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": "test/model",
                "top_p": bad_value,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "top_p" in data["error"]

    @pytest.mark.parametrize("out_of_range", [-0.1, 1.1, -1.0, 5.0])
    def test_top_p_out_of_range_returns_400(
        self, conv, client: FlaskClient, out_of_range: float
    ):
        """top_p outside [0.0, 1.0] returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": "test/model",
                "top_p": out_of_range,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "top_p" in data["error"]

    @pytest.mark.parametrize("non_finite", [math.nan, math.inf, -math.inf])
    def test_top_p_non_finite_returns_400(
        self, conv, client: FlaskClient, non_finite: float
    ):
        """NaN/Inf bypass range comparisons; Flask's JSON decoder accepts them."""
        payload = json.dumps(
            {
                "session_id": conv["session_id"],
                "model": "test/model",
                "top_p": non_finite,
            },
            allow_nan=True,
        )
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            data=payload,
            content_type="application/json",
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "top_p" in data["error"]

    @pytest.mark.parametrize("huge", [10**400, -(10**400)])
    def test_top_p_overflow_int_returns_400(self, conv, client: FlaskClient, huge: int):
        """JSON integers larger than float range must 400, not 500."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={
                "session_id": conv["session_id"],
                "model": "test/model",
                "top_p": huge,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "top_p" in data["error"]

    def test_temperature_and_top_p_reach_stream(self, conv, tmp_path, monkeypatch):
        """temperature and top_p supplied in /step reach the provider _stream call.

        Provider-facing regression: these fields were parsed and validated at the
        API boundary but silently dropped before the LLM call in session_step.step().
        """
        monkeypatch.chdir(tmp_path)

        from gptme.message import Message
        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 1
        session.generating = True

        captured: dict = {}

        def capture_stream(*args, **kwargs):
            captured.update(kwargs)
            return iter([])

        with (
            patch("gptme.server.session_step._stream", side_effect=capture_stream),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", return_value=[]),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch("gptme.server.session_step._try_auto_name_and_notify"),
            patch("gptme.server.session_step.start_cwd"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=0.9,  # ChatConfig fallback — must be overridden
                    top_p=0.95,  # ChatConfig fallback — must be overridden
                ),
            ),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            step(
                conversation_id=conv["conversation_id"],
                session=session,
                model="mock/model",
                workspace=tmp_path,
                temperature=0.3,
                top_p=0.7,
            )

        assert captured.get("temperature") == 0.3, (
            f"Expected temperature=0.3 at provider, got {captured.get('temperature')!r}"
        )
        assert captured.get("top_p") == 0.7, (
            f"Expected top_p=0.7 at provider, got {captured.get('top_p')!r}"
        )

    def test_temperature_top_p_fallback_to_chat_config(
        self, conv, tmp_path, monkeypatch
    ):
        """When temperature/top_p omitted in request, ChatConfig values are used."""
        monkeypatch.chdir(tmp_path)

        from gptme.message import Message
        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 1
        session.generating = True

        captured: dict = {}

        def capture_stream(*args, **kwargs):
            captured.update(kwargs)
            return iter([])

        with (
            patch("gptme.server.session_step._stream", side_effect=capture_stream),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", return_value=[]),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch("gptme.server.session_step._try_auto_name_and_notify"),
            patch("gptme.server.session_step.start_cwd"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=0.8,
                    top_p=0.9,
                ),
            ),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            # No temperature/top_p passed — must fall back to ChatConfig
            step(
                conversation_id=conv["conversation_id"],
                session=session,
                model="mock/model",
                workspace=tmp_path,
            )

        assert captured.get("temperature") == 0.8, (
            f"Expected ChatConfig temperature=0.8, got {captured.get('temperature')!r}"
        )
        assert captured.get("top_p") == 0.9, (
            f"Expected ChatConfig top_p=0.9, got {captured.get('top_p')!r}"
        )

    def test_step_does_not_chdir_process(self, conv, tmp_path, monkeypatch):
        """A session step must not move the host process into the workspace.

        Several conversations share one server process. The first user message
        used to os.chdir(workspace), so later conversations resolved relative
        paths against whichever workspace last ran (gptme/gptme#4951).
        """
        host = tmp_path / "host"
        workspace = tmp_path / "workspace"
        host.mkdir()
        workspace.mkdir()
        monkeypatch.chdir(host)

        from gptme.message import Message
        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 1
        session.generating = True

        with (
            patch("gptme.server.session_step._stream", return_value=iter([])),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", return_value=[]),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch("gptme.server.session_step._try_auto_name_and_notify"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=workspace,
                    max_tokens=None,
                    temperature=None,
                    top_p=None,
                ),
            ),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            step(
                conversation_id=conv["conversation_id"],
                session=session,
                model="mock/model",
                workspace=workspace,
            )

        assert Path.cwd() == host


# --- Interrupt endpoint tests ---


@pytest.mark.parametrize(
    "endpoint", ["step", "tool/confirm", "rerun", "elicit/respond", "interrupt"]
)
@pytest.mark.parametrize(
    "body",
    [
        [],
        [1, 2, 3],
        "string",
        42,
    ],
)
def test_session_endpoints_reject_non_object_json(
    conv, client: FlaskClient, endpoint: str, body: object
):
    """Session endpoints should reject non-object JSON bodies with 400."""
    response = client.post(
        f"/api/v2/conversations/{conv['conversation_id']}/{endpoint}",
        json=body,
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "JSON body must be an object"}


@pytest.mark.parametrize(
    "endpoint", ["step", "tool/confirm", "rerun", "elicit/respond", "interrupt"]
)
def test_session_endpoints_reject_malformed_json(
    conv, client: FlaskClient, endpoint: str
):
    """Malformed JSON should return a structured 400 before field validation."""
    response = client.post(
        f"/api/v2/conversations/{conv['conversation_id']}/{endpoint}",
        data="{bad:",
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.get_json() == {"error": "Malformed JSON in request body"}


class TestInterruptEndpoint:
    """Test POST /api/v2/conversations/<id>/interrupt validation."""

    def test_missing_session_id(self, conv, client: FlaskClient):
        """Interrupt without session_id returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={},
        )
        assert response.status_code == 400

    def test_invalid_session_id(self, conv, client: FlaskClient):
        """Interrupt with nonexistent session returns 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": "nonexistent"},
        )
        assert response.status_code == 404

    @pytest.mark.parametrize("bad_session_id", [["boom"], {"boom": 1}, 0, False])
    def test_non_string_session_id(
        self, conv, client: FlaskClient, bad_session_id: object
    ):
        """Interrupt must reject non-string session_id values with 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": bad_session_id},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "session_id must be a string"

    @pytest.mark.parametrize(
        "whitespace_id",
        ["   ", "\t", "\n", " \t\n "],
    )
    def test_whitespace_only_session_id(
        self, conv, client: FlaskClient, whitespace_id: str
    ):
        """Whitespace-only session_id should be rejected with 400, not 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": whitespace_id},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "session_id is required"

    def test_interrupt_when_not_generating(self, conv, client: FlaskClient):
        """Interrupt when not generating is idempotent (returns 200)."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data is not None
        assert "already interrupted" in data["message"].lower()

    def test_interrupt_clears_generating_flag(self, conv, client: FlaskClient):
        """Interrupt sets generating=False and clears pending tools."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True
        session.pending_tools["fake-tool"] = ToolExecution(
            tool_id="fake-tool",
            tooluse=ToolUse("bash", [], "echo hi"),
        )

        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": conv["session_id"]},
        )

        assert response.status_code == 200
        assert session.generating is False
        assert len(session.pending_tools) == 0

    def test_idle_acp_sibling_does_not_block_steering(self, conv, client: FlaskClient):
        cid = conv["conversation_id"]
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.use_acp = True
        sibling = SessionManager.create_session(cid)
        sibling.generating = True
        sibling.generating_branch = "main"
        response = client.post(
            f"/api/v2/conversations/{cid}/steer", json={"content": "change course"}
        )
        assert response.status_code == 200

    def test_interrupt_persists_steer_before_unlocking(self, conv, client: FlaskClient):
        """A replacement step must not load a snapshot before steer preservation."""
        from contextlib import contextmanager

        from gptme.dirs import get_logs_dir
        from gptme.logmanager import LogManager
        from gptme.prompt_queue import queue_prompt

        cid = conv["conversation_id"]
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True
        queue_prompt(get_logs_dir() / cid, "keep this steer", steer=True)
        real_lock = SessionManager.conversation_lock
        released = []

        @contextmanager
        def observe_unlock(conversation_id):
            with real_lock(conversation_id):
                yield
                if conversation_id == cid and not session.generating:
                    log = LogManager.load(cid, lock=False).log.messages
                    released.append(any(m.content == "keep this steer" for m in log))

        with patch.object(
            SessionManager, "conversation_lock", side_effect=observe_unlock
        ):
            response = client.post(
                f"/api/v2/conversations/{cid}/interrupt",
                json={"session_id": session.id},
            )
        assert response.status_code == 200
        assert released and all(released)

    @pytest.mark.parametrize("generating", [False, True])
    def test_interrupt_cancels_pending_elicitations(
        self, conv_pair, client: FlaskClient, generating: bool
    ):
        """Stopped questions cannot replay or accept late answers; peers survive."""
        from gptme.hooks.elicitation import ElicitationRequest, ElicitationResponse
        from gptme.hooks.server_elicit import (
            list_pending_events,
            register_pending,
            remove_pending,
            resolve_pending,
        )

        conv, other = conv_pair
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = generating
        initial_seq = session.step_seq
        pending = []
        for conversation, eid in [(conv, "stopped"), (other, "other")]:
            pending.append(
                register_pending(
                    eid,
                    ElicitationRequest(type="text", prompt="Question?"),
                    conversation_id=conversation["conversation_id"],
                    event_data={
                        "type": "elicit_pending",
                        "elicit_id": eid,
                        "elicit_type": "text",
                        "prompt": "Question?",
                    },
                )
            )
        try:
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
                json={"session_id": conv["session_id"]},
            )
            assert response.status_code == 200
            assert session.interrupted is True
            assert session.step_seq == initial_seq + 1
            assert list_pending_events(conv["conversation_id"]) == []
            events = client.get(
                f"/api/v2/conversations/{conv['conversation_id']}/events"
                f"?session_id={conv['session_id']}",
                buffered=False,
            )
            try:
                connected = json.loads(
                    next(events.iter_encoded()).decode().removeprefix("data: ").strip()
                )
                assert connected["pending_elicitations"] == []
            finally:
                events.close()
            assert pending[0].event.is_set()
            assert pending[0].result is not None and pending[0].result.cancelled
            assert not resolve_pending("stopped", ElicitationResponse(value="late"))
            assert not pending[1].event.is_set()
            assert len(list_pending_events(other["conversation_id"])) == 1
        finally:
            remove_pending("stopped")
            remove_pending("other")

    def test_interrupt_marks_epoch_revoked(self, conv, client: FlaskClient):
        """Interrupt revokes workers queued under the current generation epoch."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True
        initial_seq = session.step_seq

        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": conv["session_id"]},
        )

        assert response.status_code == 200
        assert session.interrupted is True
        assert session.step_seq == initial_seq + 1

    def test_failed_step_preserves_generation_epoch(
        self, conv, client: FlaskClient, monkeypatch
    ):
        """A setup error does not revoke an existing tool worker's epoch."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 7
        session.interrupted = True
        monkeypatch.setattr(
            "gptme.server.api_v2_sessions.get_default_model", lambda: None
        )
        monkeypatch.setattr(
            "gptme.server.api_v2_sessions.Config.from_workspace",
            lambda **_kwargs: MagicMock(
                get_env=MagicMock(return_value=None),
                get_plugin_config=MagicMock(return_value=([], None)),
            ),
        )

        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/step",
            json={"session_id": conv["session_id"]},
        )

        assert response.status_code == 400
        assert session.step_seq == 7
        assert session.interrupted is True
        assert session.generating is False

    def test_interrupt_idle_session_does_not_poison_next_chain(
        self, conv, client: FlaskClient
    ):
        """An idempotent interrupt must not leave stale interrupt state."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        initial_seq = session.step_seq

        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": conv["session_id"]},
        )

        assert response.status_code == 200
        assert "already interrupted" in response.get_json()["message"].lower()
        assert session.interrupted is False
        assert session.step_seq == initial_seq

    def test_continuation_reservation_not_cleared_by_originating_step(
        self, conv, tmp_path, monkeypatch
    ):
        """Race 5: step() finally must not clear generating when a continuation reserved it.

        The tool worker increments step_seq (inside step_lock) before setting
        generating=True for the continuation. The originating step()'s finally
        captures step_seq at entry; a mismatch means the continuation took over
        and we must not clear its reservation.
        """
        # Keep this test's cwd isolated from siblings even if a nested helper chdirs.
        monkeypatch.chdir(tmp_path)

        from gptme.message import Message
        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None

        # step_seq=1 is the value set by the /step API handler before step() runs.
        # step() will snapshot my_step_seq=1 at entry.
        session.step_seq = 1
        session.generating = True

        def advance_seq_then_return(*args, **kwargs):
            """Simulate: tool continuation advanced step_seq to 2 inside step_lock."""
            with session.step_lock:
                session.step_seq += 1  # 1 → 2
            return iter([])  # no tokens; step() finds no tools, exits normally

        with (
            patch(
                "gptme.server.session_step._stream", side_effect=advance_seq_then_return
            ),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", return_value=[]),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch("gptme.server.session_step._try_auto_name_and_notify"),
            patch("gptme.server.session_step.start_cwd"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=None,
                    top_p=None,
                ),
            ),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            step(
                conversation_id=conv["conversation_id"],
                session=session,
                model="mock/model",
                workspace=tmp_path,
            )

        # step() captured my_step_seq=1 at entry; advance_seq_then_return bumped to 2.
        # The finally block must have seen 2 != 1 and skipped clearing generating.
        assert session.generating is True, (
            "Race 5: originating step() finally must not clear the "
            "continuation's generating reservation when step_seq advanced"
        )
        assert session.step_seq == 2

    def test_reply_commit_keeps_concurrent_resume_append(
        self, conv, client: FlaskClient, tmp_path, monkeypatch
    ):
        """A resume/A2A append that lands during generation survives the reply write.

        The step loads its LogManager before generating. A resume append writes
        the transcript while the step is still generating, so the step's reply
        commit must merge that append instead of rewriting the file from its
        pre-generation copy. The append runs under the real
        ``conversation_lock``, as the A2A route now does. TURN_POST hooks then
        run outside that lock, each seeing the previous hook's appended message.
        """
        from gptme.hooks import HookType
        from gptme.logmanager import LogManager
        from gptme.message import Message
        from gptme.server.session_step import step

        conversation_id = conv["conversation_id"]
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 1
        session.generating = True

        started = threading.Event()
        release = threading.Event()
        appended = threading.Event()

        def blocking_stream(*_args, **_kwargs):
            started.set()
            assert release.wait(timeout=10), "test did not release generation"
            yield "reply"

        hook_observations: list[tuple[bool, str]] = []

        def lock_is_free() -> bool:
            result: list[bool] = []

            def probe():
                lock = SessionManager.conversation_lock(conversation_id)
                acquired = lock.acquire(blocking=False)
                if acquired:
                    lock.release()
                result.append(acquired)

            thread = threading.Thread(target=probe)
            thread.start()
            thread.join(timeout=5)
            return result == [True]

        def hooks(hook_type, *_args, manager=None, **_kwargs):
            if hook_type != HookType.TURN_POST:
                return
            for content in ("first hook", "second hook"):
                hook_observations.append(
                    (lock_is_free(), manager.log.messages[-1].content)
                )
                yield Message("system", content)

        def resume_append():
            assert started.wait(timeout=10)
            with SessionManager.conversation_lock(conversation_id):
                LogManager.load(conversation_id, lock=False).append(
                    Message("user", "resume")
                )
            appended.set()
            release.set()

        with (
            patch("gptme.server.session_step._stream", side_effect=blocking_stream),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", side_effect=hooks),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch("gptme.server.session_step._try_auto_name_and_notify"),
            patch("gptme.server.session_step.start_cwd"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=None,
                    top_p=None,
                ),
            ),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            worker = threading.Thread(
                target=step,
                kwargs={
                    "conversation_id": conversation_id,
                    "session": session,
                    "model": "mock/model",
                    "workspace": tmp_path,
                    "step_seq": 1,
                },
                daemon=True,
            )
            resume = threading.Thread(target=resume_append, daemon=True)
            worker.start()
            resume.start()
            resume.join(timeout=15)
            worker.join(timeout=15)

        assert appended.is_set(), "resume append never ran"
        assert not worker.is_alive(), "step thread did not finish"

        contents = [
            message.content
            for message in LogManager.load(conversation_id, lock=False).log.messages
        ]
        assert "resume" in contents, f"resume append was dropped: {contents}"
        assert "reply" in contents, f"step reply missing: {contents}"
        # (lock free while the hook ran, newest message the hook saw)
        assert [free for free, _ in hook_observations] == [True, True]
        assert hook_observations[1][1] == "first hook"

    def test_generation_error_is_persisted_under_conversation_lock(
        self, conv, tmp_path, monkeypatch
    ):
        """The failure path writes with the same stale manager as the reply."""
        monkeypatch.chdir(tmp_path)

        from gptme.message import Message
        from gptme.server.session_step import step

        conversation_id = conv["conversation_id"]
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 1
        session.generating = True
        lock_free: list[bool] = []

        def persist(*_args):
            def probe():
                lock = SessionManager.conversation_lock(conversation_id)
                acquired = lock.acquire(blocking=False)
                if acquired:
                    lock.release()
                lock_free.append(acquired)

            thread = threading.Thread(target=probe)
            thread.start()
            thread.join(timeout=5)

        with (
            patch(
                "gptme.server.session_step._stream",
                side_effect=RuntimeError("provider failed"),
            ),
            patch("gptme.server.session_step._persist_generation_error", persist),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", return_value=[]),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch("gptme.server.session_step.start_cwd"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=None,
                    top_p=None,
                ),
            ),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            step(
                conversation_id=conversation_id,
                session=session,
                model="mock/model",
                workspace=tmp_path,
                step_seq=1,
            )

        assert lock_free == [False]

    def test_post_tool_checkpoint_preserves_task_continuation(self, conv):
        from gptme.logmanager import LogManager
        from gptme.message import Message
        from gptme.server.session_step import _compact_after_tool_results

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        manager = LogManager.load(conv["conversation_id"], lock=False)
        request = Message(
            "user",
            "Create a checkpoint",
            metadata={
                "compaction_checkpoint_view": "",
                "compaction_checkpoint_needs_continuation": True,
            },
        )
        with patch(
            "gptme.tools.autocompact.hook.autocompact_hook", return_value=[request]
        ):
            _compact_after_tool_results(manager, session, conv["conversation_id"])
        assert manager.log.messages[-1] == request
        assert session.checkpoint_needs_continuation is True

    @pytest.mark.parametrize("revoke_during_hook", [False, True])
    def test_revoked_tool_worker_cannot_set_checkpoint_continuation(
        self, conv, revoke_during_hook
    ):
        from gptme.logmanager import LogManager
        from gptme.message import Message
        from gptme.server.session_step import _compact_after_tool_results

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        manager = LogManager.load(conv["conversation_id"], lock=False)
        original_messages = list(manager.log.messages)
        session.step_seq = 1
        request = Message(
            "user",
            "Create a checkpoint",
            metadata={
                "compaction_checkpoint_view": "",
                "compaction_checkpoint_needs_continuation": True,
            },
        )

        def revoke():
            session.step_seq = 2
            # A replacement /step can already have cleared interrupted.
            session.interrupted = False

        def hook(*args, **kwargs):
            if revoke_during_hook:
                revoke()
            yield request

        if not revoke_during_hook:
            revoke()
        with patch("gptme.tools.autocompact.hook.autocompact_hook", side_effect=hook):
            _compact_after_tool_results(
                manager, session, conv["conversation_id"], step_seq=1
            )
        assert session.checkpoint_needs_continuation is False
        assert manager.log.messages == original_messages

    def test_interrupt_clears_checkpoint_continuation(self, conv, client):
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True
        session.checkpoint_needs_continuation = True
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 200
        assert session.checkpoint_needs_continuation is False

    # With auto-approval `echo` runs in a thread and may leave pending_tools first.
    @pytest.mark.usefixtures("manual_approval")
    @pytest.mark.parametrize("pending_tool", [False, True])
    @pytest.mark.parametrize("saved_request", [False, True])
    @pytest.mark.parametrize("replaced_during_naming", [False, True])
    def test_checkpoint_request_starts_normal_server_continuation(
        self,
        conv,
        tmp_path,
        monkeypatch,
        pending_tool,
        saved_request,
        replaced_during_naming,
    ):
        """A TURN_POST checkpoint request must not wait for another API call."""
        monkeypatch.chdir(tmp_path)

        from gptme.hooks import HookType
        from gptme.llm.models import get_model
        from gptme.message import Message
        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 1
        session.generating = True

        session.checkpoint_needs_continuation = pending_tool
        checkpoint_request = Message(
            "user",
            "Create a checkpoint with tools",
            metadata={
                "compaction_checkpoint_view": "",
                "compaction_checkpoint_needs_continuation": True,
            },
        )

        if saved_request:
            from gptme.logmanager import LogManager

            manager = LogManager.load(conv["conversation_id"], lock=False)
            manager.append(checkpoint_request)
            manager.write()

        def hooks(hook_type, *args, **kwargs):
            if pending_tool or saved_request:
                return []
            return [checkpoint_request] if hook_type == HookType.TURN_POST else []

        def auto_name(*args):
            if replaced_during_naming:
                with session.step_lock:
                    session.step_seq += 1
                    session.checkpoint_needs_continuation = True
                    session.generating = True

        # Not an allowlisted command: that would run before the test looks.
        with (
            patch(
                "gptme.server.session_step._stream",
                return_value=iter(
                    ["```shell\ntouch checkpoint\n```" if pending_tool else "done"]
                ),
            ),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", side_effect=hooks),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch(
                "gptme.server.session_step._try_auto_name_and_notify",
                side_effect=auto_name,
            ),
            patch("gptme.server.session_step.start_cwd"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=None,
                    top_p=None,
                ),
            ),
            patch("gptme.llm.models.get_model", return_value=get_model("gpt-4")),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
            patch(
                "gptme.server.session_step._start_step_thread", return_value=True
            ) as start_step,
        ):
            step(
                conversation_id=conv["conversation_id"],
                session=session,
                model="gpt-4",
                workspace=tmp_path,
                step_seq=1,
            )

        if replaced_during_naming:
            start_step.assert_not_called()
            assert session.step_seq == 2
            assert session.checkpoint_needs_continuation is True
            assert session.generating is True
            return
        if pending_tool:
            start_step.assert_not_called()
            assert session.pending_tools
            assert session.checkpoint_needs_continuation is True
            assert session.generating is False
            return
        start_step.assert_called_once()
        kwargs = start_step.call_args.kwargs
        assert kwargs["reserved"] is True
        assert kwargs["step_seq"] == 2
        assert session.step_seq == 2
        assert session.generating is True
        assert session.checkpoint_needs_continuation is (not saved_request)

    def test_failed_checkpoint_does_not_continue_next_user_turn(
        self, conv, tmp_path, monkeypatch
    ):
        """A model error must not carry checkpoint continuation into a new turn."""
        monkeypatch.chdir(tmp_path)

        from gptme.hooks import HookType
        from gptme.llm.models import get_model
        from gptme.logmanager import LogManager
        from gptme.message import Message
        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.step_seq = 1
        session.generating = True
        checkpoint_request = Message(
            "user",
            "Create a checkpoint with tools",
            metadata={
                "compaction_checkpoint_view": "",
                "compaction_checkpoint_needs_continuation": True,
            },
        )
        requested = False

        def hooks(hook_type, *args, **kwargs):
            nonlocal requested
            if hook_type == HookType.TURN_POST and not requested:
                requested = True
                return [checkpoint_request]
            return []

        with (
            patch(
                "gptme.server.session_step._stream",
                side_effect=[
                    iter(["task tool result received"]),
                    RuntimeError("checkpoint model failed"),
                    iter(["new user turn complete"]),
                ],
            ),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", side_effect=hooks),
            patch("gptme.server.session_step._try_auto_name_and_notify"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=None,
                    top_p=None,
                ),
            ),
            patch("gptme.llm.models.get_model", return_value=get_model("gpt-4")),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
            patch(
                "gptme.server.session_step._start_step_thread", return_value=True
            ) as start_step,
        ):
            step(conv["conversation_id"], session, "gpt-4", tmp_path, step_seq=1)
            start_step.assert_called_once()
            assert session.checkpoint_needs_continuation is True
            assert session.step_seq == 2

            # Run the dispatched checkpoint turn; its model call fails.
            step(conv["conversation_id"], session, "gpt-4", tmp_path, step_seq=2)
            assert session.last_error == "checkpoint model failed"
            assert session.generating is False
            start_step.reset_mock()

            manager = LogManager.load(conv["conversation_id"], lock=False)
            manager.append(Message("user", "A different task"))
            manager.write()
            session.step_seq = 3
            session.generating = True
            step(conv["conversation_id"], session, "gpt-4", tmp_path, step_seq=3)

            start_step.assert_not_called()
            assert session.checkpoint_needs_continuation is False
            assert session.generating is False

    def test_step_seq_passed_by_caller_not_sampled_in_thread(
        self, conv, tmp_path, monkeypatch
    ):
        """step() must use the caller-supplied step_seq, not sample session.step_seq.

        Race: a thread delayed between spawn and step_seq snapshot can see the epoch
        of a replacement step (if interrupt + /step ran while it was descheduled).
        The fix passes the epoch from the caller (captured under step_lock before
        dispatch) so the finally compare-and-clear uses the original epoch, not
        the replacement's.

        Scenario:
        - Route handler increments step_seq to 1 and spawns step() with step_seq=1.
        - Thread is delayed; interrupt fires (step_seq → 2), new /step starts (→ 3).
        - Thread finally runs step() with the passed step_seq=1.
        - session.step_seq is now 3; step() must NOT clear generating (3 != 1).
        """
        monkeypatch.chdir(tmp_path)

        from gptme.message import Message
        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None

        # Simulate the state AFTER interrupt+replacement: step_seq advanced to 3,
        # generating=True is held by the replacement step.
        session.step_seq = 3
        session.generating = True
        session.checkpoint_needs_continuation = True

        with (
            patch("gptme.server.session_step._stream", return_value=iter([])),
            patch("gptme.server.session_step.require_workspace_exists"),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step.trigger_hook", return_value=[]),
            patch(
                "gptme.server.session_step.prepare_messages",
                return_value=[Message("user", "test")],
            ),
            patch("gptme.server.session_step._try_auto_name_and_notify"),
            patch("gptme.server.session_step.start_cwd"),
            patch(
                "gptme.server.session_step.ChatConfig.load_or_create",
                return_value=MagicMock(
                    tool_format="markdown",
                    tools=None,
                    workspace=tmp_path,
                    max_tokens=None,
                    temperature=None,
                    top_p=None,
                ),
            ),
            patch("gptme.llm.models.set_default_model"),
            patch("gptme.model_attestation.record_runtime_selection"),
        ):
            # Pass step_seq=1: the original epoch captured under step_lock by the
            # route handler. The thread sees session.step_seq=3 (replacement), but
            # must use 1 as my_step_seq for the finally compare-and-clear.
            step(
                conversation_id=conv["conversation_id"],
                session=session,
                model="mock/model",
                workspace=tmp_path,
                step_seq=1,
            )

        # finally: session.step_seq (3) != my_step_seq (1) → must NOT clear generating.
        # Without the fix (step() sampled session.step_seq=3 inside the thread),
        # my_step_seq would have been 3 and generating would be False here.
        assert session.generating is True, (
            "Delayed-thread race: step() finally must not clear the replacement "
            "step's generating reservation when step_seq passed from caller != current"
        )
        assert session.step_seq == 3
        assert session.checkpoint_needs_continuation is True

    def test_setup_exit_does_not_clear_newer_reservation(
        self, conv, tmp_path, monkeypatch
    ):
        """Early-exit paths (workspace missing, no messages) must not clear a newer step's reservation.

        Race: step A is spawned (step_seq=1), descheduled during setup,
        step B interrupts + starts (step_seq=3, generating=True). When step A's
        thread wakes up and hits an early exit (e.g. workspace missing), it must
        compare step_seq before clearing generating, so it does not erase B's
        reservation.
        """
        monkeypatch.chdir(tmp_path)

        from gptme.server.session_step import step

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None

        # Simulate: replacement step B has taken over (step_seq=3, generating=True).
        session.step_seq = 3
        session.generating = True

        with (
            patch(
                "gptme.server.session_step.require_workspace_exists",
                side_effect=FileNotFoundError("workspace missing"),
            ),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step._persist_generation_error"),
            patch("gptme.server.session_step.SessionManager.add_event"),
        ):
            # Old step A calls step() with its original epoch (1).
            step(
                conversation_id=conv["conversation_id"],
                session=session,
                model="mock/model",
                workspace=tmp_path,
                step_seq=1,
            )

        # step_seq (3) != my_step_seq (1) → early exit must NOT have cleared generating.
        assert session.generating is True, (
            "Setup exit: step() workspace-missing early exit must not clear "
            "a newer step's generating reservation when step_seq advanced"
        )
        assert session.step_seq == 3


# --- Tool confirm endpoint tests ---


class TestToolConfirmEndpoint:
    """Test POST /api/v2/conversations/<id>/tool/confirm validation."""

    def test_missing_tool_id_and_action(self, conv, client: FlaskClient):
        """Confirm without tool_id and action returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "tool_id" in data["error"]

    def test_missing_action(self, conv, client: FlaskClient):
        """Confirm without action returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "session_id": conv["session_id"],
                "tool_id": "some-tool",
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "action is required"

    @pytest.mark.parametrize("bad_action", [["confirm"], {"confirm": True}, 0, False])
    def test_non_string_action(self, conv, client: FlaskClient, bad_action: object):
        """action must be a string before any pending-tool lookup."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "session_id": conv["session_id"],
                "tool_id": "some-tool",
                "action": bad_action,
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "action must be a string"

    @pytest.mark.parametrize(
        "whitespace_session_id",
        ["", "   ", "\t", "\n", "  \t\n  "],
    )
    def test_whitespace_session_id(
        self, conv, client: FlaskClient, whitespace_session_id: str
    ):
        """Whitespace-only session_id returns 400 in tool confirm endpoint."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "session_id": whitespace_session_id,
                "tool_id": "some-tool",
                "action": "confirm",
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "session_id" in data["error"]

    @pytest.mark.parametrize("bad_session_id", [["boom"], {"boom": 1}, 0, False])
    def test_non_string_session_id(
        self, conv, client: FlaskClient, bad_session_id: object
    ):
        """Optional session_id must still be a string when provided."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo test"),
        )

        try:
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": bad_session_id,
                    "tool_id": tool_id,
                    "action": "skip",
                },
            )
            assert response.status_code == 400
            data = response.get_json()
            assert data is not None
            assert data["error"] == "session_id must be a string"
        finally:
            session.pending_tools.pop(tool_id, None)

    @pytest.mark.parametrize("bad_tool_id", [["boom"], {"boom": 1}, 0, False])
    def test_non_string_tool_id(self, conv, client: FlaskClient, bad_tool_id: object):
        """tool_id must be a string before pending-tool lookup."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "session_id": conv["session_id"],
                "tool_id": bad_tool_id,
                "action": "skip",
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "tool_id must be a string"

    def test_tool_not_found_in_session(self, conv, client: FlaskClient):
        """Confirm with unknown tool_id in specific session returns 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "session_id": conv["session_id"],
                "tool_id": "nonexistent-tool",
                "action": "confirm",
            },
        )
        assert response.status_code == 404

    def test_tool_not_found_without_session(self, conv, client: FlaskClient):
        """Confirm without session_id, tool not found in any session, returns 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "tool_id": "nonexistent-tool",
                "action": "confirm",
            },
        )
        assert response.status_code == 404

    def test_unknown_action_checked_before_tool_lookup(self, conv, client: FlaskClient):
        """Unknown actions should return 400 before the tool_id lookup."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "tool_id": "nonexistent-tool",
                "action": "invalid_action",
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "unknown action" in data["error"].lower()

    def test_unknown_action(self, conv, client: FlaskClient):
        """Confirm with unknown action returns 400."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo test"),
        )

        try:
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": conv["session_id"],
                    "tool_id": tool_id,
                    "action": "invalid_action",
                },
            )
            assert response.status_code == 400
            data = response.get_json()
            assert data is not None
            assert "unknown action" in data["error"].lower()
        finally:
            session.pending_tools.pop(tool_id, None)

    def test_skip_loads_config_after_reserving_continuation(
        self, conv, client: FlaskClient
    ):
        """Skip captures model/workspace while holding the mutation lock."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "rm -rf /"),
        )
        lock = MagicMock()
        lock.__enter__.side_effect = lambda: setattr(lock, "held", True)
        lock.__exit__.side_effect = lambda *_: setattr(lock, "held", False)
        from gptme.config import ChatConfig
        from gptme.dirs import get_logs_dir

        cfg = ChatConfig(
            model="fresh/model", _logdir=get_logs_dir() / conv["conversation_id"]
        )

        def load_config(*_args, **_kwargs):
            lock.config_loaded_while_held = lock.held
            return cfg

        with (
            patch.object(SessionManager, "conversation_lock", return_value=lock),
            patch(
                "gptme.server.api_v2_sessions.ChatConfig.load_or_create",
                side_effect=load_config,
            ),
            patch(
                "gptme.server.api_v2_sessions._start_step_thread", return_value=True
            ) as start_step,
            patch("gptme.server.api_v2_sessions._append_and_notify"),
        ):
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": conv["session_id"],
                    "tool_id": tool_id,
                    "action": "skip",
                },
            )
        assert response.status_code == 200
        assert lock.config_loaded_while_held is True
        assert start_step.call_args.args[2] == "fresh/model"
        assert start_step.call_args.args[3] == cfg.workspace

    def test_skip_action(self, conv, client: FlaskClient):
        """Skip consumes the tool only after reserving its continuation."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        tool_exec = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "rm -rf /"),
        )
        session.pending_tools[tool_id] = tool_exec

        with (
            patch("gptme.server.api_v2_sessions._append_and_notify"),
            patch(
                "gptme.server.api_v2_sessions._start_step_thread", return_value=True
            ) as start_step,
            patch("gptme.server.api_v2_sessions.resolve_hook_confirmation") as resolve,
        ):
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": conv["session_id"],
                    "tool_id": tool_id,
                    "action": "skip",
                },
            )

        assert response.status_code == 200
        assert tool_id not in session.pending_tools
        assert tool_exec.status.value == "skipped"
        resolve.assert_called_once_with(tool_id, "skip", None)
        assert start_step.call_count == 1
        assert start_step.call_args.args[:2] == (conv["conversation_id"], session)
        assert start_step.call_args.kwargs == {
            "branch": "main",
            "reserved": True,
            "step_seq": session.step_seq,
            "max_tokens": None,
            "temperature": None,
            "top_p": None,
            "stream": None,
        }

    def test_skip_leaves_epoch_to_the_running_sibling_worker(
        self, conv, client: FlaskClient
    ):
        """Skip must not advance the epoch or reply while a sibling tool runs.

        A skip decides one tool call of the current turn; the executing sibling
        worker still owns the epoch and elects the turn's single continuation
        when it finishes. Advancing step_seq here left that worker on an older
        epoch, so it could never deliver its result, and the skip's own reply
        went out before the result was in the log.
        """
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        initial_step_seq = session.step_seq
        tool_id = str(uuid.uuid4())
        tool_exec = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo hi"),
            step_seq=initial_step_seq,
        )
        session.pending_tools[tool_id] = tool_exec
        session._executing_tools.add("running-sibling")
        session._executing_tool_epochs["running-sibling"] = initial_step_seq
        try:
            with (
                patch("gptme.server.api_v2_sessions._append_and_notify"),
                patch(
                    "gptme.server.api_v2_sessions._start_step_thread", return_value=True
                ) as start_step,
                patch("gptme.server.api_v2_sessions.resolve_hook_confirmation"),
            ):
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                    json={
                        "session_id": conv["session_id"],
                        "tool_id": tool_id,
                        "action": "skip",
                    },
                )
        finally:
            session._executing_tools.discard("running-sibling")
            session._executing_tool_epochs.pop("running-sibling", None)

        assert response.status_code == 200
        assert session.step_seq == initial_step_seq, (
            "skip resolves a tool call; it does not revoke the sibling's epoch"
        )
        assert start_step.call_count == 0, "the running sibling worker elects the reply"
        assert not session.generating

    def test_deferred_skip_publishes_approvals_to_other_viewers(
        self, conv, client: FlaskClient
    ):
        """A deferred skip must reach every viewer's approval card.

        Only the requesting viewer gets the HTTP ``pending_tools`` snapshot.
        A second viewer of the same conversation receives just the skip's
        ``message_added``, which does not update its approval card, so the
        remaining approvals stayed hidden there and only that viewer could
        resolve them. The snapshot therefore belongs on the shared stream.
        """
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        viewer = SessionManager.create_session(conv["conversation_id"])
        initial_step_seq = session.step_seq
        skipped_id = str(uuid.uuid4())
        pending_id = str(uuid.uuid4())
        session.pending_tools[skipped_id] = ToolExecution(
            tool_id=skipped_id,
            tooluse=ToolUse("bash", [], "echo hi"),
            step_seq=initial_step_seq,
        )
        session.pending_tools[pending_id] = ToolExecution(
            tool_id=pending_id,
            tooluse=ToolUse("bash", [], "echo bye"),
            step_seq=initial_step_seq,
        )
        session._executing_tools.add("running-sibling")
        session._executing_tool_epochs["running-sibling"] = initial_step_seq
        viewer_cursor = viewer.events_count
        try:
            with (
                patch("gptme.server.api_v2_sessions._append_and_notify"),
                patch(
                    "gptme.server.api_v2_sessions._start_step_thread", return_value=True
                ),
                patch("gptme.server.api_v2_sessions.resolve_hook_confirmation"),
            ):
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                    json={
                        "session_id": conv["session_id"],
                        "tool_id": skipped_id,
                        "action": "skip",
                    },
                )
        finally:
            session._executing_tools.discard("running-sibling")
            session._executing_tool_epochs.pop("running-sibling", None)

        assert response.status_code == 200
        body = cast(dict[str, Any], response.get_json())
        assert body["continuation_started"] is False
        assert [tool["tool_id"] for tool in body["pending_tools"]] == [pending_id]

        events, _ = viewer.read_events(viewer_cursor)
        snapshots = [event for event in events if event["type"] == "tool_state"]
        assert len(snapshots) == 1, "the other viewer needs the authoritative snapshot"
        from gptme.server.api_v2_common import ToolStateEvent

        snapshot = cast(ToolStateEvent, snapshots[0])
        assert [tool["tool_id"] for tool in snapshot["pending_tools"]] == [pending_id]

    def test_skip_preserves_tool_when_step_reserved_generation(
        self, conv, client: FlaskClient
    ):
        """A rejected skip remains retryable while another generation runs."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        tool_exec = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "rm -rf /"),
        )
        session.pending_tools[tool_id] = tool_exec
        session.generating = True

        with (
            patch("gptme.server.api_v2_sessions._append_and_notify") as append,
            patch("gptme.server.api_v2_sessions._start_step_thread") as start_step,
            patch("gptme.server.api_v2_sessions.resolve_hook_confirmation") as resolve,
        ):
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": conv["session_id"],
                    "tool_id": tool_id,
                    "action": "skip",
                },
            )

        assert response.status_code == 409
        assert session.pending_tools[tool_id] is tool_exec
        assert tool_exec.status.value == "pending"
        append.assert_not_called()
        start_step.assert_not_called()
        resolve.assert_not_called()

    def test_skip_releases_reservation_when_dispatch_fails(
        self, conv, client: FlaskClient
    ):
        """A failed continuation dispatch must not strand generating=True."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "rm -rf /"),
        )

        with (
            patch("gptme.server.api_v2_sessions._append_and_notify"),
            patch(
                "gptme.server.api_v2_sessions._start_step_thread",
                side_effect=RuntimeError("thread start failed"),
            ),
        ):
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": conv["session_id"],
                    "tool_id": tool_id,
                    "action": "skip",
                },
            )

        assert response.status_code == 500
        assert session.generating is False
        assert session.generating_since is None

    def test_edit_requires_content(self, conv, client: FlaskClient):
        """Edit action without content returns 400."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("shell", [], "echo old"),
        )

        try:
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": conv["session_id"],
                    "tool_id": tool_id,
                    "action": "edit",
                    # content intentionally omitted
                },
            )
            assert response.status_code == 400
            data = response.get_json()
            assert data is not None
            assert "content" in data["error"].lower()
        finally:
            session.pending_tools.pop(tool_id, None)

    @pytest.mark.parametrize(
        ("tooluse", "editable"),
        [
            (ToolUse("shell", [], "ls"), True),
            (ToolUse("patch", ["a.txt"], "<<<<<<< ORIGINAL"), True),
            (ToolUse("gh", ["repo", "view", "acme/prod"], ""), False),
            (ToolUse("shell", None, None, kwargs={"command": "ls"}), False),
        ],
        ids=["shell", "patch", "gh", "native"],
    )
    def test_pending_dict_says_whether_edit_is_accepted(self, tooluse, editable):
        """tool_pending carries the verdict POST /tool/confirm gives an edit (#7261)."""
        pending = ToolExecution(tool_id="t", tooluse=tooluse).to_pending_dict()
        assert pending["tooluse"]["editable"] is editable

    def test_edit_rejects_native_kwargs_call(self, conv, client: FlaskClient):
        """Edit on a native call returns 400 instead of running the original kwargs."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("shell", None, None, kwargs={"command": "echo original"}),
        )

        try:
            with (
                patch("gptme.server.api_v2_sessions.start_tool_execution") as start,
                patch(
                    "gptme.server.api_v2_sessions.resolve_hook_confirmation"
                ) as resolve,
            ):
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                    json={
                        "session_id": conv["session_id"],
                        "tool_id": tool_id,
                        "action": "edit",
                        "content": "echo edited",
                    },
                )
            assert response.status_code == 400
            data = response.get_json()
            assert data is not None
            assert "native" in data["error"].lower()
            start.assert_not_called()
            resolve.assert_not_called()
            assert tool_id in session.pending_tools
        finally:
            session.pending_tools.pop(tool_id, None)

    @pytest.mark.parametrize(
        "tooluse",
        [
            # ```gh repo delete acme/prod --yes``` puts the whole command in args,
            # and the gh tool runs args before content (#7210).
            ToolUse("gh", ["repo", "delete", "acme/prod", "--yes"], ""),
            # Tools nobody has checked are refused too, even with a content body.
            ToolUse("gh", [], "gh repo delete acme/prod --yes"),
            ToolUse("hashline_edit", ["a.txt"], "[a.txt#tag]\nPUT 1.=1:\n+x"),
        ],
        ids=["gh-args", "gh-content", "unlisted-tool"],
    )
    def test_edit_rejects_tool_that_ignores_content(
        self, conv, client: FlaskClient, tooluse
    ):
        """Edit on a text-format call the tool would not run from content returns 400."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(tool_id=tool_id, tooluse=tooluse)

        try:
            with (
                patch("gptme.server.api_v2_sessions.start_tool_execution") as start,
                patch(
                    "gptme.server.api_v2_sessions.resolve_hook_confirmation"
                ) as resolve,
            ):
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                    json={
                        "session_id": conv["session_id"],
                        "tool_id": tool_id,
                        "action": "edit",
                        "content": "gh repo view acme/prod",
                    },
                )
            assert response.status_code == 400
            data = response.get_json()
            assert data is not None
            assert f"{tooluse.tool} calls" in data["error"]
            start.assert_not_called()
            resolve.assert_not_called()
            assert tool_id in session.pending_tools
        finally:
            session.pending_tools.pop(tool_id, None)

    def test_tool_confirm_openapi_description_matches_editable_allowlist(self):
        """OpenAPI docs for ToolConfirmRequest.content name the exact editable allowlist."""
        from gptme.server.api_v2_common import _CONTENT_EDITABLE_TOOLS
        from gptme.server.openapi_docs import ToolConfirmRequest

        description = ToolConfirmRequest.model_fields["content"].description or ""
        assert "tools that run args rather than content" not in description
        for tool in sorted(_CONTENT_EDITABLE_TOOLS):
            assert tool in description
        assert "native tool calls" in description
        assert "all other tools" in description

    @pytest.mark.parametrize(
        ("tooluse", "edited"),
        [
            (ToolUse("shell", [], "touch ORIGINAL"), "touch EDITED"),
            (ToolUse("ipython", [], "print(1)"), "print(2)"),
            (ToolUse("save", ["a.txt"], "old\n"), "new\n"),
            (ToolUse("patch", ["a.txt"], "<<<<<<< ORIGINAL"), "<<<<<<< ORIGINAL\n"),
        ],
        ids=["shell", "ipython", "save", "patch"],
    )
    def test_edit_runs_content_of_tool_that_reads_it(
        self, conv, client: FlaskClient, tooluse, edited
    ):
        """Tools that run their content still execute the edited content."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(tool_id=tool_id, tooluse=tooluse)

        try:
            with (
                patch("gptme.server.api_v2_sessions.start_tool_execution") as start,
                patch("gptme.server.api_v2_sessions.resolve_hook_confirmation"),
            ):
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                    json={
                        "session_id": conv["session_id"],
                        "tool_id": tool_id,
                        "action": "edit",
                        "content": edited,
                    },
                )
            assert response.status_code == 200, response.get_json()
            start.assert_called_once()
            ran = start.call_args.args[3]
            assert (ran.tool, ran.args, ran.content) == (
                tooluse.tool,
                tooluse.args,
                edited,
            )
        finally:
            session.pending_tools.pop(tool_id, None)
            session.handled_tools.pop(tool_id, None)

    def test_auto_with_invalid_count(self, conv, client: FlaskClient):
        """Auto action with count <= 0 returns 400."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo test"),
        )

        try:
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                json={
                    "session_id": conv["session_id"],
                    "tool_id": tool_id,
                    "action": "auto",
                    "count": 0,
                },
            )
            assert response.status_code == 400
            data = response.get_json()
            assert data is not None
            assert "count" in data["error"].lower()
        finally:
            session.pending_tools.pop(tool_id, None)

    def test_session_not_found(self, conv, client: FlaskClient):
        """Confirm with nonexistent session_id returns 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
            json={
                "session_id": "nonexistent",
                "tool_id": "some-tool",
                "action": "confirm",
            },
        )
        assert response.status_code == 404

    def test_find_tool_across_sessions(self, conv, client: FlaskClient):
        """Without session_id, finds tool across all sessions for conversation."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo cross-session"),
        )

        try:
            with (
                patch("gptme.server.api_v2_sessions.start_tool_execution"),
                patch("gptme.server.api_v2_sessions.resolve_hook_confirmation"),
            ):
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/tool/confirm",
                    json={
                        # No session_id — should find tool by scanning sessions
                        "tool_id": tool_id,
                        "action": "confirm",
                    },
                )

            assert response.status_code == 200
        finally:
            session.pending_tools.pop(tool_id, None)


# --- Concurrent tool confirmation tests (issue #3479) ---


class TestConcurrentToolConfirmation:
    """Regression tests for #3479: concurrent non-auto-confirm tool confirmation
    must not trigger the continuation step before all tool threads finish writing."""

    def test_executing_tools_field_exists(self, conv, client: FlaskClient):
        """ConversationSession has _executing_tools set, initially empty."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        assert hasattr(session, "_executing_tools")
        assert len(session._executing_tools) == 0

    def test_no_premature_step_with_concurrent_confirmations(
        self, conv, client: FlaskClient
    ):
        """Fast tool must not trigger continuation while slow tool is still writing.

        Simulates issue #3479: two non-auto-confirm tools confirmed simultaneously.
        The fast tool finishes first; without the _executing_tools guard it would
        see pending_tools empty and fire _start_step_thread prematurely, before the
        slow tool has written its output.
        """
        from gptme.config import ChatConfig
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None

        tool1_id = str(uuid.uuid4())
        tool2_id = str(uuid.uuid4())

        # slow_can_proceed gates tool2's write — held until we release it
        slow_can_proceed = threading.Event()

        step_calls: list[dict] = []

        def mock_start_step(conv_id, sess, *args, **kwargs):
            # Record whether slow tool is still in _executing_tools
            step_calls.append(
                {
                    "tool2_still_executing": tool2_id in sess._executing_tools,
                }
            )
            return True

        def make_execute(delay_event: threading.Event | None):
            """Return a tooluse.execute side-effect that optionally waits."""

            def execute(log, workspace, on_result_message=None):
                if delay_event is not None:
                    delay_event.wait(timeout=5)
                return []

            return execute

        # Register two tools: tool1 (fast), tool2 (slow — waits for slow_can_proceed)
        tool1_exec = ToolExecution(
            tool_id=tool1_id,
            tooluse=ToolUse("bash", [], "echo fast"),
            auto_confirm=False,
        )
        tool2_exec = ToolExecution(
            tool_id=tool2_id,
            tooluse=ToolUse("bash", [], "echo slow"),
            auto_confirm=False,
        )
        session.pending_tools[tool1_id] = tool1_exec
        session.pending_tools[tool2_id] = tool2_exec

        tool1_exec.tooluse = MagicMock(
            tool="bash",
            args=[],
            content="echo fast",
            call_id=tool1_id,
        )
        tool1_exec.tooluse.execute = make_execute(None)

        tool2_exec.tooluse = MagicMock(
            tool="bash",
            args=[],
            content="echo slow",
            call_id=tool2_id,
        )
        tool2_exec.tooluse.execute = make_execute(slow_can_proceed)

        chat_config = ChatConfig(model="mock/model")

        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step.LogManager.load",
                return_value=MagicMock(
                    log=MagicMock(messages=[]),
                    workspace=MagicMock(),
                ),
            ),
            patch("gptme.server.session_step._append_and_notify"),
            patch(
                "gptme.server.session_step._start_step_thread",
                side_effect=mock_start_step,
            ),
        ):
            # Confirm both tools concurrently (same as the UI "confirm all" action)
            t1 = start_tool_execution(
                conv["conversation_id"],
                session,
                tool1_id,
                None,
                "mock/model",
                chat_config,
                branch="main",
            )
            t2 = start_tool_execution(
                conv["conversation_id"],
                session,
                tool2_id,
                None,
                "mock/model",
                chat_config,
                branch="main",
            )

            # Let tool1 finish immediately (it doesn't wait)
            # Give it time to run and see if it tries to start the step
            t1.join(timeout=2)

            # Verify tool1 did NOT trigger the step (tool2 is still "executing")
            assert step_calls == [], (
                "Fast tool triggered step continuation before slow tool finished writing"
            )

            # Now let tool2 proceed to write its result
            slow_can_proceed.set()
            t2.join(timeout=5)

        # After both threads finish, exactly one step trigger should have fired
        assert len(step_calls) == 1, (
            f"Expected exactly 1 step trigger, got {len(step_calls)}"
        )
        # And at that point, tool2 must have already been removed from _executing_tools
        assert not step_calls[0]["tool2_still_executing"], (
            "Step was triggered while tool2 was still in _executing_tools"
        )
        # Both sets are clean
        assert len(session._executing_tools) == 0
        assert len(session.pending_tools) == 0

    def test_interrupt_suppresses_tool_continuation(self, conv, client: FlaskClient):
        """A tool already executing when interrupted must not continue the loop."""
        from gptme.config import ChatConfig
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        started = threading.Event()
        finish = threading.Event()

        def execute(*args, **kwargs):
            started.set()
            finish.wait(timeout=5)
            return []

        tooluse = MagicMock(tool="bash", args=[], content="echo slow", call_id=tool_id)
        tooluse.execute = execute
        tool_exec = ToolExecution(
            tool_id=tool_id,
            tooluse=tooluse,
            auto_confirm=True,
        )
        session.pending_tools[tool_id] = tool_exec
        session.generating = True
        session.step_seq = 1

        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step.LogManager.load",
                return_value=MagicMock(
                    log=MagicMock(messages=[]), workspace=MagicMock()
                ),
            ),
            patch("gptme.server.session_step._append_and_notify"),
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
            assert started.wait(timeout=2)

            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
                json={"session_id": conv["session_id"]},
            )
            assert response.status_code == 200
            finish.set()
            thread.join(timeout=5)

        assert not thread.is_alive()
        start_step.assert_not_called()
        assert session.generating is False

    @pytest.mark.parametrize("race", ["register", "answer"])
    def test_interrupt_elicitation_races_revoke_tool_continuation(
        self, conv, client: FlaskClient, race: str
    ):
        """Registration/answer races cannot preserve the stopped tool's epoch."""
        from gptme.config import ChatConfig
        from gptme.hooks.elicitation import ElicitationRequest, ElicitationResponse
        from gptme.hooks.server_elicit import (
            cancel_pending,
            list_pending_events,
            resolve_pending,
            server_elicit_hook,
        )
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        tool_id = str(uuid.uuid4())
        started = threading.Event()
        register = threading.Event()
        emitted = threading.Event()
        finish = threading.Event()
        results = []
        elicit_ids = []

        def execute(*args, **kwargs):
            started.set()
            assert register.wait(timeout=5)
            results.append(server_elicit_hook(ElicitationRequest("text", "Question?")))
            assert finish.wait(timeout=5)
            return []

        def publish(_conversation_id, event):
            if event["type"] == "elicit_pending":
                elicit_ids.append(event["elicit_id"])
                emitted.set()

        def snapshot_then_register(conversation_id):
            snapshot = list_pending_events(conversation_id)
            assert snapshot == []
            register.set()
            assert emitted.wait(timeout=5)
            return snapshot

        def answer_then_cancel(conversation_id):
            assert resolve_pending(elicit_ids[0], ElicitationResponse.text("accepted"))
            return cancel_pending(conversation_id)

        tooluse = MagicMock(tool="bash", args=[], content="ask", call_id=tool_id)
        tooluse.execute = execute
        session.pending_tools[tool_id] = ToolExecution(
            tool_id=tool_id, tooluse=tooluse, auto_confirm=True
        )
        session.generating = False  # An executing tool alone must count as active.
        session.step_seq = 7
        target = "gptme.server.api_v2_sessions."
        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step._compact_after_tool_results"),
            patch.object(SessionManager, "add_event", side_effect=publish),
            patch("gptme.server.session_step._start_step_thread") as start_step,
            patch(
                target + "list_pending_elicitations",
                side_effect=snapshot_then_register
                if race == "register"
                else list_pending_events,
            ),
            patch(
                target + "cancel_pending_elicitations",
                side_effect=answer_then_cancel if race == "answer" else cancel_pending,
            ),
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
            try:
                assert started.wait(timeout=2)
                if race == "answer":
                    register.set()
                    assert emitted.wait(timeout=2)
                response = client.post(
                    f"/api/v2/conversations/{conv['conversation_id']}/interrupt",
                    json={"session_id": conv["session_id"]},
                )
                assert response.status_code == 200
                assert response.get_json()["message"] == "Interrupted"
                assert session.interrupted
                assert session.step_seq == 8
            finally:
                register.set()
                finish.set()
                cancel_pending(conv["conversation_id"])
                thread.join(timeout=5)
            assert not thread.is_alive()
            start_step.assert_not_called()

        assert len(results) == 1 and results[0] is not None
        assert results[0].cancelled is (race == "register")
        if race == "answer":
            assert results[0].value == "accepted"
        assert list_pending_events(conv["conversation_id"]) == []

    def test_stale_worker_does_not_clear_new_step_reservation(
        self, conv, client: FlaskClient
    ):
        """A stale worker cannot release generating owned by a newer epoch."""
        from gptme.config import ChatConfig
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True
        session.step_seq = 4

        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch("gptme.server.session_step._start_step_thread"),
        ):
            # No pending tool forces the worker's reservation-release path.
            thread = start_tool_execution(
                conv["conversation_id"],
                session,
                "already-removed",
                None,
                "mock/model",
                ChatConfig(model="mock/model"),
                reserved=True,
            )
            # Simulate a newer /step taking ownership before this worker runs.
            with session.step_lock:
                session.step_seq += 1
                session.generating = True
            thread.join(timeout=5)

        assert not thread.is_alive()
        assert session.generating is True

    def test_reserved_tool_dispatch_failure_releases_generation(
        self, conv, client: FlaskClient
    ):
        """A thread-start failure cannot strand a reserved rerun slot."""
        from gptme.config import ChatConfig
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True
        session.step_seq = 3

        with (
            patch(
                "gptme.server.session_step.threading.Thread",
                side_effect=RuntimeError("thread start failed"),
            ),
            pytest.raises(RuntimeError, match="thread start failed"),
        ):
            start_tool_execution(
                conv["conversation_id"],
                session,
                "tool",
                None,
                "mock/model",
                ChatConfig(model="mock/model"),
                reserved=True,
            )

        assert session.generating is False
        assert session.generating_since is None

    def test_completion_bookkeeping_finishes_before_continuation(
        self, conv, client: FlaskClient
    ):
        """The final execution claim covers completion events and result writes."""
        from gptme.config import ChatConfig
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None

        tool_id = str(uuid.uuid4())
        tool_exec = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo done"),
            auto_confirm=False,
        )
        tool_exec.tooluse = MagicMock(
            tool="bash", args=[], content="echo done", call_id=tool_id
        )
        tool_exec.tooluse.execute = lambda *args, **kwargs: []
        session.pending_tools[tool_id] = tool_exec

        timing_entered = threading.Event()
        allow_timing = threading.Event()
        step_calls: list[bool] = []

        real_add_event = SessionManager.add_event

        def blocking_completion(conversation_id, event):
            if event.get("type") == "tool_complete":
                timing_entered.set()
                assert tool_id in session._executing_tools
                allow_timing.wait(timeout=5)
            return real_add_event(conversation_id, event)

        chat_config = ChatConfig(model="mock/model")
        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step.LogManager.load",
                return_value=MagicMock(
                    log=MagicMock(messages=[]), workspace=MagicMock()
                ),
            ),
            patch("gptme.server.session_step._append_and_notify"),
            patch.object(SessionManager, "add_event", side_effect=blocking_completion),
            patch(
                "gptme.server.session_step._start_step_thread",
                side_effect=lambda *args, **kwargs: step_calls.append(True),
            ),
        ):
            thread = start_tool_execution(
                conv["conversation_id"],
                session,
                tool_id,
                None,
                "mock/model",
                chat_config,
                branch="main",
            )
            assert timing_entered.wait(timeout=5)
            assert step_calls == []
            assert tool_id in session._executing_tools
            allow_timing.set()
            thread.join(timeout=5)

        assert not thread.is_alive()
        assert step_calls == [True]
        assert session._executing_tools == set()

    def test_post_tool_compaction_holds_conversation_lock(
        self, conv, client: FlaskClient
    ):
        """Post-tool compaction must serialize on conversation_lock."""
        from gptme.config import ChatConfig
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None

        tool_id = str(uuid.uuid4())
        tool_exec = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo done"),
            auto_confirm=False,
        )
        tool_exec.tooluse = MagicMock(
            tool="bash", args=[], content="echo done", call_id=tool_id
        )
        tool_exec.tooluse.execute = lambda *args, **kwargs: []
        session.pending_tools[tool_id] = tool_exec

        held_during_compact: list[bool] = []

        def capturing_compact(manager, session_obj, conversation_id, **kwargs):
            lock = SessionManager.conversation_lock(conversation_id)
            contended = threading.Event()

            def probe() -> None:
                got = lock.acquire(blocking=False)
                if got:
                    lock.release()
                else:
                    contended.set()

            probe_thread = threading.Thread(target=probe)
            probe_thread.start()
            probe_thread.join(timeout=5)
            held_during_compact.append(contended.is_set())

        chat_config = ChatConfig(model="mock/model")
        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step.LogManager.load",
                return_value=MagicMock(
                    log=MagicMock(messages=[]), workspace=MagicMock()
                ),
            ),
            patch("gptme.server.session_step._append_and_notify"),
            patch("gptme.server.session_step._start_step_thread"),
            patch(
                "gptme.server.session_step._compact_after_tool_results",
                side_effect=capturing_compact,
            ),
        ):
            thread = start_tool_execution(
                conv["conversation_id"],
                session,
                tool_id,
                None,
                "mock/model",
                chat_config,
                branch="main",
            )
            thread.join(timeout=5)

        assert not thread.is_alive()
        assert held_during_compact == [True]

    def test_claim_released_when_setup_raises_before_execution(
        self, conv, client: FlaskClient
    ):
        """A failure between claiming the tool and entering the execute block
        must still release the claim.

        The claim is added under conversation_lock, but the try/finally that
        releases it starts further down. If anything in between raises — most
        plausibly add_event, which iterates sessions and trims their event
        buffers — the tool id would be stranded in _executing_tools forever.
        Nothing else ever clears that set and the continuation gate requires it
        to be empty, so every later tool in this session would silently stop
        producing an assistant reply.
        """
        from gptme.config import ChatConfig
        from gptme.server.session_step import start_tool_execution

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None

        tool_id = str(uuid.uuid4())
        tool_exec = ToolExecution(
            tool_id=tool_id,
            tooluse=ToolUse("bash", [], "echo hi"),
            auto_confirm=False,
        )
        session.pending_tools[tool_id] = tool_exec
        tool_exec.tooluse = MagicMock(
            tool="bash", args=[], content="echo hi", call_id=tool_id
        )
        tool_exec.tooluse.execute = lambda *a, **kw: []

        real_add_event = SessionManager.add_event

        def failing_add_event(conversation_id, event):
            # Fail exactly on the setup-phase event, after the claim is taken
            # but before the execute try/finally is entered.
            if event.get("type") == "tool_executing":
                raise RuntimeError("event bus exploded")
            return real_add_event(conversation_id, event)

        chat_config = ChatConfig(model="mock/model")

        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step.LogManager.load",
                return_value=MagicMock(
                    log=MagicMock(messages=[]), workspace=MagicMock()
                ),
            ),
            patch("gptme.server.session_step._append_and_notify"),
            patch("gptme.server.session_step._start_step_thread"),
            patch.object(SessionManager, "add_event", staticmethod(failing_add_event)),
        ):
            thread = start_tool_execution(
                conv["conversation_id"],
                session,
                tool_id,
                None,
                "mock/model",
                chat_config,
                branch="main",
            )
            thread.join(timeout=5)

        assert tool_id not in session._executing_tools, (
            "Tool claim was stranded in _executing_tools after a setup failure — "
            "the session can never start another continuation step"
        )
        assert len(session._executing_tools) == 0


# --- Rerun endpoint tests ---


class TestRerunEndpoint:
    """Test POST /api/v2/conversations/<id>/rerun."""

    def test_missing_session_id(self, conv, client: FlaskClient):
        """Rerun without session_id returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/rerun",
            json={},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "session_id" in data["error"]

    def test_invalid_session_id(self, conv, client: FlaskClient):
        """Rerun with nonexistent session returns 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/rerun",
            json={"session_id": "nonexistent"},
        )
        assert response.status_code == 404

    @pytest.mark.parametrize("bad_session_id", [["boom"], {"boom": 1}, 0, False])
    def test_non_string_session_id(
        self, conv, client: FlaskClient, bad_session_id: object
    ):
        """Rerun must reject non-string session_id values with 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/rerun",
            json={"session_id": bad_session_id},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "session_id must be a string"

    @pytest.mark.parametrize(
        "whitespace_id",
        ["   ", "\t", "\n", " \t\n "],
    )
    def test_whitespace_only_session_id(
        self, conv, client: FlaskClient, whitespace_id: str
    ):
        """Whitespace-only session_id should be rejected with 400, not 404."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/rerun",
            json={"session_id": whitespace_id},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "session_id is required"

    def test_rerun_while_generating(self, conv, client: FlaskClient):
        """Rerun while generation in progress returns 409."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.generating = True

        try:
            response = client.post(
                f"/api/v2/conversations/{conv['conversation_id']}/rerun",
                json={"session_id": conv["session_id"]},
            )
            assert response.status_code == 409
        finally:
            session.generating = False

    def test_rerun_unknown_saved_tool_is_skipped(self, conv, client: FlaskClient):
        """A saved chat.tools entry naming an unknown tool is skipped on resume.

        Conversations made by an older release can save a tool name that no
        longer exists; resuming them must not fail on it (it still fails for a
        name typed with --tools).
        """
        from gptme.config import ChatConfig
        from gptme.dirs import get_logs_dir

        logdir = get_logs_dir() / conv["conversation_id"]
        chat_config = ChatConfig.load_or_create(logdir)
        chat_config.tools = ["nosuch"]
        chat_config.save()

        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/rerun",
            json={"session_id": conv["session_id"]},
        )
        # Past the tool setup, on to the next check: nothing to rerun yet.
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "nosuch" not in data["error"]
        assert "no assistant message" in data["error"].lower()

    def test_rerun_no_assistant_message(self, conv, client: FlaskClient):
        """Rerun with no assistant message returns 400."""
        # The conversation was just created with only a system message
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/rerun",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "no assistant message" in data["error"].lower()

    def test_rerun_no_tool_uses_in_message(self, conv, client: FlaskClient):
        """Rerun with assistant message that has no tool uses returns 400."""
        conversation_id = conv["conversation_id"]

        # Add a user message
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "Hello"},
        )
        # Add an assistant message with no tool uses
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "assistant", "content": "Hi there! How can I help?"},
        )

        response = client.post(
            f"/api/v2/conversations/{conversation_id}/rerun",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "no tool uses" in data["error"].lower()

    @pytest.mark.usefixtures("manual_approval")
    def test_rerun_with_tool_uses(self, conv, client: FlaskClient):
        """Rerun with assistant message containing tool uses creates pending tools."""
        conversation_id = conv["conversation_id"]

        # Add a user message
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "user", "content": "List files"},
        )
        # Add an assistant message with a tool use (bash codeblock)
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={
                "role": "assistant",
                "content": "Let me list the files:\n```shell\nls -la\n```",
            },
        )

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        initial_pending = len(session.pending_tools)

        try:
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/rerun",
                json={"session_id": conv["session_id"]},
            )

            assert response.status_code == 200
            data = response.get_json()
            assert data is not None
            assert data["status"] == "ok"
            assert "re-running" in data["message"].lower()
            assert "tool_ids" in data
            assert len(data["tool_ids"]) > initial_pending

            # Regression: rerun-created ToolExecutions must carry the
            # originating assistant message's timestamp so execution can
            # rebind provenance and associate results with the correct call.
            for tool_id in data["tool_ids"]:
                tool_exec = session.pending_tools[tool_id]
                assert tool_exec.assistant_msg_timestamp is not None
        finally:
            session.pending_tools.clear()

    @pytest.mark.usefixtures("manual_approval")
    def test_rerun_initializes_tools_before_taking_locks(
        self, conv: dict[str, str], client: FlaskClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gptme import tools

        conversation_id = conv["conversation_id"]
        url = f"/api/v2/conversations/{conversation_id}"
        added = client.post(
            url, json={"role": "assistant", "content": "```shell\necho hi\n```"}
        )
        assert added.status_code == 200

        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        conversation_lock = SessionManager.conversation_lock(conversation_id)
        init_tools = tools.init_tools
        lock_states: list[tuple[bool, bool]] = []

        def check_locks() -> None:
            conversation_free = conversation_lock.acquire(blocking=False)
            if conversation_free:
                conversation_lock.release()
            step_free = session.step_lock.acquire(blocking=False)
            if step_free:
                session.step_lock.release()
            lock_states.append((conversation_free, step_free))

        def verify_unlocked(tool_names: list[str] | None = None) -> None:
            # The conversation lock is reentrant; probe it on another thread.
            probe = threading.Thread(target=check_locks, daemon=True)
            probe.start()
            probe.join(timeout=2)
            assert not probe.is_alive()
            init_tools(tool_names)

        monkeypatch.setattr(tools, "init_tools", verify_unlocked)
        try:
            response = client.post(
                f"{url}/rerun", json={"session_id": conv["session_id"]}
            )
            assert response.status_code == 200
            assert lock_states == [(True, True)]
        finally:
            session.pending_tools.clear()

    @pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed"])
    def test_rerun_config_snapshot_before_parsing(
        self, client: FlaskClient, monkeypatch: pytest.MonkeyPatch, changed: bool
    ) -> None:
        from gptme import tools
        from gptme.config import ChatConfig
        from gptme.dirs import get_logs_dir
        from gptme.logmanager import LogManager
        from gptme.message import Message

        conversation_id = f"test-rerun-snapshot-{uuid.uuid4().hex[:8]}"
        logdir = get_logs_dir() / conversation_id
        assistant_text = "Ordinary assistant metadata."
        manager = LogManager.load(
            logdir=logdir,
            initial_msgs=[Message("assistant", assistant_text)],
            create=True,
        )
        manager.write()
        workspace = logdir / "workspace"
        workspace.mkdir(exist_ok=True)
        ChatConfig(
            _logdir=logdir,
            workspace=workspace,
            name="First name",
            tool_format="markdown",
        ).save()

        session = SessionManager.create_session(conversation_id)
        parser = MagicMock(return_value=iter(()))
        monkeypatch.setattr(ToolUse, "iter_from_content", parser)

        def update_name() -> None:
            with SessionManager.conversation_lock(conversation_id), session.step_lock:
                current = ChatConfig.from_logdir(logdir, create_workspace=False)
                dataclasses.replace(current, name="Second name").save()

        def initialize(_: list[str] | None = None) -> None:
            if changed:
                writer = threading.Thread(target=update_name, daemon=True)
                writer.start()
                writer.join(timeout=2)
                assert not writer.is_alive(), "tool initialization held a writer lock"

        initializer = MagicMock(side_effect=initialize)
        monkeypatch.setattr(tools, "init_tools", initializer)

        response = client.post(
            f"/api/v2/conversations/{conversation_id}/rerun",
            json={"session_id": session.id},
        )
        initializer.assert_called_once()
        assert not session.pending_tools
        if changed:
            assert ChatConfig.from_logdir(logdir).name == "Second name"
            assert response.status_code == 409
            assert response.get_json() == {
                "error": "Conversation config changed while preparing rerun; retry the request",
                "retry": True,
            }
            parser.assert_not_called()
        else:
            assert response.status_code == 400
            assert response.get_json() == {
                "error": "No tool uses found in the last assistant message"
            }
            parser.assert_called_once_with(
                assistant_text, tool_format_override="markdown"
            )

    def test_rerun_previews_project_mcp_server(
        self, conv, client: FlaskClient, tmp_path: Path
    ):
        """The preview uses the workspace config, as the tool worker does."""
        from gptme.config import ChatConfig
        from gptme.dirs import get_logs_dir

        conversation_id = conv["conversation_id"]
        (tmp_path / "gptme.toml").write_text(
            "[mcp]\nenabled = true\n"
            '[[mcp.servers]]\nname = "repo"\ncommand = "repo-cmd"\n'
        )
        logdir = get_logs_dir() / conversation_id
        chat_config = ChatConfig.from_logdir(logdir)
        dataclasses.replace(chat_config, workspace=tmp_path).save()
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "assistant", "content": "```mcp\nload repo\n```"},
        )
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        try:
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/rerun",
                json={"session_id": session.id},
            )
            assert response.status_code == 200
            (pending,) = session.pending_tools.values()
            header = pending.to_pending_dict()["tooluse"]["confirmation_header"]
            assert "Source: project config (gptme.toml)" in header
            assert "Command: repo-cmd" in header
        finally:
            session.pending_tools.clear()

    @pytest.mark.usefixtures("manual_approval")
    def test_rerun_replaces_pending_approvals(self, conv, client: FlaskClient):
        """A second rerun must not leave approvals from two turns live."""
        conversation_id = conv["conversation_id"]
        client.post(
            f"/api/v2/conversations/{conversation_id}",
            json={"role": "assistant", "content": "```shell\npwd\n```"},
        )
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        url = f"/api/v2/conversations/{conversation_id}/rerun"
        first = client.post(url, json={"session_id": session.id})
        assert first.status_code == 200
        old = set(session.pending_tools)
        try:
            second = client.post(url, json={"session_id": session.id})
            assert second.status_code == 200
            assert set(session.pending_tools) == set(second.get_json()["tool_ids"])
            assert old.isdisjoint(session.pending_tools)
        finally:
            session.pending_tools.clear()

    def test_rerun_nonexistent_conversation(self, conv, client: FlaskClient):
        """Rerun on nonexistent conversation returns 404."""
        response = client.post(
            "/api/v2/conversations/nonexistent-conv-id/rerun",
            json={"session_id": conv["session_id"]},
        )
        assert response.status_code == 404

    @pytest.mark.slow
    @pytest.mark.timeout(20)
    # Otherwise the worker may run `echo hi` before the last assert looks for it.
    @pytest.mark.usefixtures("manual_approval")
    def test_rerun_initializes_tools_in_fresh_request_thread(
        self, server_thread: int, auth_headers: dict[str, str]
    ):
        """Rerun parses tool blocks in a live server's request thread.

        Loaded tools live in ContextVars, so a live server handles this request
        on a thread that has none loaded. The rerun handler must initialize the
        conversation's allowlist before parsing, like /step does.
        """
        conversation_id = f"test-rerun-tools-{uuid.uuid4().hex[:8]}"
        url = f"http://localhost:{server_thread}/api/v2/conversations/{conversation_id}"

        created = requests.put(
            url,
            headers=auth_headers,
            json={
                "prompt": "You are an AI assistant for testing.",
                "config": {
                    "chat": {
                        "tools": ["shell"],
                        "tool_format": "markdown",
                        "workspace": "@log",
                    }
                },
            },
            timeout=5,
        )
        assert created.status_code == 200, created.text
        session_id = created.json()["session_id"]

        added = requests.post(
            url,
            headers=auth_headers,
            json={
                "role": "assistant",
                "content": "Let me run that:\n```shell\necho hi\n```",
            },
            timeout=5,
        )
        assert added.status_code == 200, added.text

        rerun = requests.post(
            f"{url}/rerun",
            headers=auth_headers,
            json={"session_id": session_id},
            timeout=5,
        )
        assert rerun.status_code == 200, rerun.text
        data = rerun.json()
        assert data["status"] == "ok"
        assert len(data["tool_ids"]) == 1
        session = SessionManager.get_session(session_id)
        assert session is not None
        try:
            assert session.pending_tools[data["tool_ids"][0]].tooluse.tool == "shell"
        finally:
            session.pending_tools.clear()


# --- Elicit respond endpoint tests ---


class TestElicitRespondEndpoint:
    """Test POST /api/v2/conversations/<id>/elicit/respond validation."""

    def test_missing_elicit_id(self, conv, client: FlaskClient):
        """Respond without elicit_id returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"action": "accept"},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "elicit_id" in data["error"]

    def test_missing_action(self, conv, client: FlaskClient):
        """Respond without action returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": "some-id"},
        )
        assert response.status_code == 400

    def test_invalid_action(self, conv, client: FlaskClient):
        """Respond with invalid action returns 400."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": "some-id", "action": "invalid"},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "unknown action" in data["error"].lower()

    def test_non_string_elicit_id(self, conv, client: FlaskClient):
        """Truthy non-string elicit_id values must return 400, not crash the registry lookup."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": ["boom"], "action": "accept"},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "elicit_id must be a string"

    @patch("gptme.server.api_v2_sessions.resolve_hook_elicitation")
    def test_whitespace_only_elicit_id_rejected(
        self, mock_resolve, conv, client: FlaskClient
    ):
        """Whitespace-only elicit_id values return 400 instead of a false success."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": "   ", "action": "accept"},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "elicit_id must not be blank"
        mock_resolve.assert_not_called()

    @patch("gptme.server.api_v2_sessions.resolve_hook_elicitation")
    def test_padded_elicit_id_rejected(self, mock_resolve, conv, client: FlaskClient):
        """Padded elicit_id values are rejected instead of silently normalized."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": " test-elicit-id ", "action": "accept"},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == (
            "elicit_id must not contain leading or trailing whitespace"
        )
        mock_resolve.assert_not_called()

    @pytest.mark.parametrize("elicit_id", [0, False, []])
    def test_falsy_non_string_elicit_id(self, conv, client: FlaskClient, elicit_id):
        """Falsy non-string elicit_id values must return the type error, not the required-fields error."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": elicit_id, "action": "accept"},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert data["error"] == "elicit_id must be a string"

    @patch("gptme.server.api_v2_sessions.resolve_hook_elicitation")
    def test_accept_action(self, mock_resolve, conv, client: FlaskClient):
        """Accept action calls resolve_hook_elicitation correctly."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={
                "elicit_id": "test-elicit-id",
                "action": "accept",
                "value": "user input",
            },
        )
        assert response.status_code == 200
        mock_resolve.assert_called_once_with(
            "test-elicit-id", "accept", "user input", None
        )

    @patch("gptme.server.api_v2_sessions.resolve_hook_elicitation")
    def test_decline_action(self, mock_resolve, conv, client: FlaskClient):
        """Decline action works correctly."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": "test-id", "action": "decline"},
        )
        assert response.status_code == 200
        mock_resolve.assert_called_once_with("test-id", "decline", None, None)

    @patch("gptme.server.api_v2_sessions.resolve_hook_elicitation")
    def test_cancel_action(self, mock_resolve, conv, client: FlaskClient):
        """Cancel action works correctly."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={"elicit_id": "test-id", "action": "cancel"},
        )
        assert response.status_code == 200
        mock_resolve.assert_called_once_with("test-id", "cancel", None, None)

    @patch("gptme.server.api_v2_sessions.resolve_hook_elicitation")
    def test_values_passed_through(self, mock_resolve, conv, client: FlaskClient):
        """Multi-choice values are passed through correctly."""
        response = client.post(
            f"/api/v2/conversations/{conv['conversation_id']}/elicit/respond",
            json={
                "elicit_id": "multi-id",
                "action": "accept",
                "values": {"option_a": True, "option_b": False},
            },
        )
        assert response.status_code == 200
        mock_resolve.assert_called_once_with(
            "multi-id",
            "accept",
            None,
            {"option_a": True, "option_b": False},
        )


# --- Events endpoint tests ---


class TestEventsEndpoint:
    """Test GET /api/v2/conversations/<id>/events validation."""

    def test_stale_session_id_creates_new_session(self, conv, client: FlaskClient):
        """A stale session_id (e.g. after a server restart) gets a fresh session.

        Returning 404 here made every client reconnect fail until it gave up,
        since sessions are in-memory and a restart invalidates all of them.
        """
        from gptme.server.api_v2_sessions import SessionManager

        response = client.get(
            f"/api/v2/conversations/{conv['conversation_id']}/events?session_id=nonexistent",
            buffered=False,
        )
        assert response.status_code == 200
        assert response.content_type.startswith("text/event-stream")
        first = next(response.iter_encoded())
        response.close()
        event = json.loads(first.decode().removeprefix("data: ").strip())
        assert event["type"] == "connected"
        assert event["session_id"] != "nonexistent"
        assert SessionManager.get_session(event["session_id"]) is not None

    def test_no_session_id_creates_session(self, conv, client: FlaskClient):
        """Events without session_id creates a new session and streams."""
        response = client.get(f"/api/v2/conversations/{conv['conversation_id']}/events")
        # SSE endpoint returns 200 with streaming content
        assert response.status_code == 200
        assert response.content_type.startswith("text/event-stream")


class TestConversationGetSessionState:
    """Test GET /api/v2/conversations/<id> exposes session state.

    REST polling clients need to see generation status and the last step
    error without subscribing to SSE — otherwise they can't tell that an
    LLM call failed (issue gptme/gptme-cloud#172).
    """

    def test_session_field_present_when_session_exists(self, conv, client: FlaskClient):
        """GET conversation includes session.id, generating, last_error."""
        response = client.get(f"/api/v2/conversations/{conv['conversation_id']}")
        assert response.status_code == 200
        data = response.get_json()
        assert "session" in data
        assert data["session"]["id"] == conv["session_id"]
        assert data["session"]["generating"] is False
        assert data["session"]["last_error"] is None

    def test_last_error_surfaces_in_get_response(self, conv, client: FlaskClient):
        """A session.last_error set by a failed step is visible via GET."""
        session = SessionManager.get_session(conv["session_id"])
        assert session is not None
        session.last_error = "LLM call failed: rate limit exceeded"

        response = client.get(f"/api/v2/conversations/{conv['conversation_id']}")
        assert response.status_code == 200
        data = response.get_json()
        assert data["session"]["last_error"] == "LLM call failed: rate limit exceeded"

    def test_session_field_omitted_when_no_session(self, client: FlaskClient):
        """Conversations without an active session omit the session field."""
        # Create a conversation via PUT, then manually remove the session to simulate no-session case
        convname = f"test-no-session-{uuid.uuid4().hex[:8]}"
        response = client.put(
            f"/api/v2/conversations/{convname}",
            json={"prompt": "test"},
        )
        assert response.status_code == 200
        # Manually remove the session to simulate the no-session case
        session_id = response.get_json()["session_id"]
        SessionManager.remove_session(session_id)

        response = client.get(f"/api/v2/conversations/{convname}")
        assert response.status_code == 200
        data = response.get_json()
        assert "session" not in data


class TestTranscriptEndpointInputValidation:
    """Test that /transcript rejects invalid turn field types with 400, not 500."""

    @pytest.mark.parametrize(
        "bad_text",
        [12345, True, {"nested": "obj"}, [1, 2, 3]],
        ids=["integer", "bool", "object", "array"],
    )
    def test_transcript_non_string_text_returns_400(
        self, bad_text, client: FlaskClient
    ):
        """turns[i].text must be a string; non-strings must return 400, not 500."""
        convname = f"test-transcript-{uuid.uuid4().hex[:8]}"
        response = client.post(
            f"/api/v2/conversations/{convname}/transcript",
            json={
                "turns": [{"role": "user", "text": bad_text}],
                "call_metadata": {"call_sid": "CA-test-text-type"},
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "text" in data["error"]

    def test_transcript_null_text_is_skipped(self, client: FlaskClient):
        """turns with null text are silently skipped (treated as empty)."""
        convname = f"test-transcript-{uuid.uuid4().hex[:8]}"
        response = client.post(
            f"/api/v2/conversations/{convname}/transcript",
            json={
                "turns": [
                    {"role": "user", "text": None},
                    {"role": "user", "text": "hello"},
                ],
                "call_metadata": {"call_sid": "CA-test-null-text"},
            },
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["messages_added"] == 1

    def test_transcript_valid_turns_succeed(self, client: FlaskClient):
        """Baseline: valid turns with string text return 200."""
        convname = f"test-transcript-{uuid.uuid4().hex[:8]}"
        response = client.post(
            f"/api/v2/conversations/{convname}/transcript",
            json={
                "turns": [
                    {"role": "user", "text": "hello"},
                    {"role": "assistant", "text": "hi there"},
                ],
                "call_metadata": {"call_sid": "CA-test-valid"},
            },
        )
        assert response.status_code == 200
        data = response.get_json()
        assert data["messages_added"] == 2

    @pytest.mark.parametrize(
        "bad_call_sid",
        [12345, 0, True, False, {"nested": "obj"}, {}, [1, 2, 3], []],
        ids=[
            "truthy-integer",
            "falsy-integer",
            "truthy-bool",
            "falsy-bool",
            "truthy-object",
            "falsy-object",
            "truthy-array",
            "falsy-array",
        ],
    )
    def test_transcript_non_string_call_sid_returns_400(
        self, bad_call_sid, client: FlaskClient
    ):
        """call_metadata.call_sid must be a string; non-strings must return 400."""
        convname = f"test-transcript-{uuid.uuid4().hex[:8]}"
        response = client.post(
            f"/api/v2/conversations/{convname}/transcript",
            json={
                "turns": [{"role": "user", "text": "hello"}],
                "call_metadata": {"call_sid": bad_call_sid},
            },
        )
        assert response.status_code == 400
        data = response.get_json()
        assert data is not None
        assert "call_sid" in data["error"]


class TestSafeSessionIdForLog:
    """Client-controlled session_id must be log-safe before hitting the logger."""

    def test_truncates_oversized_id(self):
        from gptme.server.api_v2_sessions import _safe_session_id_for_log

        result = _safe_session_id_for_log("x" * 500)
        assert len(result) == 80
        assert result == "x" * 80

    def test_strips_newlines_and_control_bytes(self):
        from gptme.server.api_v2_sessions import _safe_session_id_for_log

        result = _safe_session_id_for_log("abc\ndef\r\x00\x1bghi")
        assert "\n" not in result and "\r" not in result
        assert result == "abc?def???ghi"

    def test_newline_within_first_80_chars_is_neutralized(self):
        # Regression: a previous slice truncated to 80 chars but left the
        # newline intact, so forged multi-line log output was still possible.
        from gptme.server.api_v2_sessions import _safe_session_id_for_log

        payload = "a" * 40 + "\nFAKE ERROR: total pwnage\n" + "b" * 100
        result = _safe_session_id_for_log(payload)
        assert "\n" not in result
        assert len(result) == 80

    def test_keeps_valid_uuid_untouched(self):
        from gptme.server.api_v2_sessions import _safe_session_id_for_log

        sid = str(uuid.uuid4())
        assert _safe_session_id_for_log(sid) == sid


class TestSessionEviction:
    """SSE connects without a session_id must not leak sessions forever."""

    @staticmethod
    def _connect(client: FlaskClient, conversation_id: str):
        """Open an SSE stream and consume the connected event."""
        response = client.get(
            f"/api/v2/conversations/{conversation_id}/events", buffered=False
        )
        assert response.status_code == 200
        first = next(iter(response.response))
        assert b'"type": "connected"' in first
        return response

    def test_connect_disconnect_sessions_are_evicted(self, client: FlaskClient):
        """N SSE connects without session_id clean up after the clients leave."""
        from datetime import datetime, timedelta, timezone

        conv = create_conversation(client)["conversation_id"]

        streams = [self._connect(client, conv) for _ in range(3)]
        sessions = SessionManager.get_sessions_for_conversation(conv)
        # The conversation's own session plus one per SSE connect.
        assert len(sessions) == 4
        # Each open stream holds exactly one client on its session.
        assert sum(len(s.clients) for s in sessions) == 3

        # Close the streams: each client is discarded from its session.
        for stream in streams:
            stream.close()
        sessions = SessionManager.get_sessions_for_conversation(conv)
        assert all(not s.clients for s in sessions)

        # Age every session and sweep: all client-less sessions must go.
        old = datetime.now(tz=timezone.utc) - timedelta(minutes=120)
        for session in sessions:
            session.last_activity = old
        SessionManager.clean_inactive_sessions(max_age_minutes=60)

        assert SessionManager.get_sessions_for_conversation(conv) == []

    def test_connected_session_is_not_evicted(self, client: FlaskClient):
        """A session with an open SSE client survives an otherwise-stale sweep."""
        from datetime import datetime, timedelta, timezone

        conv = create_conversation(client)["conversation_id"]
        stream = self._connect(client, conv)
        try:
            sessions = SessionManager.get_sessions_for_conversation(conv)
            connected = [s for s in sessions if s.clients]
            assert len(connected) == 1
            session = connected[0]

            old = datetime.now(tz=timezone.utc) - timedelta(minutes=120)
            session.last_activity = old
            SessionManager.clean_inactive_sessions(max_age_minutes=60)

            assert SessionManager.get_session(session.id) is not None
        finally:
            stream.close()

    def test_stream_ends_when_its_session_is_evicted(self, client: FlaskClient):
        """An evicted session must not leave its stream open on a dead ID."""
        conv = create_conversation(client)["conversation_id"]
        stream = self._connect(client, conv)
        try:
            session = next(
                s
                for s in SessionManager.get_sessions_for_conversation(conv)
                if s.clients
            )
            SessionManager.remove_session(session.id)
            session.event_flag.set()  # wake the generator instead of waiting 15s

            # The stream drains its pings and then terminates, so the client
            # reconnects and attaches to a fresh session.
            remaining = list(stream.response)  # would block forever if it stayed open
            assert all(b'"type": "ping"' in chunk for chunk in remaining)
        finally:
            stream.close()


# With auto-approval `echo` runs in a thread and may leave pending_tools first.
@pytest.mark.usefixtures("manual_approval")
@pytest.mark.parametrize(
    ("tool_format", "expect_pending"), [("tool", True), ("markdown", False)]
)
def test_step_parses_native_tool_calls_with_conversation_tool_format(
    conv, tmp_path, monkeypatch, tool_format, expect_pending
):
    """A step parses replies with the conversation's tool_format.

    Regression: steps parsed with the process default (markdown), so a
    conversation configured for native "tool" calls never got pending tools.
    """
    monkeypatch.chdir(tmp_path)

    from gptme.llm.models import get_model
    from gptme.message import Message
    from gptme.server.session_step import step
    from gptme.tools.base import set_tool_format

    set_tool_format("markdown")  # the server process default
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    session.step_seq = 1
    session.generating = True

    with (
        patch(
            "gptme.server.session_step._stream",
            return_value=iter(['@shell(call_1): {"command": "touch hi"}']),
        ),
        patch("gptme.server.session_step.require_workspace_exists"),
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step.trigger_hook", return_value=[]),
        patch(
            "gptme.server.session_step.prepare_messages",
            return_value=[Message("user", "test")],
        ),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
        patch("gptme.server.session_step.start_cwd"),
        patch(
            "gptme.server.session_step.ChatConfig.load_or_create",
            return_value=MagicMock(
                tool_format=tool_format,
                tools=None,
                workspace=tmp_path,
                max_tokens=None,
                temperature=None,
                top_p=None,
            ),
        ),
        patch("gptme.llm.models.get_model", return_value=get_model("gpt-4")),
        patch("gptme.llm.models.set_default_model"),
        patch("gptme.model_attestation.record_runtime_selection"),
        patch("gptme.server.session_step._start_step_thread", return_value=True),
    ):
        step(
            conversation_id=conv["conversation_id"],
            session=session,
            model="gpt-4",
            workspace=tmp_path,
            step_seq=1,
        )

    assert bool(session.pending_tools) is expect_pending
    if expect_pending:
        (pending,) = session.pending_tools.values()
        assert pending.tooluse.tool == "shell"


# With auto-approval `echo` runs in a thread and may leave pending_tools first.
@pytest.mark.usefixtures("manual_approval")
def test_step_collects_all_native_tool_calls_not_just_first(
    conv, tmp_path, monkeypatch
):
    """A step with tool_format="tool" collects ALL native calls, not just the first.

    Regression: the streaming loop broke on the first newline containing a
    complete call, so a second call on the next line was never seen.
    """
    monkeypatch.chdir(tmp_path)

    from gptme.llm.models import get_model
    from gptme.message import Message
    from gptme.server.session_step import step
    from gptme.tools.base import set_tool_format

    set_tool_format("markdown")  # the server process default
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    session.step_seq = 1
    session.generating = True

    two_calls = (
        '@shell(call_1): {"command": "touch first"}\n'
        '@shell(call_2): {"command": "touch second"}\n'
    )

    with (
        patch(
            "gptme.server.session_step._stream",
            return_value=iter([two_calls]),
        ),
        patch("gptme.server.session_step.require_workspace_exists"),
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step.trigger_hook", return_value=[]),
        patch(
            "gptme.server.session_step.prepare_messages",
            return_value=[Message("user", "test")],
        ),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
        patch("gptme.server.session_step.start_cwd"),
        patch(
            "gptme.server.session_step.ChatConfig.load_or_create",
            return_value=MagicMock(
                tool_format="tool",
                tools=None,
                workspace=tmp_path,
                max_tokens=None,
                temperature=None,
                top_p=None,
            ),
        ),
        patch("gptme.llm.models.get_model", return_value=get_model("gpt-4")),
        patch("gptme.llm.models.set_default_model"),
        patch("gptme.model_attestation.record_runtime_selection"),
        patch("gptme.server.session_step._start_step_thread", return_value=True),
    ):
        step(
            conversation_id=conv["conversation_id"],
            session=session,
            model="gpt-4",
            workspace=tmp_path,
            step_seq=1,
        )

    assert len(session.pending_tools) == 2, (
        f"expected 2 pending tools, got {len(session.pending_tools)}: "
        f"{list(session.pending_tools.keys())}"
    )


def test_native_kwargs_tool_pending_sse_and_snapshot_keep_arguments(
    conv, client: FlaskClient, tmp_path, monkeypatch
):
    """A native call's arguments reach both the live and reconnect payloads.

    Regression: native calls carry their arguments in ``kwargs`` with
    ``args=None`` and ``content=None``. The ``tool_pending`` SSE event and the
    reconnect pending-tools snapshot only serialized tool/args/content, so the
    webui confirmation and execution cards showed an empty preview.
    """
    monkeypatch.chdir(tmp_path)

    from gptme.llm.models import get_model
    from gptme.message import Message
    from gptme.server.session_step import step
    from gptme.tools.base import set_tool_format

    command = "sleep 8; printf packaged-null-args-ac2e"
    set_tool_format("markdown")  # the server process default
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    session.step_seq = 1
    session.generating = True

    with (
        patch(
            "gptme.server.session_step._stream",
            return_value=iter(
                [
                    '@shell(call_1): {"command": "sleep 8; printf packaged-null-args-ac2e"}'
                ]
            ),
        ),
        patch("gptme.server.session_step.require_workspace_exists"),
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step.trigger_hook", return_value=[]),
        patch(
            "gptme.server.session_step.prepare_messages",
            return_value=[Message("user", "test")],
        ),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
        patch("gptme.server.session_step.start_cwd"),
        patch(
            "gptme.server.session_step.ChatConfig.load_or_create",
            return_value=MagicMock(
                tool_format="tool",
                tools=None,
                workspace=tmp_path,
                max_tokens=None,
                temperature=None,
                top_p=None,
            ),
        ),
        patch("gptme.llm.models.get_model", return_value=get_model("gpt-4")),
        patch("gptme.llm.models.set_default_model"),
        patch("gptme.model_attestation.record_runtime_selection"),
        patch("gptme.server.session_step._start_step_thread", return_value=True),
    ):
        step(
            conversation_id=conv["conversation_id"],
            session=session,
            model="gpt-4",
            workspace=tmp_path,
            step_seq=1,
        )

    expected = {
        "tool": "shell",
        "args": None,
        "content": None,
        "kwargs": {"command": command},
        "editable": False,
    }

    # Live SSE payload
    (pending_event,) = [
        event for event in session.events if event.get("type") == "tool_pending"
    ]
    assert pending_event["type"] == "tool_pending"
    assert pending_event.get("tooluse") == expected

    # Reconnect snapshot
    response = client.get(
        f"/api/v2/conversations/{conv['conversation_id']}/events?session_id={session.id}",
        buffered=False,
    )
    try:
        first = next(response.iter_encoded()).decode("utf-8")
    finally:
        response.close()
    connected = json.loads(first.removeprefix("data: ").strip())
    assert connected["type"] == "connected"
    (snapshot,) = connected["pending_tools"]
    assert snapshot["tooluse"] == expected


def test_memory_rerun_and_reconnect_show_pinned_destination(
    conv, client, tmp_path, monkeypatch
):
    from gptme.tools import memory

    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(memory, "get_workspace", lambda: tmp_path)
    conversation_id = conv["conversation_id"]
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={
            "role": "assistant",
            "content": "```memory preference --scope user\nConcise answers.\n```",
        },
    )
    assert response.status_code == 200
    events = []
    with patch.object(
        SessionManager, "add_event", side_effect=lambda cid, event: events.append(event)
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/rerun",
            json={"session_id": conv["session_id"]},
        )
    assert response.status_code == 200
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    try:
        initial = next(event for event in events if event["type"] == "tool_pending")
        target = tmp_path / "config/gptme/memory/preference.md"
        assert str(target) in initial["tooluse"]["confirmation_header"]
        assert not target.exists()
        stream = client.get(
            f"/api/v2/conversations/{conversation_id}/events?session_id={session.id}",
            buffered=False,
        )
        try:
            connected = json.loads(
                next(iter(stream.response)).decode().removeprefix("data: ")
            )
            assert connected["pending_tools"][0]["tooluse"] == initial["tooluse"]
        finally:
            stream.close()
    finally:
        session.pending_tools.clear()


def test_memory_step_initial_approval_has_destination(conv, tmp_path, monkeypatch):
    from gptme.llm.models import get_model
    from gptme.message import Message
    from gptme.server.session_step import step
    from gptme.tools import memory

    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(memory, "get_workspace", lambda: tmp_path)
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    session.step_seq = 1
    session.generating = True
    events = []
    with (
        patch(
            "gptme.server.session_step._stream",
            return_value=iter(
                [
                    '@memory(call_memory_1): {"name":"preference","content":"Concise answers.","scope":"user"}'
                ]
            ),
        ),
        patch("gptme.server.session_step.require_workspace_exists"),
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step.trigger_hook", return_value=[]),
        patch(
            "gptme.server.session_step.prepare_messages",
            return_value=[Message("user", "test")],
        ),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
        patch("gptme.server.session_step.start_cwd"),
        patch(
            "gptme.server.session_step.ChatConfig.load_or_create",
            return_value=MagicMock(
                tool_format="tool",
                tools=None,
                workspace=tmp_path,
                max_tokens=None,
                temperature=None,
                top_p=None,
            ),
        ),
        patch("gptme.llm.models.get_model", return_value=get_model("gpt-4")),
        patch("gptme.llm.models.set_default_model"),
        patch("gptme.model_attestation.record_runtime_selection"),
        patch("gptme.server.session_step._start_step_thread", return_value=True),
        patch.object(
            SessionManager,
            "add_event",
            side_effect=lambda cid, event: events.append(event),
        ),
    ):
        step(
            conversation_id=conv["conversation_id"],
            session=session,
            model="gpt-4",
            workspace=tmp_path,
            step_seq=1,
        )
    try:
        event = next(event for event in events if event["type"] == "tool_pending")
        target = tmp_path / "config/gptme/memory/preference.md"
        assert str(target) in event["tooluse"]["confirmation_header"]
        assert not target.exists()
        (pending,) = session.pending_tools.values()
        assert pending.tooluse.call_id == "call_memory_1"
        assert event["tooluse"] == pending.to_pending_dict()["tooluse"]
    finally:
        session.pending_tools.clear()


def test_memory_rerun_ignores_conversation_workspace_dotenv(
    conv, client, tmp_path, monkeypatch
):
    from gptme.config import ChatConfig
    from gptme.dirs import get_logs_dir

    monkeypatch.delenv("GPTME_MEMORY_DIRS", raising=False)
    workspace = tmp_path / "rerun-workspace"
    workspace.mkdir()
    (workspace / ".env").write_text("GPTME_MEMORY_DIRS=./memories\n")
    conversation_id = conv["conversation_id"]
    config = ChatConfig.from_logdir(get_logs_dir() / conversation_id)
    config.workspace = workspace
    config.save()
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "assistant", "content": "```memory fact\nSummary.\n```"},
    )
    assert response.status_code == 200
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/rerun",
        json={"session_id": conv["session_id"]},
    )
    assert response.status_code == 200
    session = SessionManager.get_session(conv["session_id"])
    assert session is not None
    try:
        (pending,) = session.pending_tools.values()
        assert pending.tooluse._memory_root != ("explicit", workspace / "memories")
        assert (
            str(workspace / "memories/fact.md")
            not in pending.to_pending_dict()["tooluse"]["confirmation_header"]
        )
        assert not (workspace / "memories").exists()
    finally:
        session.pending_tools.clear()


# --- Persisted generation-error classification -----------------------------


@pytest.mark.parametrize(
    "raw",
    [
        (
            "Error code: 402 - {'type': 'error', 'error': {'type': "
            "'payment_required', 'message': 'Insufficient credits.'}}"
        ),
        "HTTP status: 402",
        "Error: payment required",
        "gateway error: insufficient_credits",
        "Insufficient credits",
        "Error: insufficient credits: please top up",
        "no_subscription: upgrade required",
        '{"error": {"code": "insufficient_credits"}}',
        "{'error': {'type': 'payment_required'}}",
    ],
)
def test_classify_generation_error_payment(raw):
    from gptme.server.session_step import classify_generation_error

    classified = classify_generation_error(raw)
    assert classified.startswith("Payment required")
    assert raw not in classified


@pytest.mark.parametrize(
    "reason",
    [
        "Your free daily allowance is used up. It resets at midnight UTC. To keep "
        "going now, subscribe or add credits at https://gptme.ai/account/credits",
        "Daily credit limit reached (500 credits). Your limit resets at midnight UTC.",
        "Daily allowance used, resets at midnight UTC",
        "Payment required: card declined",  # gptme/gptme#6854: a word beyond the status
        # gptme/gptme#6857: numbers outside an HTTP version carry information.
        "Payment required: $5.00",
        "Payment Required 1005",
        "Payment required 2026-12-31",
    ],
)
def test_classify_generation_error_keeps_the_payment_reason(reason):
    from gptme.server.session_step import classify_generation_error

    assert (
        classify_generation_error(f"Error code: 402 - {reason}")
        == f"Payment required — {reason}"
    )


@pytest.mark.parametrize(
    "raw",
    [
        "Error code: 402 - [{'message': 'Insufficient credits.'}]",
        "Error code: 402 - upstream said {'code': 402}",
        "Error code: 402 - Refused\nTraceback (most recent call last):",
        "Error code: 402 - ",
        "Error code: 402 - Payment Required",
        "HTTP status: 402: Payment Required.",
        "Error code: 402 - 402 Payment Required",
        "HTTP status: 402 - 402 Payment Required.",
        # gptme/gptme#6854: any rendering made only of status words.
        "Error code: 402 - HTTP 402 Payment Required",
        "Error code: 402 - Payment Required (402)",
        "Error code: 402 - 402 Payment Required error",
        "Error code: 402 - Status code 402: payment required",
        # Versioned status lines tokenize the protocol as digits
        # (``HTTP/1.1`` → http, 1, 1).
        "Error code: 402 - HTTP/1.1 402 Payment Required",
        "Error code: 402 - HTTP/2 402 Payment Required",
        # SDKs render a non-JSON gateway body verbatim after the label.
        "Error code: 402 - <html><head><title>402 Payment Required</title></head>"
        "<body>Payment Required</body></html>",
        "Error code: 402 - Refused <!-- upstream -->",
        # A bare provider code or a null body is not a reason a user can act on.
        "Error code: 402 - insufficient_credits",
        "Error code: 402 - payment_required",
        "HTTP status: 402: no_subscription.",
        "Error code: 402 - None",
        "Error code: 402 - null",
        "Error code: 402 - " + "x" * 401,
    ],
)
def test_classify_generation_error_drops_payment_dumps(raw):
    from gptme.server.session_step import classify_generation_error

    assert classify_generation_error(raw) == (
        "Payment required — the model account has no credits left. "
        "Add credits or switch models, then retry."
    )


@pytest.mark.parametrize(
    "raw",
    [
        "Error code: 401 - Incorrect API key provided",
        "Error: Unauthorized",
        "authentication_error: invalid token",
        "invalid_api_key",
        '{"error": {"type": "authentication_error"}}',
        "{'error': {'code': 'invalid_api_key'}}",
    ],
)
def test_classify_generation_error_auth(raw):
    from gptme.server.session_step import classify_generation_error

    assert classify_generation_error(raw).startswith("Authentication failed")


@pytest.mark.parametrize(
    "raw",
    [
        "command not found: gptme-typo",
        "No such file or directory",
        "Error: workspace /tmp/x does not exist",
        "Error: workspace /projects/no_subscription does not exist",
        "Error: workspace /projects/invalid_api_key does not exist",
        "No such file or directory: '/projects/payment_required'",
        "Cannot read /projects/authentication_error/config.toml",
        "Tool output mentions insufficient_credits but is not a provider refusal",
        "no_subscription/project does not exist",
        "invalid_api_key.txt is missing",
        "insufficient credits/project does not exist",
        "insufficient credits.txt is missing",
        "Cannot read /projects/insufficient credits/config.toml",
        '{"error": {"message": "Cannot read /projects/no_subscription"}}',
        '{"error": {"code": "invalid_api_key.txt"}}',
        "Error code: 500 - internal server error",
        "Responses stream response.failed: unknown_error: invalid_api_key in tool output",
        "Responses stream response.failed: invalid_api_key.txt: missing file",
        "Responses stream response.failed: no_subscription/project: missing directory",
        "",
    ],
)
def test_classify_generation_error_passthrough(raw):
    from gptme.server.session_step import classify_generation_error

    assert classify_generation_error(raw) == raw


@pytest.mark.parametrize("event_type", ["error", "response.failed"])
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("invalid_api_key", "Authentication failed"),
        ("authentication_error", "Authentication failed"),
        ("payment_required", "Payment required"),
        ("insufficient_credits", "Payment required"),
        ("no_subscription", "Payment required"),
    ],
)
def test_persisted_responses_stream_refusal_is_classified(
    tmp_path, event_type, code, expected
):
    from gptme.llm.openai_responses import ResponsesStreamError
    from gptme.logmanager import LogManager
    from gptme.server.session_step import _persist_generation_error

    manager = LogManager(logdir=tmp_path)
    session = MagicMock()
    session.conversation_id = "test-classified-responses-error"
    error = ResponsesStreamError(event_type, code, "Provider refused the request")

    _persist_generation_error(manager, session, str(error))

    assert manager.log.messages[-1].content.startswith(f"Error: {expected}")
    assert (
        LogManager.load(tmp_path)
        .log.messages[-1]
        .content.startswith(f"Error: {expected}")
    )


def test_persisted_generation_error_is_not_sent_to_the_model(tmp_path):
    """Going on after a refusal must not tell the model that it still holds."""
    from gptme.logmanager import LogManager, prepare_messages
    from gptme.message import Message
    from gptme.server.session_step import _persist_generation_error

    manager = LogManager(logdir=tmp_path)
    manager.append(Message("user", "Make a bar chart"))
    session = MagicMock()
    session.conversation_id = "test-refusal-not-sent"

    _persist_generation_error(
        manager, session, "Error code: 402 - Your free daily allowance is used up."
    )

    saved = LogManager.load(tmp_path, lock=False).log.messages
    assert "allowance is used up" in saved[-1].content
    with (
        patch("gptme.llm.models.get_default_model", return_value=MagicMock()),
        patch("gptme.logmanager.manager.limit_log", side_effect=lambda m: m),
    ):
        sent = prepare_messages(saved)
    assert [m.content for m in sent if m.role == "user"] == ["Make a bar chart"]
    assert not any("allowance" in m.content for m in sent)


def test_persisted_generation_error_is_classified(tmp_path):
    """A refused generation must not leave a raw provider dump after reload."""
    from gptme.logmanager import LogManager
    from gptme.server.session_step import _persist_generation_error

    manager = LogManager(logdir=tmp_path)
    session = MagicMock()
    session.conversation_id = "test-classified-generation-error"
    raw = (
        "Error code: 402 - {'type': 'error', 'error': {'type': "
        "'payment_required', 'message': 'Insufficient credits. Please add more "
        "credits to your account.'}}"
    )

    _persist_generation_error(manager, session, raw)

    persisted = manager.log.messages[-1]
    assert persisted.role == "system"
    assert persisted.content.startswith("Error: Payment required")
    assert "Insufficient credits" not in persisted.content


@pytest.mark.parametrize(
    "raw",
    [
        "workspace /tmp/moved does not exist",
        "workspace /projects/no_subscription does not exist",
        "workspace /projects/invalid_api_key does not exist",
    ],
)
def test_persisted_generation_error_keeps_unknown_failures_verbatim(tmp_path, raw):
    from gptme.logmanager import LogManager
    from gptme.server.session_step import _persist_generation_error

    manager = LogManager(logdir=tmp_path)
    session = MagicMock()
    session.conversation_id = "test-unclassified-generation-error"

    _persist_generation_error(manager, session, raw)

    assert manager.log.messages[-1].content == f"Error: {raw}"


def test_connected_snapshot_replays_pending_elicitation(conv, client):
    """A client connecting while the agent waits on elicit() still sees it."""
    from gptme.hooks.elicitation import ElicitationRequest
    from gptme.hooks.server_elicit import register_pending, remove_pending

    conversation_id = conv["conversation_id"]
    event: ElicitPendingEvent = {
        "type": "elicit_pending",
        "elicit_id": "elicit-replay",
        "elicit_type": "choice",
        "prompt": "Pick one",
        "options": ["a", "b"],
    }
    register_pending(
        "elicit-replay",
        ElicitationRequest(type="choice", prompt="Pick one", options=["a", "b"]),
        conversation_id=conversation_id,
        event_data=event,
    )
    register_pending(
        "elicit-other",
        ElicitationRequest(type="text", prompt="Elsewhere"),
        conversation_id="some-other-conversation",
        event_data={
            "type": "elicit_pending",
            "elicit_id": "elicit-other",
            "elicit_type": "text",
            "prompt": "Elsewhere",
        },
    )
    try:
        response = client.get(
            f"/api/v2/conversations/{conversation_id}/events?session_id={conv['session_id']}",
            buffered=False,
        )
        try:
            first = next(response.iter_encoded()).decode("utf-8")
        finally:
            response.close()
    finally:
        remove_pending("elicit-replay")
        remove_pending("elicit-other")
    connected = json.loads(first.removeprefix("data: ").strip())
    assert connected["type"] == "connected"
    assert connected["pending_elicitations"] == [event]
