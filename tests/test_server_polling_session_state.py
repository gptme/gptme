"""Pollers read the running/last step, independent of observer tab activity."""

from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("flask")

from test_server_a2a_followup_while_generating import (
    _send,
    blocked_model,  # noqa: F401
)

from gptme.server.session_models import SessionManager


@pytest.fixture(autouse=True)
def isolated_a2a(client, monkeypatch, tmp_path):
    import gptme.server.session_step as step
    from gptme.message import Message
    from gptme.server import a2a_api

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    monkeypatch.setattr(a2a_api, "get_prompt", lambda **kw: [Message("system", "test")])
    monkeypatch.setattr(a2a_api, "_resolve_model", lambda cfg: "openai/mock-model")
    monkeypatch.setattr(step, "_try_auto_name_and_notify", lambda *a, **k: None)


@pytest.mark.parametrize("tab", [False, True])
def test_rest_poll_keeps_running_state(client, blocked_model, monkeypatch, tab):  # noqa: F811
    monkeypatch.setenv("GPTME_A2A_BLOCKING_TIMEOUT", "0.5")
    task = client.post("/api/a2a", json=_send("first question")).get_json()["result"][
        "task"
    ]
    conversation_id = task["id"]
    assert blocked_model.started.wait(timeout=10)
    stream = None
    if tab:
        stream = client.get(f"/api/v2/conversations/{conversation_id}/events")
        next(iter(stream.response))
    try:
        assert SessionManager.conversation_generating(conversation_id)
        state = client.get(f"/api/v2/conversations/{conversation_id}").get_json()[
            "session"
        ]
        assert state["generating"] is True
        task = client.post(
            "/api/a2a",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "GetTask",
                "params": {"id": conversation_id},
            },
        ).get_json()["result"]["task"]
        assert task["status"]["state"] == "TASK_STATE_WORKING"
    finally:
        blocked_model.release.set()
        if stream is not None:
            stream.close()


def test_rest_poll_retains_last_step_error_after_tab_connects(client, monkeypatch):
    import gptme.server.session_step as step

    def fail(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(step, "_chat_complete", fail)
    result = client.post("/api/a2a", json=_send("first question")).get_json()
    conversation_id = result["error"]["data"][0]["metadata"]["taskId"]
    stream = client.get(f"/api/v2/conversations/{conversation_id}/events")
    next(iter(stream.response))
    try:
        state = client.get(f"/api/v2/conversations/{conversation_id}").get_json()[
            "session"
        ]
        assert state["generating"] is False
        assert state["last_error"] == "provider unavailable"
        task = client.post(
            "/api/a2a",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "GetTask",
                "params": {"id": conversation_id},
            },
        ).get_json()["result"]["task"]
        assert task["status"]["state"] == "TASK_STATE_FAILED"
    finally:
        stream.close()


def test_successful_later_step_supersedes_older_error():
    from gptme.server.api_v2 import _latest_session_state

    conversation_id = "poll-latest-step"
    failed = SessionManager.create_session(conversation_id)
    succeeded = SessionManager.create_session(conversation_id)
    observer = SessionManager.create_session(conversation_id)
    failed.woken_at = 1.0
    failed.last_error = "old provider error"
    succeeded.woken_at = 2.0
    observer.last_activity = datetime.now(tz=timezone.utc) + timedelta(hours=1)

    state = _latest_session_state(conversation_id)
    assert state == {
        "id": succeeded.id,
        "generating": False,
        "last_error": None,
        "running_job_since": None,
    }


def test_revoked_tool_does_not_hide_replacement_answer(client, blocked_model):  # noqa: F811
    blocked_model.release.set()
    task = client.post("/api/a2a", json=_send("replacement question")).get_json()[
        "result"
    ]["task"]
    conversation_id = task["id"]
    worker = SessionManager.latest_step_session(conversation_id)
    assert worker is not None
    worker._executing_tools.add("revoked-call")
    worker._executing_tool_epochs["revoked-call"] = worker.step_seq - 1
    worker._revoked_tools.add("revoked-call")
    try:
        got = client.post(
            "/api/a2a",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "GetTask",
                "params": {"id": conversation_id},
            },
        ).get_json()["result"]["task"]
        assert got["status"]["state"] == "TASK_STATE_COMPLETED"
    finally:
        worker._executing_tools.discard("revoked-call")
        worker._executing_tool_epochs.pop("revoked-call", None)
        worker._revoked_tools.discard("revoked-call")
