"""Refuse unsupported context-only sends rather than silently losing history."""

from typing import cast

import pytest

pytest.importorskip("flask")

from test_server_a2a import _send_message_request


@pytest.mark.parametrize(
    "reference_fields", [("taskId",), ("contextId",), ("taskId", "contextId")]
)
def test_a2a_send_message_and_get_task(client, monkeypatch, tmp_path, reference_fields):
    import gptme.server.a2a_api as a2a_api_module
    import gptme.server.session_step as session_step_module
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2_common import EventType

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))

    prompts: list[list[tuple[str, str]]] = []

    def fake_prompt(**kwargs):
        return [Message("system", "test prompt")]

    def fake_start_step_thread(
        conversation_id,
        session,
        model,
        workspace,
        branch="main",
        auto_confirm=False,
        stream=True,
        new_user_turn=False,
    ):
        manager = LogManager.load(conversation_id, lock=False)
        prompts.append([(m.role, m.content) for m in manager.log.messages])
        msg = Message("assistant", "A2A response")
        manager.append(msg)
        # Emit generation_complete BEFORE clearing generating, matching production
        # order in session_step.py (event fires, then finally block clears flag).
        session_step_module.SessionManager.add_event(
            conversation_id,
            cast(
                EventType,
                {
                    "type": "generation_complete",
                    "message": {"role": "assistant", "content": "A2A response"},
                },
            ),
        )
        session.generating = False

    monkeypatch.setattr(a2a_api_module, "get_prompt", fake_prompt)
    monkeypatch.setattr(
        a2a_api_module,
        "_resolve_model",
        lambda chat_config: "openai/gpt-4o-mini",
    )
    monkeypatch.setattr(a2a_api_module, "_start_step_thread", fake_start_step_thread)

    response = client.post("/api/a2a", json=_send_message_request("hello from A2A"))

    assert response.status_code == 200
    data = response.get_json()
    task = data["result"]["task"]
    assert task["id"].startswith("a2a-")
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert task["artifacts"][0]["parts"][0]["text"] == "A2A response"

    get_task_response = client.post(
        "/api/a2a",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "GetTask",
            "params": {"id": task["id"], "historyLength": 1},
        },
    )

    assert get_task_response.status_code == 200
    fetched = get_task_response.get_json()["result"]["task"]
    assert fetched["id"] == task["id"]
    assert fetched["status"]["state"] == "TASK_STATE_COMPLETED"
    assert fetched["history"][0]["role"] == "ROLE_AGENT"

    followup = _send_message_request("what did I say?", request_id=3)
    followup["params"]["message"].update(dict.fromkeys(reference_fields, task["id"]))
    response = client.post("/api/a2a", json=followup).get_json()
    if reference_fields == ("contextId",):
        assert response["error"]["code"] == -32602
        assert len(prompts) == 1
        followup["params"]["message"]["taskId"] = task["id"]
        response = client.post("/api/a2a", json=followup).get_json()
    continued = response["result"]["task"]
    assert continued["id"] == task["id"]
    assert continued["contextId"] == task["contextId"]
    assert continued["status"]["state"] == "TASK_STATE_COMPLETED"
    assert prompts[-1] == [
        ("system", "test prompt"),
        ("user", "hello from A2A"),
        ("assistant", "A2A response"),
        ("user", "what did I say?"),
    ]

    # An unknown context must be refused without allocating a new conversation.
    existing_logs = set(tmp_path.iterdir())
    missing = _send_message_request("continue missing context", request_id=4)
    missing["params"]["message"]["contextId"] = "a2a-missing-context"
    error = client.post("/api/a2a", json=missing).get_json()["error"]
    assert error["code"] == -32602
    assert set(tmp_path.iterdir()) == existing_logs

    conflicting = _send_message_request("conflicting references", request_id=5)
    conflicting["params"]["message"].update(
        taskId=task["id"], contextId="a2a-other-context"
    )
    error = client.post("/api/a2a", json=conflicting).get_json()["error"]
    assert error["code"] == -32602
