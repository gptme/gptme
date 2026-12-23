"""An A2A follow-up sent while the task is generating must be answered.

Regression test for gptme/gptme#6183.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import pytest

pytest.importorskip("flask")


def _send(text: str, task_id: str | None = None, request_id: int = 1) -> dict:
    message: dict = {
        "role": "ROLE_USER",
        "parts": [{"text": text}],
        "messageId": f"m-{request_id}",
    }
    if task_id:
        message["taskId"] = task_id
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "SendMessage",
        "params": {"message": message},
    }


@dataclass
class BlockedModel:
    """State of a model call that stays in flight until ``release`` is set."""

    started: threading.Event = field(default_factory=threading.Event)
    release: threading.Event = field(default_factory=threading.Event)
    prompts: list[str] = field(default_factory=list)
    threads: set[threading.Thread] = field(default_factory=set)


@pytest.fixture
def blocked_model(client, monkeypatch):
    """Replace the model call with one whose first call blocks until released.

    Teardown releases it and joins the step thread, so a failed assertion cannot
    leave a worker running while ``client`` and ``monkeypatch`` are torn down.
    """
    import gptme.server.session_step as step_mod
    from gptme.server.session_models import SessionManager

    model = BlockedModel()

    def fake_chat_complete(messages, *args, **kwargs):
        model.threads.add(threading.current_thread())
        last_user = [m for m in messages if m.role == "user"][-1].content
        model.prompts.append(last_user)
        model.started.set()
        if len(model.prompts) == 1:
            model.release.wait(timeout=10)
        return f"answer to: {last_user}", None

    monkeypatch.setattr(step_mod, "_chat_complete", fake_chat_complete)
    yield model
    model.release.set()
    # A test can fail before the step thread reaches the model call.
    model.started.wait(timeout=5)
    # A step starts the follow-up's thread before it exits, so wait for
    # generation to end before collecting the threads to join.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and any(
        SessionManager.conversation_generating(conversation_id)
        for conversation_id in SessionManager.active_conversation_ids()
    ):
        time.sleep(0.05)
    for thread in list(model.threads):
        thread.join(timeout=10)
        assert not thread.is_alive(), "step thread outlived the test"


def test_followup_during_generation_gets_answered(
    client, monkeypatch, tmp_path, blocked_model
):
    import gptme.server.session_step as step_mod
    from gptme.message import Message
    from gptme.server import a2a_api
    from gptme.server.session_models import SessionManager

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    monkeypatch.setenv("GPTME_A2A_BLOCKING_TIMEOUT", "0.5")
    monkeypatch.setattr(a2a_api, "get_prompt", lambda **kw: [Message("system", "test")])
    monkeypatch.setattr(a2a_api, "_resolve_model", lambda cfg: "openai/mock-model")
    monkeypatch.setattr(step_mod, "_try_auto_name_and_notify", lambda *a, **k: None)

    prompts = blocked_model.prompts

    # 1. First request times out client-side while the model is still working.
    first = client.post("/api/a2a", json=_send("first question")).get_json()
    task = first["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_WORKING"
    task_id = task["id"]
    # The client timeout does not prove the step has taken its snapshot. Without
    # this wait both messages can land in it, and the bug is never exercised.
    assert blocked_model.started.wait(timeout=10)
    assert prompts == ["first question"]

    # 2. A2A multi-turn: the client sends a follow-up on the same task.
    second = client.post(
        "/api/a2a", json=_send("follow-up question", task_id, 2)
    ).get_json()
    assert "result" in second, second
    assert second["result"]["task"]["status"]["state"] == "TASK_STATE_WORKING"

    # 3. The first generation finishes.
    blocked_model.release.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        sessions = SessionManager.get_sessions_for_conversation(task_id)
        if sessions and not any(s.generating for s in sessions) and prompts:
            time.sleep(0.3)  # allow any follow-up step to start
            if not any(s.generating for s in sessions):
                break
        time.sleep(0.05)

    got = client.post(
        "/api/a2a",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "GetTask",
            "params": {"id": task_id},
        },
    ).get_json()["result"]["task"]
    history = [(m["role"], m["parts"][0]["text"]) for m in got["history"]]

    # The task reports a final state, so the follow-up must have reached the
    # model. On master it never does; the transcript is [first, follow-up,
    # "answer to: first question"] (the #6047 ordering), and even with that
    # ordering fixed the follow-up would simply sit unanswered.
    assert got["status"]["state"] == "TASK_STATE_COMPLETED"
    assert "follow-up question" in prompts, (
        f"follow-up never sent to the model; prompts={prompts}; history={history}"
    )


@pytest.mark.parametrize("failure", ["slash_command", "queue_error"])
def test_unqueueable_followup_during_generation_is_refused(
    client, monkeypatch, tmp_path, blocked_model, failure
):
    """A follow-up the steer queue cannot take is refused, not appended.

    Appending it would land between the step's snapshot and its reply commit,
    leaving the transcript as [prompt, follow-up, reply], so the follow-up
    reads as answered (gptme/gptme#6047).
    """
    import gptme.server.session_step as step_mod
    from gptme.message import Message
    from gptme.server import a2a_api
    from gptme.server.session_models import SessionManager

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    monkeypatch.setenv("GPTME_A2A_BLOCKING_TIMEOUT", "0.5")
    monkeypatch.setattr(a2a_api, "get_prompt", lambda **kw: [Message("system", "test")])
    monkeypatch.setattr(a2a_api, "_resolve_model", lambda cfg: "openai/mock-model")
    monkeypatch.setattr(step_mod, "_try_auto_name_and_notify", lambda *a, **k: None)

    first = client.post("/api/a2a", json=_send("first question")).get_json()
    task_id = first["result"]["task"]["id"]
    assert SessionManager.conversation_generating(task_id)

    if failure == "queue_error":
        # The queue itself rejects the prompt: same append fallback.
        def reject(*args, **kwargs):
            raise a2a_api.PromptQueueError("queue unavailable")

        monkeypatch.setattr(a2a_api, "queue_prompt", reject)
        text = "follow-up question"
    else:
        # A slash command is never steered, so it takes the append fallback.
        text = "/tokens"
    second = client.post("/api/a2a", json=_send(text, task_id, 2)).get_json()
    assert second["error"]["data"][0]["reason"] == "TASK_BUSY", second

    blocked_model.release.set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and SessionManager.conversation_generating(
        task_id
    ):
        time.sleep(0.05)

    got = client.post(
        "/api/a2a",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "GetTask",
            "params": {"id": task_id},
        },
    ).get_json()["result"]["task"]
    history = [(m["role"], m["parts"][0]["text"]) for m in got["history"]]
    assert history == [
        ("ROLE_USER", "first question"),
        ("ROLE_AGENT", "answer to: first question"),
    ], history
