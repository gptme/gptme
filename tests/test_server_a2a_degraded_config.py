"""A2A resume must refuse a degraded or unreadable config.toml before mutating.

step() refuses such configs, so a resume that first appended the user message
and cleared the failure sentinel would leave an unanswered turn in the log and
lose the failure evidence; a retry after repairing config.toml would then send
the message twice.
"""

from typing import cast

import pytest

flask = pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

DEGRADED_TOML = "[chat]\nmax_tokens = -1\n"
CORRUPT_TOML = "[chat\nbroken = !!!\n"


def _send(text: str, task_id: str | None = None, request_id: int = 1) -> dict:
    message: dict = {
        "role": "ROLE_USER",
        "parts": [{"text": text}],
        "messageId": f"client-message-{request_id}",
    }
    if task_id is not None:
        message["taskId"] = task_id
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "SendMessage",
        "params": {"message": message},
    }


@pytest.mark.parametrize(
    "config_toml", [DEGRADED_TOML, CORRUPT_TOML], ids=["degraded", "corrupt"]
)
def test_a2a_resume_refuses_bad_config_without_mutating(
    client, monkeypatch, tmp_path, config_toml
):
    import gptme.server.a2a_api as a2a_api_module
    import gptme.server.session_step as session_step_module
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.api_v2_common import EventType

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    starts: list[str] = []

    def fake_start_step_thread(conversation_id, session, model, workspace, **_kw):
        starts.append(conversation_id)
        manager = LogManager.load(conversation_id, lock=False)
        manager.append(Message("assistant", "A2A response"))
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

    monkeypatch.setattr(
        a2a_api_module, "get_prompt", lambda **_kw: [Message("system", "test")]
    )
    monkeypatch.setattr(
        a2a_api_module, "_resolve_model", lambda chat_config: "openai/gpt-4o-mini"
    )
    monkeypatch.setattr(a2a_api_module, "_start_step_thread", fake_start_step_thread)

    created = client.post("/api/a2a", json=_send("hello"))
    task_id = created.get_json()["result"]["task"]["id"]
    assert starts == [task_id]

    logdir = tmp_path / task_id
    a2a_api_module._write_failure_sentinel(task_id, RuntimeError("boom"))
    (logdir / "config.toml").write_text(config_toml, encoding="utf-8")
    log_before = (logdir / "conversation.jsonl").read_bytes()

    resumed = client.post("/api/a2a", json=_send("follow-up", task_id, 2))

    error = resumed.get_json()["error"]
    assert error["data"][0]["reason"] == "CONFIG_INVALID"
    assert (logdir / "conversation.jsonl").read_bytes() == log_before
    assert a2a_api_module._read_failure_sentinel(task_id) is not None
    assert starts == [task_id]
