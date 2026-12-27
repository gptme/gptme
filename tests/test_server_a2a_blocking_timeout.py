"""A2A blocking timeout parsing must fall back to default on invalid values."""

import pytest

flask = pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)


def _send_message_request(text: str, request_id: int = 1) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "SendMessage",
        "params": {
            "message": {
                "role": "ROLE_USER",
                "parts": [{"text": text}],
                "messageId": f"client-message-{request_id}",
            }
        },
    }


@pytest.mark.parametrize("raw_timeout", ["", "abc", "120s", "nan", "-5"])
def test_a2a_invalid_blocking_timeout_falls_back_to_default(
    client, monkeypatch, tmp_path, raw_timeout
):
    """Invalid GPTME_A2A_BLOCKING_TIMEOUT values must fall back to the default."""
    import gptme.server.a2a_api as a2a_api_module
    from gptme.message import Message

    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    monkeypatch.setenv("GPTME_A2A_BLOCKING_TIMEOUT", raw_timeout)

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
        session.generating = False

    monkeypatch.setattr(
        a2a_api_module, "get_prompt", lambda **kw: [Message("system", "test")]
    )
    monkeypatch.setattr(
        a2a_api_module, "_resolve_model", lambda chat_config: "openai/gpt-4o-mini"
    )
    monkeypatch.setattr(a2a_api_module, "_start_step_thread", fake_start_step_thread)

    response = client.post("/api/a2a", json=_send_message_request("idle"))

    assert response.status_code == 200
    assert "error" not in response.get_json()
    assert (
        a2a_api_module._blocking_timeout()
        == a2a_api_module.DEFAULT_A2A_BLOCKING_TIMEOUT
    )
