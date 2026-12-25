"""Selector deadlines reach the real SDK's transport, not just retry accounting."""

import json
from typing import Any
from unittest.mock import Mock

import pytest

from gptme.context.selector import ContextItem, ContextSelectorConfig, LLMSelector
from gptme.hooks import clear_hooks
from gptme.llm import recovery


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
@pytest.mark.parametrize("client_timeout", [600.0, 2.0])
@pytest.mark.parametrize("structured", [False, True])
def test_selector_caps_transport_timeout(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    client_timeout: float,
    structured: bool,
) -> None:
    import gptme.llm as llm
    from gptme.llm import llm_anthropic, llm_openai

    clear_hooks()
    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    now = [1000.0]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: now[0])
    sent: list[dict[str, float]] = []
    text = "<selected>item1</selected>"
    http: Any
    sdk: Any
    payload: dict[str, Any]
    if provider == "anthropic":
        import httpx2
        from anthropic import Anthropic

        http, sdk = httpx2, Anthropic
        model = "anthropic/claude-sonnet-4-6"
        payload = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    else:
        import httpx
        from openai import OpenAI

        http, sdk = httpx, OpenAI
        model = "openai/gpt-4o-mini"
        payload = {
            "id": "chat_test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def respond(request: Any) -> Any:
        sent.append(request.extensions["timeout"])
        return http.Response(
            200,
            content=json.dumps(payload),
            headers={"content-type": "application/json"},
        )

    original_timeout = (
        http.Timeout(client_timeout, connect=0.5) if structured else client_timeout
    )
    with sdk(
        api_key="offline",
        timeout=original_timeout,
        max_retries=0,
        http_client=http.Client(
            transport=http.MockTransport(respond), follow_redirects=False
        ),
    ) as client:
        if provider == "anthropic":
            monkeypatch.setattr(llm_anthropic, "_anthropic", client)
            monkeypatch.setattr(llm_anthropic, "_chat_timeout", lambda: client_timeout)
        else:
            monkeypatch.setitem(llm_openai.clients, "openai", client)
        selector = LLMSelector(ContextSelectorConfig(strategy="llm", llm_model=model))
        item = Mock(
            spec=ContextItem, identifier="item1", content="git workflow", metadata={}
        )
        with recovery.recovery_scope() as main:
            main.deadline = now[0] + 5.0
            assert selector.select("git", [item]) == [item]
            now[0] += 3.0
            assert selector.select("git", [item]) == [item]
            assert main.requests == main.attempts == 0
            now[0] += 3.0
            with pytest.raises(recovery.RecoveryBudgetExceeded, match="deadline"):
                selector.select("git", [item])
        assert len(sent) == 2  # Expired selector never reaches the transport.
        for phase in ("connect", "read", "write", "pool"):
            configured = 0.5 if structured and phase == "connect" else client_timeout
            assert [t[phase] for t in sent] == [
                min(configured, 5.0),
                min(configured, 2.0),
            ]
        assert client.timeout == original_timeout
    clear_hooks()
