"""Conversation/instance identity headers sent to the gptme.ai LLM proxy.

The gptme-cloud ``messages`` edge function sets ``$ai_trace_id`` from
``X-Gptme-Conversation-Id``. These headers must reach the gptme proxy and
nothing else: never a third-party provider or a user's own LLM proxy.
"""

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from gptme.hooks.server_confirm import current_conversation_id
from gptme.llm import llm_anthropic, llm_openai
from gptme.llm.llm_gptme import (
    CONVERSATION_ID_HEADER,
    INSTANCE_ID_HEADER,
    gptme_proxy_headers,
    is_gptme_proxy_url,
)
from gptme.message import Message

MANAGED_PROXY = "https://auth.gptme.ai/functions/v1/messages"
# Managed pods get LLM_PROXY_URL = SUPABASE_URL + /functions/v1/messages, where
# SUPABASE_URL can be an in-cluster gateway rather than auth.gptme.ai.
IN_CLUSTER_PROXY = "http://kong.supabase.svc.cluster.local:8000/functions/v1/messages"


@pytest.fixture
def conversation() -> Iterator[str]:
    token = current_conversation_id.set("conv-123")
    try:
        yield "conv-123"
    finally:
        current_conversation_id.reset(token)


@pytest.fixture(autouse=True)
def _no_instance_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GPTME_INSTANCE_ID", raising=False)


@pytest.mark.parametrize(
    "url",
    [
        MANAGED_PROXY,
        MANAGED_PROXY + "/",
        "https://kpkxgnfpyntahyhckhgm.supabase.co/functions/v1/messages",
        IN_CLUSTER_PROXY,
        "http://127.0.0.1:54321/functions/v1/messages",
    ],
)
def test_gptme_proxy_urls_match(url: str) -> None:
    assert is_gptme_proxy_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.anthropic.com",
        "https://api.openai.com/v1",
        "https://openrouter.ai/api/v1",
        "http://localhost:4000",  # a user's own LiteLLM-style proxy
        "https://proxy.example.com/messages",
        "https://example.com/functions/v1/messages-other",
        "",
    ],
)
def test_other_urls_do_not_match(url: str) -> None:
    assert not is_gptme_proxy_url(url)


def test_server_conversation_id_sent_to_proxy(conversation: str) -> None:
    assert gptme_proxy_headers(MANAGED_PROXY) == {CONVERSATION_ID_HEADER: conversation}
    assert gptme_proxy_headers(IN_CLUSTER_PROXY) == {
        CONVERSATION_ID_HEADER: conversation
    }


def test_cli_conversation_id_sent_to_proxy() -> None:
    token = current_conversation_id.set(None)
    try:
        with patch(
            "gptme.telemetry.get_conversation_context",
            return_value=("2026-12-07-cli-chat", None),
        ):
            headers = gptme_proxy_headers(MANAGED_PROXY)
    finally:
        current_conversation_id.reset(token)
    assert headers == {CONVERSATION_ID_HEADER: "2026-12-07-cli-chat"}


def test_no_headers_without_identity() -> None:
    token = current_conversation_id.set(None)
    try:
        with patch(
            "gptme.telemetry.get_conversation_context", return_value=(None, None)
        ):
            assert gptme_proxy_headers(MANAGED_PROXY) == {}
    finally:
        current_conversation_id.reset(token)


def test_instance_id_sent_when_set(
    conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", "inst-42")
    assert gptme_proxy_headers(MANAGED_PROXY) == {
        CONVERSATION_ID_HEADER: conversation,
        INSTANCE_ID_HEADER: "inst-42",
    }


@pytest.mark.parametrize(
    "url", ["https://api.anthropic.com", "https://openrouter.ai/api/v1", None]
)
def test_never_sent_to_other_destinations(
    url: str | None, conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", "inst-42")
    assert gptme_proxy_headers(url) == {}


def test_non_ascii_conversation_id_is_percent_encoded() -> None:
    token = current_conversation_id.set("räksmörgås chat")
    try:
        value = gptme_proxy_headers(MANAGED_PROXY)[CONVERSATION_ID_HEADER]
    finally:
        current_conversation_id.reset(token)
    assert value == "r%C3%A4ksm%C3%B6rg%C3%A5s chat"
    value.encode("ascii")


def test_openai_extra_headers_only_for_proxy_client(conversation: str) -> None:
    import openai

    proxy = openai.OpenAI(api_key="k", base_url=IN_CLUSTER_PROXY)
    direct = openai.OpenAI(api_key="k", base_url="https://openrouter.ai/api/v1")

    proxied = llm_openai.extra_headers("openrouter", proxy)
    assert proxied[CONVERSATION_ID_HEADER] == conversation

    upstream = llm_openai.extra_headers("openrouter", direct)
    assert CONVERSATION_ID_HEADER not in upstream
    # Provider headers are unaffected.
    assert upstream == llm_openai.extra_headers("openrouter")


def _anthropic_wire_requests(base_url: str, monkeypatch: pytest.MonkeyPatch) -> list:
    """Run llm_anthropic.chat() and stream() through the real SDK against a
    mock transport and return the recorded HTTP requests."""
    import anthropic
    import httpx2

    seen: list[httpx2.Request] = []
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=message)

    client = anthropic.Anthropic(
        api_key="test-key",
        base_url=base_url,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    monkeypatch.setattr(
        llm_anthropic, "_is_proxy", base_url != "https://api.anthropic.com"
    )
    msgs = [Message("system", "sys"), Message("user", "hello")]
    with patch("gptme.llm.llm_anthropic._record_usage", MagicMock(return_value=None)):
        llm_anthropic.chat(msgs, model="claude-sonnet-4-6", tools=None)
    return seen


def test_anthropic_chat_sends_conversation_id_to_proxy(
    conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", "inst-42")
    seen = _anthropic_wire_requests(IN_CLUSTER_PROXY, monkeypatch)
    assert len(seen) == 1
    assert seen[0].headers[CONVERSATION_ID_HEADER] == conversation
    assert seen[0].headers[INSTANCE_ID_HEADER] == "inst-42"


def test_anthropic_chat_omits_headers_for_direct_api(
    conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", "inst-42")
    seen = _anthropic_wire_requests("https://api.anthropic.com", monkeypatch)
    assert len(seen) == 1
    assert CONVERSATION_ID_HEADER not in seen[0].headers
    assert INSTANCE_ID_HEADER not in seen[0].headers


def test_anthropic_headers_merge_with_compaction_beta(conversation: str) -> None:
    msgs = [
        Message(
            "assistant",
            "[compacted]",
            metadata={"anthropic_compaction_block": {"type": "compaction"}},
        )
    ]
    proxy = MagicMock(base_url=MANAGED_PROXY)
    headers = llm_anthropic._extra_headers_kwargs(msgs, proxy)["extra_headers"]
    assert headers["anthropic-beta"]
    assert headers[CONVERSATION_ID_HEADER] == conversation

    direct = MagicMock(base_url="https://api.anthropic.com")
    assert llm_anthropic._extra_headers_kwargs(msgs, direct) == {
        "extra_headers": {"anthropic-beta": headers["anthropic-beta"]}
    }
    assert llm_anthropic._extra_headers_kwargs([], direct) == {}
