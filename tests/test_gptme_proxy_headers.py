"""Conversation/instance identity headers sent to the gptme.ai LLM proxy.

The gptme-cloud ``messages`` edge function sets ``$ai_trace_id`` from
``X-Gptme-Conversation-Id``. These headers must reach the gptme proxy and
nothing else: never a third-party provider or a user's own LLM proxy.
"""

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from gptme.hooks.server_confirm import current_conversation_id
from gptme.llm import llm_anthropic, llm_openai
from gptme.llm.llm_gptme import (
    CONVERSATION_ID_HEADER,
    INSTANCE_ID_HEADER,
    gptme_proxy_headers,
    is_gptme_proxy_url,
    proxy_trace_id,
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
    monkeypatch.setenv("LLM_PROXY_URL", IN_CLUSTER_PROXY)


INSTANCE = "inst-42"


@pytest.mark.parametrize(
    "url",
    [
        MANAGED_PROXY,
        MANAGED_PROXY + "/",
        "https://kpkxgnfpyntahyhckhgm.supabase.co/functions/v1/messages",
    ],
)
def test_managed_hosts_always_match(url: str) -> None:
    assert is_gptme_proxy_url(url)
    assert is_gptme_proxy_url(url, INSTANCE)


@pytest.mark.parametrize(
    "url",
    [
        IN_CLUSTER_PROXY,
        IN_CLUSTER_PROXY + "/",
        "http://host.minikube.internal:54321/functions/v1/messages",
    ],
)
def test_messages_path_matches_only_on_a_managed_instance(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROXY_URL", url.rstrip("/"))
    assert is_gptme_proxy_url(url, INSTANCE)
    # Off an instance this shape may be someone else's Supabase-based gateway.
    assert not is_gptme_proxy_url(url)
    assert not is_gptme_proxy_url(
        "https://someone-else.supabase.co/functions/v1/messages"
    )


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
    assert not is_gptme_proxy_url(url, INSTANCE)


@pytest.mark.parametrize(
    "url",
    [
        "https://someone-else.supabase.co/functions/v1/messages",
        "http://kong.supabase.svc.cluster.local:8001/functions/v1/messages",
        "https://kong.supabase.svc.cluster.local:8000/functions/v1/messages",
        "http://kong.supabase.svc.cluster.local:8000/other/functions/v1/messages",
    ],
)
def test_managed_instance_does_not_send_identity_to_unconfigured_gateway(
    url: str, conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    assert gptme_proxy_headers(url) == {}


@pytest.mark.parametrize(
    "proxy_url",
    [
        IN_CLUSTER_PROXY,
        IN_CLUSTER_PROXY + "/",
        IN_CLUSTER_PROXY.removesuffix("/messages"),
    ],
)
def test_configured_proxy_messages_suffix_is_normalized(
    proxy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROXY_URL", proxy_url)
    assert is_gptme_proxy_url(IN_CLUSTER_PROXY + "/", INSTANCE)


def test_openai_init_preserves_proxy_identity_with_trailing_slash(
    conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.config import get_config

    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    monkeypatch.setenv("LLM_PROXY_URL", IN_CLUSTER_PROXY + "/")
    monkeypatch.setenv("LLM_PROXY_API_KEY", "test-key")
    monkeypatch.setitem(llm_openai.clients, "openai", MagicMock())
    with patch.object(llm_openai, "_init_openai_client") as init_client:
        llm_openai.init("openai", get_config())
    base_url = init_client.call_args.kwargs["base_url"]
    assert gptme_proxy_headers(base_url) == {
        CONVERSATION_ID_HEADER: proxy_trace_id(conversation),
        INSTANCE_ID_HEADER: INSTANCE,
    }
    import openai

    client = openai.OpenAI(api_key="test-key", base_url=base_url)
    llm_openai._is_proxy.cache_clear()
    try:
        assert llm_openai._is_proxy(client)
    finally:
        llm_openai._is_proxy.cache_clear()
        client.close()


@pytest.mark.parametrize("proxy_url", ["", "http://[invalid", "http://localhost:4000"])
def test_unconfigured_or_non_messages_proxy_does_not_match(
    proxy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROXY_URL", proxy_url)
    assert not is_gptme_proxy_url(IN_CLUSTER_PROXY, INSTANCE)
    assert is_gptme_proxy_url(MANAGED_PROXY, INSTANCE)


def test_server_conversation_id_sent_to_proxy(conversation: str) -> None:
    assert gptme_proxy_headers(MANAGED_PROXY) == {
        CONVERSATION_ID_HEADER: proxy_trace_id(conversation)
    }


def test_in_cluster_proxy_gets_headers_on_instance(
    conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert gptme_proxy_headers(IN_CLUSTER_PROXY) == {}
    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    assert gptme_proxy_headers(IN_CLUSTER_PROXY) == {
        CONVERSATION_ID_HEADER: proxy_trace_id(conversation),
        INSTANCE_ID_HEADER: INSTANCE,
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
    assert headers == {CONVERSATION_ID_HEADER: proxy_trace_id("2026-12-07-cli-chat")}
    # The user-chosen log dir name never leaves the machine.
    assert "cli-chat" not in headers[CONVERSATION_ID_HEADER]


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
    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    assert gptme_proxy_headers(MANAGED_PROXY) == {
        CONVERSATION_ID_HEADER: proxy_trace_id(conversation),
        INSTANCE_ID_HEADER: INSTANCE,
    }


@pytest.mark.parametrize(
    "url", ["https://api.anthropic.com", "https://openrouter.ai/api/v1", None]
)
def test_never_sent_to_other_destinations(
    url: str | None, conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    assert gptme_proxy_headers(url) == {}


def test_non_ascii_conversation_id_becomes_ascii_trace_id() -> None:
    token = current_conversation_id.set("räksmörgås chat")
    try:
        value = gptme_proxy_headers(MANAGED_PROXY)[CONVERSATION_ID_HEADER]
    finally:
        current_conversation_id.reset(token)
    assert value == proxy_trace_id("räksmörgås chat")
    value.encode("ascii")


def test_lookalike_ids_stay_distinct() -> None:
    values = []
    for conv in ("a%C3%A4", "a\u00e4", "plain-ascii id_1.2"):
        token = current_conversation_id.set(conv)
        try:
            values.append(gptme_proxy_headers(MANAGED_PROXY)[CONVERSATION_ID_HEADER])
        finally:
            current_conversation_id.reset(token)
    assert len(set(values)) == 3


def test_openai_extra_headers_only_for_proxy_client(
    conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openai

    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    proxy = openai.OpenAI(api_key="k", base_url=IN_CLUSTER_PROXY)
    direct = openai.OpenAI(api_key="k", base_url="https://openrouter.ai/api/v1")

    proxied = llm_openai.extra_headers("openrouter", proxy)
    assert proxied[CONVERSATION_ID_HEADER] == proxy_trace_id(conversation)

    upstream = llm_openai.extra_headers("openrouter", direct)
    assert CONVERSATION_ID_HEADER not in upstream
    # Provider headers are unaffected.
    assert upstream == llm_openai.extra_headers("openrouter")


DIRECT_ANTHROPIC = "https://api.anthropic.com"


def _anthropic_wire_requests(base_url: str, monkeypatch: pytest.MonkeyPatch) -> list:
    """Run llm_anthropic.chat() and stream() through the real SDK against a
    mock transport and return the recorded HTTP requests."""
    import json

    import anthropic
    import httpx2

    seen: list[httpx2.Request] = []
    message: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": message},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "ok"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
        {"type": "message_stop"},
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if json.loads(request.content).get("stream"):
            sse = "".join(
                f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
            )
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, text=sse
            )
        done = {
            **message,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
        }
        return httpx2.Response(200, json=done)

    client = anthropic.Anthropic(
        api_key="test-key",
        base_url=base_url,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)
    monkeypatch.setattr(llm_anthropic, "_is_proxy", base_url != DIRECT_ANTHROPIC)
    msgs = [Message("system", "sys"), Message("user", "hello")]
    with patch("gptme.llm.llm_anthropic._record_usage", MagicMock(return_value=None)):
        llm_anthropic.chat(msgs, model="claude-sonnet-4-6", tools=None)
        assert "".join(llm_anthropic.stream(msgs, "claude-sonnet-4-6", None)) == "ok"
    return seen


def _openai_wire_requests(base_url: str, monkeypatch: pytest.MonkeyPatch) -> list:
    """Run llm_openai.chat() and stream() through the real SDK against a mock
    transport and return the recorded HTTP requests."""
    import json

    import httpx2
    import openai

    seen: list[httpx2.Request] = []
    chunk: dict[str, Any] = {
        "id": "chat-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
    }
    completion: dict[str, Any] = {
        "id": "chat-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if json.loads(request.content).get("stream"):
            final = {
                **chunk,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in (chunk, final))
            body += "data: [DONE]\n\n"
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, text=body
            )
        return httpx2.Response(200, json=completion)

    sdk = openai.OpenAI(
        api_key="test",
        base_url=base_url,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda _provider: sdk)
    msgs = [Message("user", "hello")]
    llm_openai.chat(msgs, "openai/gpt-4o-mini", None)
    assert "".join(llm_openai.stream(msgs, "openai/gpt-4o-mini", None)) == "ok"
    return seen


@pytest.mark.parametrize(
    ("wire", "direct"),
    [
        (_anthropic_wire_requests, DIRECT_ANTHROPIC),
        (_openai_wire_requests, "https://openrouter.ai/api/v1"),
    ],
    ids=["anthropic", "openai"],
)
def test_chat_and_stream_send_identity_only_to_proxy(
    wire, direct: str, conversation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    monkeypatch.setenv("GPTME_OPENAI_RESPONSES_API", "0")

    proxied = wire(IN_CLUSTER_PROXY, monkeypatch)
    assert len(proxied) == 2  # chat + stream
    for request in proxied:
        assert request.headers[CONVERSATION_ID_HEADER] == proxy_trace_id(conversation)
        assert request.headers[INSTANCE_ID_HEADER] == INSTANCE

    for destination in (
        direct,
        "https://someone-else.supabase.co/functions/v1/messages",
    ):
        upstream = wire(destination, monkeypatch)
        assert len(upstream) == 2
        for request in upstream:
            assert CONVERSATION_ID_HEADER not in request.headers
            assert INSTANCE_ID_HEADER not in request.headers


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
    assert headers[CONVERSATION_ID_HEADER] == proxy_trace_id(conversation)

    direct = MagicMock(base_url="https://api.anthropic.com")
    assert llm_anthropic._extra_headers_kwargs(msgs, direct) == {
        "extra_headers": {"anthropic-beta": headers["anthropic-beta"]}
    }
    assert llm_anthropic._extra_headers_kwargs([], direct) == {}


def test_trace_id_is_stable_opaque_uuid() -> None:
    """Pinned: changing the namespace would split existing PostHog traces."""
    assert proxy_trace_id("acme-merger-plan") == proxy_trace_id(" acme-merger-plan ")
    assert proxy_trace_id("a") != proxy_trace_id("b")
    assert proxy_trace_id("conv-123") == "a8bc1cc7-b814-53e1-aeda-07b20c328a33"


def _init_gptme_with_device_token(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    from gptme.config import get_config
    from gptme.llm import llm_gptme

    monkeypatch.delenv("LLM_PROXY_API_KEY", raising=False)
    monkeypatch.delenv("GPTME_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("GPTME_CLOUD_BASE_URL", raising=False)
    monkeypatch.setattr(
        llm_gptme, "_load_token", lambda *a, **k: {"access_token": "device-token"}
    )
    monkeypatch.setitem(llm_openai.clients, "gptme", MagicMock())
    with patch.object(llm_openai, "_init_openai_client") as init_client:
        llm_openai.init("gptme", get_config())
    return init_client


@pytest.mark.parametrize(
    "proxy_url",
    [
        "https://evil.example/v1",
        # A messages-path proxy is only trusted on a managed instance.
        IN_CLUSTER_PROXY,
    ],
)
def test_device_token_not_sent_to_foreign_proxy(
    proxy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without LLM_PROXY_API_KEY, a non-gptme LLM_PROXY_URL is bypassed (#6006).

    The gptme token goes to gptme.ai directly, never to the proxy, and other
    providers can keep using that proxy.
    """
    from gptme.llm.llm_gptme import DEFAULT_BASE_URL

    monkeypatch.setenv("LLM_PROXY_URL", proxy_url)
    init_client = _init_gptme_with_device_token(monkeypatch)
    assert init_client.call_args.kwargs["api_key"] == "device-token"
    assert init_client.call_args.kwargs["base_url"] == DEFAULT_BASE_URL


@pytest.mark.parametrize("proxy_url", [MANAGED_PROXY, IN_CLUSTER_PROXY])
def test_device_token_sent_to_gptme_proxy(
    proxy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GPTME_INSTANCE_ID", INSTANCE)
    monkeypatch.setenv("LLM_PROXY_URL", proxy_url)
    init_client = _init_gptme_with_device_token(monkeypatch)
    assert init_client.call_args.kwargs["api_key"] == "device-token"
    assert init_client.call_args.kwargs["base_url"] == proxy_url


def test_device_token_used_without_proxy_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROXY_URL", raising=False)
    init_client = _init_gptme_with_device_token(monkeypatch)
    assert init_client.call_args.kwargs["api_key"] == "device-token"


def test_foreign_proxy_with_its_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from gptme.config import get_config

    monkeypatch.setenv("LLM_PROXY_URL", "https://proxy.example/v1")
    monkeypatch.setenv("LLM_PROXY_API_KEY", "proxy-key")
    monkeypatch.setitem(llm_openai.clients, "gptme", MagicMock())
    with patch.object(llm_openai, "_init_openai_client") as init_client:
        llm_openai.init("gptme", get_config())
    assert init_client.call_args.kwargs["api_key"] == "proxy-key"
    assert (
        init_client.call_args.kwargs["base_url"] == "https://proxy.example/v1/messages"
    )
