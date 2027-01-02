"""``MessageMetadata.served_model``: the model id the provider actually served.

Contract: the raw, unprefixed model string exactly as reported in the provider
response. Recorded whenever the response carries a non-empty model string —
including when it equals the requested model (presence = verified). Absent when
the provider did not report one. Independent of ``resolved_model``.
"""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

from gptme.llm import llm_anthropic, llm_openai, llm_openai_subscription
from gptme.llm.llm_openai import _record_usage
from gptme.llm.models import get_model
from gptme.llm.openai_responses import (
    _stream_responses_events,
    served_model_from,
)
from gptme.message import Message


def _drain(gen) -> tuple[str, Any]:
    parts: list[str] = []
    while True:
        try:
            parts.append(next(gen))
        except StopIteration as exc:
            return "".join(parts), exc.value


def _chat_usage():
    from openai.types.completion_usage import CompletionUsage

    return CompletionUsage.model_validate(
        {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    )


def _responses_usage():
    from openai.types.responses.response_usage import ResponseUsage

    return ResponseUsage.model_validate(
        {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    )


@pytest.fixture(autouse=True)
def _no_effort(monkeypatch):
    monkeypatch.delenv("GPTME_THINKING_EFFORT", raising=False)


# --- helper --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        ({"model": "gpt-5.6-sol"}, "gpt-5.6-sol"),
        (SimpleNamespace(model="claude-sonnet-4-6"), "claude-sonnet-4-6"),
        ({"model": ""}, None),
        ({"model": "   "}, None),
        ({"model": None}, None),
        ({}, None),
        (SimpleNamespace(), None),
        (MagicMock(), None),  # non-string attribute (e.g. test mocks)
        (None, None),
    ],
)
def test_served_model_from(obj, expected):
    assert served_model_from(obj) == expected


# --- shared Responses event loop ------------------------------------------------


def test_responses_events_model_callback_prefers_completed():
    seen: list[str] = []
    events = [
        {"type": "response.created", "response": {"model": "gpt-5.6-sol-early"}},
        {"type": "response.in_progress", "response": {"model": "gpt-5.6-sol-mid"}},
        {"type": "response.output_text.delta", "delta": "hi"},
        {"type": "response.completed", "response": {"model": "gpt-5.6-sol"}},
    ]
    text = "".join(_stream_responses_events(events, model_callback=seen.append))
    assert text == "hi"
    # Last non-empty value wins -> the completed event's model.
    assert seen[-1] == "gpt-5.6-sol"


def test_responses_events_model_from_created_when_completed_lacks_it():
    seen: list[str] = []
    events = [
        {"type": "response.created", "response": {"model": "gpt-5.6-sol"}},
        {"type": "response.output_text.delta", "delta": "hi"},
        {"type": "response.done", "response": {"model": ""}},
    ]
    list(_stream_responses_events(events, model_callback=seen.append))
    assert seen == ["gpt-5.6-sol"]


def test_responses_events_model_fires_before_usage():
    order: list[str] = []
    events = [
        {
            "type": "response.completed",
            "response": {"model": "gpt-5", "usage": {"input_tokens": 1}},
        },
    ]
    list(
        _stream_responses_events(
            events,
            usage_callback=lambda u: order.append("usage"),
            model_callback=lambda m: order.append(f"model:{m}"),
        )
    )
    assert order == ["model:gpt-5", "usage"]


def test_responses_events_no_model_no_callback():
    seen: list[str] = []
    events = [
        {"type": "response.created", "response": {}},
        {"type": "response.output_text.delta", "delta": "hi"},
        {"type": "response.completed", "response": {"usage": None}},
    ]
    list(_stream_responses_events(events, model_callback=seen.append))
    assert seen == []


# --- openai-subscription --------------------------------------------------------


class _FakeSSE:
    def __init__(self, events: list[dict[str, Any]]):
        import json

        self.status_code = 200
        self._lines = [f"data: {json.dumps(e)}".encode() for e in events]

    def iter_lines(self):
        yield from self._lines

    def close(self):
        pass


@contextmanager
def _mock_subscription(events: list[dict[str, Any]]) -> Iterator[None]:
    auth = llm_openai_subscription.SubscriptionAuth(
        access_token="x", refresh_token="y", account_id="acct", expires_at=1e12
    )
    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=_FakeSSE(events),
        ),
    ):
        yield


def _drain_subscription(events: list[dict[str, Any]]) -> tuple[str, Any]:
    with _mock_subscription(events):
        return _drain(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )


def test_subscription_records_served_model_equal_to_requested():
    """Live shape: the ChatGPT backend echoes the requested model on every event."""
    _, metadata = _drain_subscription(
        [
            {"type": "response.created", "response": {"model": "gpt-5.6-sol"}},
            {"type": "response.in_progress", "response": {"model": "gpt-5.6-sol"}},
            {"type": "response.output_text.delta", "delta": "ok"},
            {
                "type": "response.completed",
                "response": {
                    "model": "gpt-5.6-sol",
                    "usage": {"input_tokens": 10, "output_tokens": 2},
                },
            },
        ]
    )
    assert metadata["served_model"] == "gpt-5.6-sol"
    assert metadata["usage"]["input_tokens"] == 10


def test_subscription_served_model_on_effort_only_path():
    """No usage on response.done -> effort-only metadata still carries served_model."""
    _, metadata = _drain_subscription(
        [
            {"type": "response.created", "response": {"model": "gpt-5.6-sol"}},
            {"type": "response.done"},
        ]
    )
    assert metadata == {"reasoning_effort": "medium", "served_model": "gpt-5.6-sol"}


def test_subscription_missing_model_leaves_key_absent():
    _, metadata = _drain_subscription([{"type": "response.done"}])
    assert metadata == {"reasoning_effort": "medium"}


def test_subscription_non_streaming_chat_complete_keeps_served_model():
    """reply() non-streaming mode goes through _chat_complete -> chat_with_metadata;
    the stream's metadata (incl. served_model) must reach the message."""
    from gptme.llm import _chat_complete

    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": {"model": "gpt-5.6-sol"}},
        {"type": "response.output_text.delta", "delta": "ok"},
        {
            "type": "response.completed",
            "response": {
                "model": "gpt-5.6-sol",
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        },
    ]
    auth = llm_openai_subscription.SubscriptionAuth(
        access_token="x", refresh_token=None, account_id="acct", expires_at=1e12
    )
    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=_FakeSSE(events),
        ),
    ):
        content, metadata = _chat_complete(
            [Message(role="user", content="hello")],
            "openai-subscription/gpt-5.6-sol",
            None,
        )
    assert content == "ok"
    assert metadata is not None
    assert metadata["model"] == "openai-subscription/gpt-5.6-sol"
    assert metadata["served_model"] == "gpt-5.6-sol"
    assert metadata["usage"]["output_tokens"] == 2


def test_subscription_chat_still_returns_plain_text():
    with patch.object(
        llm_openai_subscription,
        "stream",
        side_effect=lambda *a, **k: _gen_with_return(["o", "k"], {"x": 1}),
    ):
        assert (
            llm_openai_subscription.chat([Message(role="user", content="hi")], "m")
            == "ok"
        )
        assert llm_openai_subscription.chat_with_metadata(
            [Message(role="user", content="hi")], "m"
        ) == ("ok", {"x": 1})


def _gen_with_return(parts: list[str], value: Any):
    yield from parts
    return value


# --- OpenAI-compatible: _record_usage ----------------------------------------------


def test_record_usage_served_model_with_and_without_usage():
    with_usage = _record_usage(_chat_usage(), "openai/gpt-5", served_model="gpt-5")
    assert with_usage is not None
    assert with_usage["served_model"] == "gpt-5"
    assert with_usage["model"] == "openai/gpt-5"

    assert _record_usage(None, "openai/gpt-5", served_model="gpt-5-2026-08-01") == {
        "model": "openai/gpt-5",
        "served_model": "gpt-5-2026-08-01",
    }
    assert "served_model" not in (_record_usage(_chat_usage(), "openai/gpt-5") or {})
    assert _record_usage(None, "openai/gpt-5") is None


def test_record_usage_served_model_independent_of_resolved_model():
    metadata = _record_usage(
        None,
        "openrouter/deepseek/deepseek-v4-flash",
        resolved_model="openrouter/deepseek/deepseek-v4-flash@together",
        served_model="deepseek/deepseek-v4-flash-0731",
    )
    assert metadata == {
        "model": "openrouter/deepseek/deepseek-v4-flash",
        "resolved_model": "openrouter/deepseek/deepseek-v4-flash@together",
        "served_model": "deepseek/deepseek-v4-flash-0731",
    }


# --- OpenAI-compatible: chat() --------------------------------------------------


def _completion(model: Any, usage: Any = None):
    ns = SimpleNamespace(
        usage=usage,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="ok", tool_calls=None),
            )
        ],
    )
    if model is not None:
        ns.model = model
    return ns


def _mock_chat_client(monkeypatch, completion):
    raw_resp = SimpleNamespace(parse=lambda: completion, headers={})
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=Mock(return_value=raw_resp))
            )
        )
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)


def test_chat_completions_records_served_model(monkeypatch):
    _mock_chat_client(monkeypatch, _completion("gpt-4o-2024-08-06", _chat_usage()))
    _, metadata = llm_openai.chat(
        [Message(role="user", content="hi")], "openai/gpt-4o", None
    )
    assert metadata is not None
    assert metadata["served_model"] == "gpt-4o-2024-08-06"
    assert metadata["usage"]["input_tokens"] == 100


def test_chat_completions_served_equal_to_requested_without_usage(monkeypatch):
    _mock_chat_client(monkeypatch, _completion("gpt-4o", None))
    _, metadata = llm_openai.chat(
        [Message(role="user", content="hi")], "openai/gpt-4o", None
    )
    assert metadata == {"model": "openai/gpt-4o", "served_model": "gpt-4o"}


def test_chat_completions_missing_model_key_absent(monkeypatch):
    _mock_chat_client(monkeypatch, _completion(None, _chat_usage()))
    _, metadata = llm_openai.chat(
        [Message(role="user", content="hi")], "openai/gpt-4o", None
    )
    assert metadata is not None
    assert "served_model" not in metadata


def test_chat_responses_api_records_served_model(monkeypatch):
    response = SimpleNamespace(
        model="gpt-5-2026-08-07",
        usage=_responses_usage(),
        output=[
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="ok")],
            )
        ],
    )
    client = SimpleNamespace(
        responses=SimpleNamespace(create=Mock(return_value=response))
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: True)

    _, metadata = llm_openai.chat(
        [Message(role="user", content="hi")], "openai/gpt-5", None
    )
    assert metadata is not None
    assert metadata["served_model"] == "gpt-5-2026-08-07"


# --- OpenAI-compatible: stream() ------------------------------------------------


def _chunk(
    content: str | None, model: Any = None, usage: Any = None, finish_reason=None
):
    ns = SimpleNamespace(
        usage=usage,
        choices=(
            [
                SimpleNamespace(
                    finish_reason=finish_reason,
                    delta=SimpleNamespace(
                        reasoning_content=None,
                        reasoning=None,
                        content=content,
                        tool_calls=None,
                    ),
                )
            ]
            if content is not None or finish_reason is not None
            else []
        ),
    )
    if model is not None:
        ns.model = model
    return ns


def _mock_stream_client(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[SimpleNamespace],
    *,
    finish_reason: str = "stop",
) -> None:
    # A completed stream has a terminal choice before an optional usage chunk.
    chunks = list(chunks)
    terminal = _chunk(None, finish_reason=finish_reason)
    chunks.insert(
        len(chunks) - 1 if chunks and not chunks[-1].choices else len(chunks), terminal
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=Mock(return_value=chunks))
        )
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: False)


def test_stream_completions_records_served_model_with_usage(monkeypatch):
    _mock_stream_client(
        monkeypatch,
        [
            _chunk("o", model="gpt-4o-2024-08-06"),
            _chunk("k", model="gpt-4o-2024-08-06"),
            _chunk(None, model="gpt-4o-2024-08-06", usage=_chat_usage()),
        ],
    )
    text, metadata = _drain(
        llm_openai.stream([Message(role="user", content="hi")], "openai/gpt-4o", None)
    )
    assert text == "ok"
    assert metadata["served_model"] == "gpt-4o-2024-08-06"
    assert metadata["usage"]["output_tokens"] == 50


def test_stream_completions_served_model_without_usage_chunk(monkeypatch):
    _mock_stream_client(monkeypatch, [_chunk("ok", model="gpt-4o")])
    _, metadata = _drain(
        llm_openai.stream([Message(role="user", content="hi")], "openai/gpt-4o", None)
    )
    assert metadata == {"model": "openai/gpt-4o", "served_model": "gpt-4o"}


def test_stream_completions_usage_chunk_without_model_keeps_earlier(monkeypatch):
    """A usage chunk lacking ``model`` must not erase the earlier served value."""
    _mock_stream_client(
        monkeypatch,
        [_chunk("ok", model="gpt-4o"), _chunk(None, usage=_chat_usage())],
    )
    _, metadata = _drain(
        llm_openai.stream([Message(role="user", content="hi")], "openai/gpt-4o", None)
    )
    assert metadata["served_model"] == "gpt-4o"


def test_stream_completions_missing_model_key_absent(monkeypatch):
    _mock_stream_client(monkeypatch, [_chunk("ok"), _chunk(None, usage=_chat_usage())])
    _, metadata = _drain(
        llm_openai.stream([Message(role="user", content="hi")], "openai/gpt-4o", None)
    )
    assert metadata is not None
    assert "served_model" not in metadata


def test_stream_responses_records_served_model(monkeypatch):
    events = [
        SimpleNamespace(
            type="response.created", response=SimpleNamespace(model="gpt-5")
        ),
        SimpleNamespace(type="response.output_text.delta", delta="ok"),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(model="gpt-5", usage=_responses_usage()),
        ),
    ]
    client = SimpleNamespace(
        responses=SimpleNamespace(create=Mock(return_value=events))
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    text, metadata = _drain(
        llm_openai._stream_responses(
            [Message(role="user", content="hi")],
            "openai/gpt-5",
            None,
            get_model("openai/gpt-5"),
        )
    )
    assert text == "ok"
    assert metadata["served_model"] == "gpt-5"
    assert metadata["usage"]["input_tokens"] == 100


def test_stream_responses_served_model_without_usage(monkeypatch):
    events = [
        SimpleNamespace(
            type="response.created", response=SimpleNamespace(model="gpt-5")
        ),
        SimpleNamespace(type="response.output_text.delta", delta="ok"),
        SimpleNamespace(type="response.completed", response=SimpleNamespace()),
    ]
    client = SimpleNamespace(
        responses=SimpleNamespace(create=Mock(return_value=events))
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)

    _, metadata = _drain(
        llm_openai._stream_responses(
            [Message(role="user", content="hi")],
            "openai/gpt-5",
            None,
            get_model("openai/gpt-5"),
        )
    )
    assert metadata == {"model": "openai/gpt-5", "served_model": "gpt-5"}


# --- Anthropic ------------------------------------------------------------------

_ANTHROPIC_MSGS = [Message("system", "You are helpful."), Message("user", "hi")]


def _anthropic_response(model: Any):
    from anthropic.types import TextBlock

    ns = SimpleNamespace(
        stop_reason="end_turn",
        content=[TextBlock(type="text", text="ok")],
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
        ),
    )
    if model is not None:
        ns.model = model
    return ns


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ("claude-sonnet-4-6", "claude-sonnet-4-6"),  # equal to requested
        ("claude-sonnet-4-6-20250929", "claude-sonnet-4-6-20250929"),
        (None, None),
    ],
)
def test_anthropic_chat_served_model(monkeypatch, reported, expected):
    client = MagicMock()
    client.messages.create.return_value = _anthropic_response(reported)
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    _, metadata = llm_anthropic.chat(_ANTHROPIC_MSGS, "claude-sonnet-4-6", None)
    assert metadata is not None
    if expected is None:
        assert "served_model" not in metadata
    else:
        assert metadata["served_model"] == expected
        assert metadata["usage"]["output_tokens"] == 5


def _anthropic_stream_events(model: Any):
    from anthropic.types import TextDelta

    message = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
        )
    )
    if model is not None:
        message.model = model
    return [
        SimpleNamespace(type="message_start", message=message),
        SimpleNamespace(
            type="content_block_delta",
            delta=TextDelta(type="text_delta", text="ok"),
        ),
        SimpleNamespace(
            type="message_delta",
            # The provider reads stop_reason from the delta to decide whether
            # unfinished native tool calls may be emitted.
            delta=SimpleNamespace(stop_reason="end_turn", stop_sequence=None),
            usage=SimpleNamespace(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=None,
                cache_read_input_tokens=None,
            ),
        ),
        SimpleNamespace(type="message_stop"),
    ]


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ("claude-sonnet-4-6", "claude-sonnet-4-6"),
        ("claude-sonnet-4-6-20250929", "claude-sonnet-4-6-20250929"),
        (None, None),
    ],
)
def test_anthropic_stream_served_model_from_message_start(
    monkeypatch, reported, expected
):
    client = MagicMock()
    cm = MagicMock()
    cm.__enter__.return_value = _anthropic_stream_events(reported)
    client.messages.stream.return_value = cm
    monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    partial: dict = {}
    text, metadata = _drain(
        llm_anthropic.stream(
            _ANTHROPIC_MSGS,
            "claude-sonnet-4-6",
            None,
            _partial=partial,
        )
    )
    assert text == "ok"
    assert metadata is not None
    assert metadata["usage"]["output_tokens"] == 5
    if expected is None:
        assert "served_model" not in metadata
        assert "served_model" not in partial["metadata"]
    else:
        assert metadata["served_model"] == expected
        # break_on_tooluse fallback (message_start partial) carries it too.
        assert partial["metadata"]["served_model"] == expected


@pytest.mark.parametrize(
    "event",
    [
        {
            "type": "response.failed",
            "response": {"error": {"code": "server_error", "message": "boom"}},
        },
        {"type": "error", "code": "server_error", "message": "boom"},
    ],
)
def test_responses_stream_failure_raises_provider_error(event: dict) -> None:
    """A failed response must raise, not end the stream as an empty reply."""
    from gptme.llm.openai_responses import ResponsesStreamError

    events = [{"type": "response.output_text.delta", "delta": "partial"}, event]
    with pytest.raises(ResponsesStreamError) as exc_info:
        list(_stream_responses_events(events))
    assert exc_info.value.code == "server_error"
    assert exc_info.value.message == "boom"
    assert "boom" in str(exc_info.value)


def test_responses_stream_incomplete_warns_and_records_usage(caplog) -> None:
    usage: list = []
    events = [
        {"type": "response.output_text.delta", "delta": "truncated"},
        {
            "type": "response.incomplete",
            "response": {
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 1, "output_tokens": 2},
            },
        },
    ]
    with caplog.at_level("WARNING", logger="gptme.llm.openai_responses"):
        text = "".join(_stream_responses_events(events, usage_callback=usage.append))
    assert text == "truncated"
    assert usage == [{"input_tokens": 1, "output_tokens": 2}]
    assert "max_output_tokens" in caplog.text


def test_responses_stream_incomplete_signals_before_usage() -> None:
    """Callers learn the response was incomplete before they record its usage."""
    order: list[str] = []
    events = [
        {
            "type": event_type,
            "response": {"usage": {"input_tokens": 1, "output_tokens": 2}},
        }
        for event_type in ("response.completed", "response.incomplete")
    ]
    for event in events:
        list(
            _stream_responses_events(
                [event],
                usage_callback=lambda u: order.append("usage"),
                incomplete_callback=lambda: order.append("incomplete"),
            )
        )
    assert order == ["usage", "incomplete", "usage"]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("finish_reason", "success"),
    [("stop", True), ("length", False), ("content_filter", False)],
)
def test_chat_completion_usage_on_cutoff(
    monkeypatch: pytest.MonkeyPatch, streaming: bool, finish_reason: str, success: bool
) -> None:
    messages = [Message("user", "hi")]
    with patch.object(llm_openai, "record_llm_request") as record:
        if streaming:
            _mock_stream_client(
                monkeypatch,
                [_chunk("ok"), _chunk(None, usage=_chat_usage())],
                finish_reason=finish_reason,
            )
            text, meta = _drain(llm_openai.stream(messages, "openai/gpt-4o", None))
        else:
            completion = _completion("gpt-4o", _chat_usage())
            completion.choices[0].finish_reason = finish_reason
            _mock_chat_client(monkeypatch, completion)
            text, meta = llm_openai.chat(messages, "openai/gpt-4o", None)

    assert text == "ok"
    assert meta is not None
    assert meta.get("incomplete", False) is (not success)
    record.assert_called_once()
    assert record.call_args.kwargs["success"] is success
    assert record.call_args.kwargs["output_tokens"] == 50


@pytest.mark.parametrize("finish_reason", ["stop", "tool_calls"])
def test_empty_chat_reply_counts_usage_as_failed(
    monkeypatch: pytest.MonkeyPatch, finish_reason: str
) -> None:
    completion = _completion("gpt-4o", _chat_usage())
    completion.choices[0].finish_reason = finish_reason
    completion.choices[0].message.content = ""
    _mock_chat_client(monkeypatch, completion)
    with (
        patch.object(llm_openai, "record_llm_request") as record,
        pytest.raises(llm_openai.EmptyResponseError),
    ):
        llm_openai.chat([Message("user", "hi")], "openai/gpt-4o", None)

    record.assert_called_once()
    assert record.call_args.kwargs["success"] is False
    assert record.call_args.kwargs["output_tokens"] == 50


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning", "refusal"])
def test_chat_reply_without_content_is_not_empty(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    completion = _completion("gpt-4o", _chat_usage())
    completion.choices[0].message.content = None
    setattr(completion.choices[0].message, field, "text")
    _mock_chat_client(monkeypatch, completion)
    with patch.object(llm_openai, "record_llm_request") as record:
        text, _ = llm_openai.chat([Message("user", "hi")], "openai/gpt-4o", None)

    assert "text" in text
    assert record.call_args.kwargs["success"] is True


def test_chat_tool_call_without_content_is_not_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openai.types.chat import ChatCompletionMessageToolCall

    completion = _completion("gpt-4o", _chat_usage())
    completion.choices[0].message.content = None
    completion.choices[0].message.tool_calls = [
        ChatCompletionMessageToolCall.model_validate(
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "shell", "arguments": "{}"},
            }
        )
    ]
    _mock_chat_client(monkeypatch, completion)
    with patch.object(llm_openai, "record_llm_request") as record:
        text, _ = llm_openai.chat([Message("user", "hi")], "openai/gpt-4o", None)

    assert "@shell(call_1)" in text
    assert record.call_args.kwargs["success"] is True


@pytest.mark.parametrize(
    ("ends_turn", "output_tokens", "reasoning_tokens", "native_finish", "success"),
    [
        (False, 0, 0, None, False),
        (True, 0, 0, None, True),
        (True, 50, 50, None, True),
        # Billed visible output that never arrived.
        (True, 50, 0, None, False),
        (True, 0, 0, "MALFORMED_RESPONSE", False),
        (True, 0, 0, "STOP", True),
    ],
)
def test_empty_chat_stream_success_matches_recovery(
    monkeypatch: pytest.MonkeyPatch,
    ends_turn: bool,
    output_tokens: int,
    reasoning_tokens: int,
    native_finish: str | None,
    success: bool,
) -> None:
    from openai.types.completion_usage import CompletionUsage

    from gptme.llm.recovery import EmptyStreamError, empty_reply_ends_turn

    usage = CompletionUsage.model_validate(
        {
            "prompt_tokens": 100,
            "completion_tokens": output_tokens,
            "total_tokens": 100 + output_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        }
    )
    end = _chunk(None, finish_reason="stop")
    end.choices[0].model_extra = {"native_finish_reason": native_finish}
    _mock_stream_client(monkeypatch, [end, _chunk(None, usage=usage)])
    with (
        patch.object(llm_openai, "record_llm_request") as record,
        empty_reply_ends_turn(ends_turn),
    ):
        text, meta = _drain(
            llm_openai.stream([Message("user", "hi")], "openai/gpt-4o", None)
        )

    assert text == ""
    record.assert_called_once()
    assert record.call_args.kwargs["success"] is success
    assert record.call_args.kwargs["output_tokens"] == output_tokens
    # The error raised from the real metadata agrees with the count.
    assert (ends_turn and EmptyStreamError("m", meta).normal_finish) is success


@pytest.mark.parametrize("content", ["\n", " \t\n"])
@pytest.mark.parametrize("ends_turn", [False, True])
@pytest.mark.parametrize("native_finish", [None, "STOP", "MALFORMED_RESPONSE"])
def test_whitespace_chat_stream_success_matches_reply_caller(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    ends_turn: bool,
    native_finish: str | None,
) -> None:
    from gptme.llm import _reply_stream
    from gptme.llm.recovery import (
        EmptyStreamError,
        empty_reply_ends_turn,
        empty_reply_is_final,
    )

    end = _chunk(None, finish_reason="stop")
    end.choices[0].model_extra = {"native_finish_reason": native_finish}
    _mock_stream_client(
        monkeypatch, [_chunk(content), end, _chunk(None, usage=_chat_usage())]
    )
    with (
        patch.object(llm_openai, "record_llm_request") as record,
        empty_reply_ends_turn(ends_turn),
    ):
        # Exercise the real caller: it strips the adapter's output and raises
        # with received_output=True, so billed whitespace is not lost output.
        with pytest.raises(EmptyStreamError) as caught:
            _reply_stream([Message("user", "hi")], "openai/gpt-4o", None)
        accepted = empty_reply_is_final(caught.value)

    assert caught.value.lost_output is False
    assert accepted is (ends_turn and native_finish != "MALFORMED_RESPONSE")
    record.assert_called_once()
    assert record.call_args.kwargs["success"] is accepted
    assert record.call_args.kwargs["output_tokens"] == 50


def test_empty_chat_choices_still_count_usage_as_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completion = _completion("gpt-4o", _chat_usage())
    completion.choices = []
    _mock_chat_client(monkeypatch, completion)
    with (
        patch.object(llm_openai, "record_llm_request") as record,
        pytest.raises(ValueError, match="empty choices"),
    ):
        llm_openai.chat([Message("user", "hi")], "openai/gpt-4o", None)

    record.assert_called_once()
    assert record.call_args.kwargs["success"] is False
    assert record.call_args.kwargs["output_tokens"] == 50


def _mock_responses_client(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    client = SimpleNamespace(
        responses=SimpleNamespace(create=Mock(return_value=result))
    )
    monkeypatch.setattr(llm_openai, "get_client", lambda provider: client)
    monkeypatch.setattr(llm_openai, "_is_proxy", lambda client: False)
    monkeypatch.setattr(llm_openai, "_should_use_responses_api", lambda *a: True)


def _message_item(text: str) -> dict[str, Any]:
    return {
        "type": "message",
        "status": "completed",
        "content": [{"type": "output_text", "text": text}],
    }


_CALL_ITEM = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "shell",
    "arguments": "{}",
}


@pytest.mark.parametrize(
    ("output", "success"),
    [
        ([], False),
        ([{"type": "reasoning", "summary": []}], False),
        ([_message_item("ok")], True),
        ([_CALL_ITEM], True),
    ],
)
def test_empty_responses_reply_counts_usage_as_failed(
    monkeypatch: pytest.MonkeyPatch, output: list, success: bool
) -> None:
    response = SimpleNamespace(
        model="gpt-5", status="completed", usage=_responses_usage(), output=output
    )
    _mock_responses_client(monkeypatch, response)
    with patch.object(llm_openai, "record_llm_request") as record:
        if success:
            llm_openai.chat([Message("user", "hi")], "openai/gpt-5", None)
        else:
            with pytest.raises(ValueError, match="no usable output"):
                llm_openai.chat([Message("user", "hi")], "openai/gpt-5", None)

    record.assert_called_once()
    assert record.call_args.kwargs["success"] is success
    assert record.call_args.kwargs["output_tokens"] == 50


@pytest.mark.parametrize("phase", [None, "final_answer"])
@pytest.mark.parametrize("part_type", ["output_text", "refusal"])
def test_unparsable_responses_reply_still_counts_usage(
    monkeypatch: pytest.MonkeyPatch, phase: str | None, part_type: str
) -> None:
    part = {
        "type": part_type,
        "text" if part_type == "output_text" else "refusal": None,
    }
    message: dict[str, Any] = {"type": "message", "content": [part]}
    if phase is not None:
        message["phase"] = phase
    response = SimpleNamespace(
        model="gpt-5",
        status="completed",
        usage=_responses_usage(),
        output=[message],
    )
    _mock_responses_client(monkeypatch, response)
    with (
        patch.object(llm_openai, "record_llm_request") as record,
        pytest.raises(TypeError),
    ):
        llm_openai.chat([Message("user", "hi")], "openai/gpt-5", None)

    record.assert_called_once()
    assert record.call_args.kwargs["success"] is False
    assert record.call_args.kwargs["output_tokens"] == 50


@pytest.mark.parametrize("route", ["chat", "responses", "anthropic"])
@pytest.mark.parametrize(
    ("output_tokens", "ends_turn", "cut_off", "success"),
    [
        (0, False, False, False),
        (0, True, False, True),
        (50, True, False, False),  # billed output that never arrived
        (0, True, True, False),
    ],
)
def test_empty_reply_without_streaming_counts_like_streaming(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    output_tokens: int,
    ends_turn: bool,
    cut_off: bool,
    success: bool,
) -> None:
    from gptme import llm
    from gptme.llm.recovery import (
        EmptyStreamError,
        empty_reply_ends_turn,
        empty_reply_is_final,
    )

    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    module: ModuleType = llm_openai
    model = "openai/gpt-4o"
    if route == "chat":
        usage = _chat_usage()
        usage.completion_tokens = output_tokens
        completion = _completion("gpt-4o", usage)
        completion.choices[0].finish_reason = "length" if cut_off else "stop"
        completion.choices[0].message.content = ""
        _mock_chat_client(monkeypatch, completion)
    elif route == "responses":
        model = "openai/gpt-5"
        response_usage = _responses_usage()
        response_usage.output_tokens = output_tokens
        _mock_responses_client(
            monkeypatch,
            SimpleNamespace(
                model="gpt-5",
                status="incomplete" if cut_off else "completed",
                usage=response_usage,
                output=[],
            ),
        )
    else:
        module, model = llm_anthropic, "anthropic/claude-sonnet-4-6"
        message = _anthropic_response("claude-sonnet-4-6")
        message.content = []
        message.stop_reason = "max_tokens" if cut_off else "end_turn"
        message.usage.output_tokens = output_tokens
        client = SimpleNamespace(
            messages=SimpleNamespace(create=Mock(return_value=message))
        )
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)

    with (
        patch.object(module, "record_llm_request") as record,
        empty_reply_ends_turn(ends_turn),
        pytest.raises(EmptyStreamError) as caught,
    ):
        # reply() without its retries, which the fake clients don't support.
        llm._reply_after_hooks(
            _ANTHROPIC_MSGS, model, False, None, None, None, None, None, None, None
        )
    with empty_reply_ends_turn(ends_turn):
        assert empty_reply_is_final(caught.value) is success
    record.assert_called_once()
    assert record.call_args.kwargs["success"] is success


@pytest.mark.parametrize("content", ["", "\n"])
@pytest.mark.parametrize("native_finish", ["STOP", "MALFORMED_RESPONSE"])
def test_malformed_empty_reply_without_streaming_is_an_error(
    monkeypatch: pytest.MonkeyPatch, content: str, native_finish: str
) -> None:
    from gptme import llm
    from gptme.llm.recovery import (
        EmptyStreamError,
        empty_reply_ends_turn,
        empty_reply_is_final,
    )

    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    usage = _chat_usage()
    usage.completion_tokens = len(content)
    completion = _completion("gpt-4o", usage)
    completion.choices[0].message.content = content
    completion.choices[0].model_extra = {"native_finish_reason": native_finish}
    _mock_chat_client(monkeypatch, completion)
    success = native_finish == "STOP"
    with (
        patch.object(llm_openai, "record_llm_request") as record,
        empty_reply_ends_turn(),
    ):
        with pytest.raises(EmptyStreamError) as caught:
            llm._reply_after_hooks(
                _ANTHROPIC_MSGS,
                "openai/gpt-4o",
                False,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        assert empty_reply_is_final(caught.value) is success
    record.assert_called_once()
    assert record.call_args.kwargs["success"] is success


def _responses_events(
    output: list[dict[str, Any]],
    output_tokens: int,
    reasoning_tokens: int = 0,
    delta: str = "",
    end: str = "response.completed",
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if delta:
        events.append({"type": "response.output_text.delta", "delta": delta})
    usage = {
        "input_tokens": 100,
        "output_tokens": output_tokens,
        "total_tokens": 100 + output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }
    return [*events, {"type": end, "response": {"output": output, "usage": usage}}]


@pytest.mark.parametrize("route", ["api", "subscription"])
@pytest.mark.parametrize(
    ("events", "ends_turn", "empty", "success"),
    [
        pytest.param(_responses_events([], 0), False, True, False, id="empty"),
        pytest.param(_responses_events([], 0), True, True, True, id="ends-turn"),
        pytest.param(
            _responses_events([], 50, 50), True, True, True, id="only-reasoned"
        ),
        pytest.param(_responses_events([], 50), True, True, False, id="lost-output"),
        # The message arrived and is empty: final for every caller.
        pytest.param(
            _responses_events([_message_item("")], 4),
            False,
            True,
            True,
            id="empty-message",
        ),
        pytest.param(
            _responses_events([], 1, delta="\n"), False, True, False, id="whitespace"
        ),
        pytest.param(
            _responses_events([], 1, delta="\n"),
            True,
            True,
            True,
            id="whitespace-ends-turn",
        ),
        pytest.param(
            _responses_events([], 0, end="response.incomplete"),
            True,
            True,
            False,
            id="incomplete",
        ),
        pytest.param(
            _responses_events([], 5, delta="cut", end="response.incomplete"),
            True,
            False,
            False,
            id="incomplete-text",
        ),
        pytest.param(
            _responses_events([], 5, delta="ok"), False, False, True, id="text"
        ),
        # These two are only yielded after the usage event.
        pytest.param(
            _responses_events([_message_item("ok")], 5),
            False,
            False,
            True,
            id="recovered",
        ),
        pytest.param(
            _responses_events([_CALL_ITEM], 5), False, False, True, id="tool-call"
        ),
    ],
)
def test_responses_stream_success_matches_reply_caller(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    events: list[dict[str, Any]],
    ends_turn: bool,
    empty: bool,
    success: bool,
) -> None:
    from gptme.llm import _reply_stream
    from gptme.llm.recovery import (
        EmptyStreamError,
        empty_reply_ends_turn,
        empty_reply_is_final,
    )

    module: ModuleType
    mocked: AbstractContextManager[None]
    if route == "api":
        _mock_responses_client(monkeypatch, events)
        module, model, mocked = llm_openai, "openai/gpt-5", nullcontext()
    else:
        module, model = llm_openai_subscription, "openai-subscription/gpt-5.6-sol"
        mocked = _mock_subscription(events)
    messages = [Message("user", "hi")]
    with (
        mocked,
        patch.object(module, "record_llm_request") as record,
        empty_reply_ends_turn(ends_turn),
    ):
        # The real caller raises on an empty reply; telemetry must agree with
        # whether that error is accepted as the end of the turn.
        try:
            _reply_stream(messages, model, None)
        except EmptyStreamError as error:
            assert empty is True
            assert empty_reply_is_final(error) is success
        else:
            assert empty is False

    record.assert_called_once()
    assert record.call_args.kwargs["success"] is success


def test_responses_stream_closed_at_tool_call_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """break_on_tooluse may close the stream at the call, after the usage event."""
    _mock_responses_client(monkeypatch, _responses_events([_CALL_ITEM], 5))
    with patch.object(llm_openai, "record_llm_request") as record:
        gen = llm_openai.stream([Message("user", "hi")], "openai/gpt-5", None)
        assert "@shell(call_1)" in next(gen)
        gen.close()

    record.assert_called_once()
    assert record.call_args.kwargs["success"] is True
    assert record.call_args.kwargs["output_tokens"] == 5


@pytest.mark.parametrize("success", [True, False])
def test_record_usage_passes_success_to_telemetry(success: bool) -> None:
    """An incomplete response keeps its usage/cost but is not a success."""
    with patch.object(llm_openai, "record_llm_request") as record:
        meta = _record_usage(
            {"input_tokens": 1, "output_tokens": 2}, "openai/gpt-5", success=success
        )
    assert record.call_args.kwargs["success"] is success
    assert meta is not None and meta.get("usage") is not None
