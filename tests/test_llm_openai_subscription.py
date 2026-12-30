import base64
import json
import logging
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call, patch
from uuid import UUID

import pytest
import requests
from PIL import Image

from gptme.hooks.server_confirm import current_conversation_id
from gptme.llm import llm_openai_subscription, mark_llm_reply_origin
from gptme.llm.llm_openai_subscription import SubscriptionAuth
from gptme.llm.models import get_model
from gptme.llm.openai_responses import _messages_to_responses_input
from gptme.llm.recovery import is_transient_provider_error
from gptme.message import Message
from gptme.telemetry import clear_conversation_context, set_conversation_context
from gptme.tools import get_tool, init_tools


def _make_auth() -> SubscriptionAuth:
    return SubscriptionAuth(
        access_token="test-token",
        refresh_token=None,
        account_id="test-account",
        expires_at=9_999_999_999.0,
    )


class _FakeSSEStreamResponse:
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.status_code = 200
        self.text = ""
        self._events = events
        self.closed = False
        self.raw: Any | None = None

    def iter_lines(self) -> Iterator[bytes]:
        for event in self._events:
            yield f"data: {json.dumps(event)}".encode()

    def close(self) -> None:
        self.closed = True


def _run_stream(events: list[dict[str, Any]]) -> str:
    auth = _make_auth()
    response = _FakeSSEStreamResponse(events)

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ),
    ):
        return "".join(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.4"
            )
        )


def test_stream_wraps_reasoning_and_closes_before_text():
    output = _run_stream(
        [
            {"type": "response.reasoning.delta", "delta": "Need a command"},
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.done"},
        ]
    )

    assert output == "<think>\nNeed a command\n</think>\nDone."


def test_stream_converts_split_thinking_tags_across_chunks():
    output = _run_stream(
        [
            {"type": "response.output_text.delta", "delta": "Before <thi"},
            {"type": "response.output_text.delta", "delta": "nking>reason"},
            {"type": "response.output_text.delta", "delta": "ing</think"},
            {"type": "response.output_text.delta", "delta": "ing> after"},
            {"type": "response.done"},
        ]
    )

    assert output == "Before <think>reasoning</think> after"


def test_stream_ignores_output_text_done_to_avoid_duplicate_text():
    output = _run_stream(
        [
            {"type": "response.output_text.delta", "delta": "Hello"},
            {"type": "response.output_text.done", "text": "Hello"},
            {"type": "response.done"},
        ]
    )

    assert output == "Hello"


def test_stream_closes_reasoning_before_function_call_output():
    output = _run_stream(
        [
            {"type": "response.reasoning.delta", "delta": "Need save"},
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "name": "save",
                    "call_id": "call_1",
                },
            },
            {
                "type": "response.function_call_arguments.delta",
                "delta": '{"path":"x.txt"}',
            },
            {"type": "response.done"},
        ]
    )

    assert output == '<think>\nNeed save\n</think>\n\n@save(call_1): {"path":"x.txt"}'


def test_stream_no_double_wrap_when_both_mechanisms_fire():
    """Regression: gpt-5.4 can emit BOTH response.reasoning.delta AND raw <thinking>
    tags in output_text.delta for the same content. Without the fix this produces
    nested <think><think>...</think></think> double-wrapping.
    """
    output = _run_stream(
        [
            # Structured reasoning events — open the <think> block
            {"type": "response.reasoning.delta", "delta": "Need a command"},
            # Model ALSO echoes reasoning as raw <thinking> in text output (gpt-5.4 bug).
            # The text conversion must be skipped to avoid double-wrapping.
            {
                "type": "response.output_text.delta",
                "delta": "<thinking>Need a command</thinking>",
            },
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.done"},
        ]
    )

    assert output == "<think>\nNeed a command\n</think>\nDone."


def test_stream_builds_shared_responses_request_shape():
    response = _FakeSSEStreamResponse([{"type": "response.done"}])
    init_tools(allowlist=["save"])
    save_tool = get_tool("save")
    assert save_tool is not None

    messages = [
        Message(role="system", content="You are concise."),
        Message(role="user", content="Save a note."),
        Message(
            role="assistant",
            content='Saving now.\n@save(call_123): {"path": "note.txt", "content": "hi"}',
        ),
        Message(role="system", content="Saved to note.txt", call_id="call_123"),
    ]

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
    ):
        list(llm_openai_subscription.stream(messages, "gpt-5.4", tools=[save_tool]))

    request_json = mock_post.call_args.kwargs["json"]
    assert request_json["instructions"] == "You are concise."
    assert request_json["input"] == [
        {"role": "user", "content": "Save a note."},
        {"role": "assistant", "content": "Saving now."},
        {
            "type": "function_call",
            "call_id": "call_123",
            "name": "save",
            "arguments": '{"path": "note.txt", "content": "hi"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_123",
            "output": "Saved to note.txt",
        },
    ]
    assert request_json["tools"][0]["type"] == "function"
    assert request_json["tools"][0]["name"] == "save"


def test_stream_preserves_both_call_ids_for_multi_tool_assistant_turn():
    """Regression: _merge_consecutive_messages was merging adjacent tool-result
    system messages, dropping the second call_id.  When an assistant turn
    contains two tool calls (call_A, call_B), two system messages are produced
    in sequence.  prune_ephemeral_messages → _merge_consecutive_messages must
    NOT merge them, so both function_call_output items survive in the Codex
    Responses API input.  Without the fix the API returns 400:
    "No tool output found for function call call_B"."""
    response = _FakeSSEStreamResponse([{"type": "response.done"}])
    init_tools(allowlist=["save"])
    save_tool = get_tool("save")
    assert save_tool is not None

    messages = [
        Message(role="system", content="You are concise."),
        Message(role="user", content="Save two files."),
        Message(
            role="assistant",
            content=(
                '@save(call_A): {"path": "a.txt", "content": "a"}\n'
                '@save(call_B): {"path": "b.txt", "content": "b"}'
            ),
        ),
        Message(role="system", content="Saved a.txt", call_id="call_A"),
        Message(role="system", content="Saved b.txt", call_id="call_B"),
    ]

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
    ):
        list(llm_openai_subscription.stream(messages, "gpt-5.4", tools=[save_tool]))

    request_json = mock_post.call_args.kwargs["json"]
    input_items = request_json["input"]

    fc_outputs = [it for it in input_items if it.get("type") == "function_call_output"]
    assert len(fc_outputs) == 2, (
        f"Expected 2 function_call_output items, got {len(fc_outputs)}: {fc_outputs}"
    )
    output_call_ids = {it["call_id"] for it in fc_outputs}
    assert output_call_ids == {"call_A", "call_B"}, (
        f"Expected both call_ids to be present; got {output_call_ids}"
    )


def test_stream_forwards_max_tokens_as_max_output_tokens():
    """max_tokens passed to stream() must appear as max_output_tokens in the POST body."""
    response = _FakeSSEStreamResponse([{"type": "response.done"}])

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")],
                "gpt-5.4",
                max_tokens=1000,
            )
        )

    request_json = mock_post.call_args.kwargs["json"]
    assert request_json["max_output_tokens"] == 1000


def test_stream_omits_max_output_tokens_when_not_provided():
    """When max_tokens is not given, max_output_tokens must not appear in the POST body."""
    response = _FakeSSEStreamResponse([{"type": "response.done"}])

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.4"
            )
        )

    request_json = mock_post.call_args.kwargs["json"]
    assert "max_output_tokens" not in request_json


def test_stream_uses_generous_read_timeout_for_reasoning_models(monkeypatch):
    """The read timeout applies BETWEEN stream chunks; reasoning-heavy models
    (gpt-5.5 high, gpt-5.6-sol) can think for minutes without emitting an
    event, and the old flat timeout=120 killed sessions mid-run after they
    had already completed real work."""
    auth = _make_auth()
    response = _FakeSSEStreamResponse([{"type": "response.done"}])

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    timeout = mock_post.call_args.kwargs["timeout"]
    assert timeout == (30, 600.0)


def test_stream_read_timeout_env_override(monkeypatch):
    monkeypatch.setenv("GPTME_SUBSCRIPTION_READ_TIMEOUT", "90")
    auth = _make_auth()
    response = _FakeSSEStreamResponse([{"type": "response.done"}])

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert mock_post.call_args.kwargs["timeout"] == (30, 90.0)


@pytest.mark.parametrize("bad_val", ["", "abc", "0", "-1", "inf", "nan"])
def test_stream_read_timeout_invalid_env_falls_back_to_default(monkeypatch, bad_val):
    """Invalid or non-positive GPTME_SUBSCRIPTION_READ_TIMEOUT must fall back to 600s
    rather than raising or passing a bad value to requests."""
    if bad_val == "":
        monkeypatch.delenv("GPTME_SUBSCRIPTION_READ_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("GPTME_SUBSCRIPTION_READ_TIMEOUT", bad_val)
    auth = _make_auth()
    response = _FakeSSEStreamResponse([{"type": "response.done"}])

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert mock_post.call_args.kwargs["timeout"] == (30, 600.0)


@pytest.fixture
def _backoff_delays(monkeypatch) -> list[float]:
    """Record stream-retry backoff delays instead of sleeping."""
    delays: list[float] = []

    def _fake_backoff_wait(delay: float, *args) -> bool:
        delays.append(delay)
        return False

    monkeypatch.setattr(llm_openai_subscription, "backoff_wait", _fake_backoff_wait)
    return delays


class _TimeoutThenEventsResponse:
    """First iter_lines() call raises ReadTimeout (silent reasoning pause
    exceeding the read timeout); used to simulate a retryable idle stream."""

    def __init__(self) -> None:
        self.status_code = 200
        self.text = ""
        self.closed = False

    def iter_lines(self) -> Iterator[bytes]:
        raise requests.exceptions.ReadTimeout("read timeout=600")
        yield b""  # pragma: no cover — makes this a generator

    def close(self) -> None:
        self.closed = True


class _EventThenTimeoutResponse:
    """Emits one event, then times out — retrying here would duplicate output."""

    def __init__(self) -> None:
        self.status_code = 200
        self.text = ""
        self.closed = False

    def iter_lines(self) -> Iterator[bytes]:
        yield f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': 'partial'})}".encode()
        raise requests.exceptions.ReadTimeout("read timeout=600")

    def close(self) -> None:
        self.closed = True


def test_stream_retries_idle_timeout_before_first_event(_backoff_delays):
    """A read timeout during the thinking phase (no events yielded yet) retries
    the request instead of dying — mirrors codex-rs stream_max_retries."""
    auth = _make_auth()
    ok = _FakeSSEStreamResponse(
        [
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.done"},
        ]
    )

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            side_effect=[_TimeoutThenEventsResponse(), ok],
        ) as mock_post,
    ):
        output = "".join(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert output == "Done."
    assert mock_post.call_count == 2


def test_stream_retry_is_announced_and_stop_ends_it(monkeypatch):
    """The server's Stop must not wait out the backoff and pay for a request."""
    from gptme.llm import recovery

    monkeypatch.delenv("GPTME_SUBSCRIPTION_STREAM_RETRIES", raising=False)
    notices: list = []

    def stopped() -> None:
        if notices:
            raise InterruptedError("stopped")

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=_Non200Response(503, "unavailable"),
        ) as mock_post,
        recovery.recovery_notifications(notices.append, adapter_retries=True),
        recovery.generation_gate(stopped),
        pytest.raises(requests.HTTPError),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert mock_post.call_count == 1
    [notice] = notices
    assert (notice.attempt, notice.max_attempts) == (1, 4)
    assert recovery.describe_failed_attempt(notice.error) == "Error code: 503"


def test_stream_does_not_retry_after_first_event():
    """After partial output a re-POST would duplicate content — re-raise."""
    auth = _make_auth()

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=_EventThenTimeoutResponse(),
        ) as mock_post,
        pytest.raises(requests.exceptions.ReadTimeout),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert mock_post.call_count == 1


def test_stream_retries_exhausted_reraises(monkeypatch, _backoff_delays):
    monkeypatch.setenv("GPTME_SUBSCRIPTION_STREAM_RETRIES", "2")
    auth = _make_auth()

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            side_effect=[
                _TimeoutThenEventsResponse(),
                _TimeoutThenEventsResponse(),
                _TimeoutThenEventsResponse(),
            ],
        ) as mock_post,
        pytest.raises(requests.exceptions.ReadTimeout),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert mock_post.call_count == 3  # initial + 2 retries


@pytest.mark.parametrize("error_type", [requests.ConnectionError, requests.Timeout])
def test_transient_refresh_error_is_recoverable_and_retried(monkeypatch, error_type):
    """A network blip while refreshing OAuth tokens must not end the session.

    reply() only replays failures classified as transient provider errors.
    Wrapping requests.ConnectionError in a bare ValueError hid the transport
    failure, so chat.py re-raised it and the interactive session exited.
    See gptme/gptme#5908.
    """
    from gptme import llm
    from gptme.llm import recovery

    expired = SubscriptionAuth(
        access_token="old-token",
        refresh_token="refresh-old",
        account_id="test-account",
        expires_at=time.time() - 1,
    )
    failure = error_type("auth.openai.com transport failure")
    mock_post = MagicMock(side_effect=failure)

    monkeypatch.setattr(llm_openai_subscription, "_auth", expired)
    monkeypatch.setattr(llm_openai_subscription, "_load_tokens", lambda: None)
    monkeypatch.setattr("gptme.llm.llm_openai_subscription.requests.post", mock_post)
    monkeypatch.setattr("gptme.hooks.trigger_hook", lambda *a, **k: iter(()))
    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    monkeypatch.setattr(llm, "is_output_quiet", lambda: True)
    monkeypatch.setattr(
        llm,
        "get_model",
        lambda *a: MagicMock(supports_parallel_tool_calls=False),
    )
    monkeypatch.setattr(recovery, "get_max_retries", lambda: 2)
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a: False)

    with pytest.raises((ValueError, requests.RequestException)) as caught:
        llm.reply(
            [Message(role="user", content="hello")],
            "openai-subscription/gpt-5.2",
            stream=True,
        )

    assert llm.is_llm_reply_error(caught.value)
    assert caught.value is failure
    assert mock_post.call_count == 2


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0),
        requests.exceptions.InvalidURL("invalid OAuth URL"),
        requests.exceptions.TooManyRedirects("redirect loop"),
    ],
)
def test_non_transport_request_error_keeps_auth_guidance(monkeypatch, stored, failure):
    expired = SubscriptionAuth(
        access_token="old-token",
        refresh_token="refresh-old",
        account_id="test-account",
        expires_at=time.time() - 1,
    )
    response = MagicMock(status_code=200)
    response.json.side_effect = failure
    mock_post = MagicMock(
        return_value=response,
        side_effect=None
        if isinstance(failure, requests.exceptions.JSONDecodeError)
        else failure,
    )
    monkeypatch.setattr(llm_openai_subscription, "_auth", None if stored else expired)
    monkeypatch.setattr(
        llm_openai_subscription, "_load_tokens", lambda: expired if stored else None
    )
    monkeypatch.setattr("gptme.llm.llm_openai_subscription.requests.post", mock_post)

    with pytest.raises(ValueError, match="token refresh failed") as caught:
        llm_openai_subscription.get_auth()

    assert type(caught.value) is ValueError
    assert caught.value.__cause__ is failure
    assert "gptme auth openai-subscription" in str(caught.value)
    assert mock_post.call_count == 1


def test_non_transport_refresh_error_stays_non_retryable(monkeypatch):
    """An invalid refresh token is permanent: no replay, no session recovery."""
    from gptme import llm
    from gptme.llm import recovery

    expired = SubscriptionAuth(
        access_token="old-token",
        refresh_token="refresh-old",
        account_id="test-account",
        expires_at=time.time() - 1,
    )
    response = MagicMock(status_code=400, text="invalid_grant")
    mock_post = MagicMock(return_value=response)

    monkeypatch.setattr(llm_openai_subscription, "_auth", expired)
    monkeypatch.setattr(llm_openai_subscription, "_load_tokens", lambda: None)
    monkeypatch.setattr("gptme.llm.llm_openai_subscription.requests.post", mock_post)
    monkeypatch.setattr("gptme.hooks.trigger_hook", lambda *a, **k: iter(()))
    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    monkeypatch.setattr(llm, "is_output_quiet", lambda: True)
    monkeypatch.setattr(
        llm,
        "get_model",
        lambda *a: MagicMock(supports_parallel_tool_calls=False),
    )
    monkeypatch.setattr(recovery, "get_max_retries", lambda: 2)
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a: False)

    with pytest.raises(ValueError, match="token refresh failed") as caught:
        llm.reply(
            [Message(role="user", content="hello")],
            "openai-subscription/gpt-5.2",
            stream=True,
        )

    assert mock_post.call_count == 1
    assert not llm.is_llm_reply_error(caught.value)


class _Non200Response:
    def __init__(self, status_code: int, body: str) -> None:
        self.status_code = status_code
        self.text = body
        self.headers: dict[str, str] = {}
        self.closed = False

    def iter_lines(self) -> Iterator[bytes]:
        raise AssertionError("iter_lines should not run on a non-200 response")

    def close(self) -> None:
        self.closed = True


def test_stream_non_200_raises_http_error(_backoff_delays):
    """A Codex 429 must surface as requests.HTTPError, not ValueError.

    Interactive recovery matches provider errors by defining module
    (openai/anthropic/httpx/requests). Raising ValueError hid subscription
    rate-limits from that path. See gptme/gptme#3668 / AI-review P1 e7ff9bb47622.
    """
    auth = _make_auth()
    resp = _Non200Response(429, "usage_limit_reached")

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post", return_value=resp
        ),
        pytest.raises(requests.HTTPError, match="Codex API error 429") as ei,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert ei.value.response is resp
    assert resp.closed


def _drain_stream(events: list[dict[str, Any]]) -> tuple[str, Any]:
    """Drain the stream generator, returning (content, return_value)."""
    auth = _make_auth()
    response = _FakeSSEStreamResponse(events)

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ),
    ):
        gen = llm_openai_subscription.stream(
            [Message(role="user", content="hello")], "gpt-5.4"
        )
        parts = []
        ret: Any = None
        try:
            while True:
                parts.append(next(gen))
        except StopIteration as e:
            ret = e.value
        return "".join(parts), ret


def test_stream_returns_usage_from_response_done():
    """response.done with usage dict must be returned as metadata by stream()."""
    content, metadata = _drain_stream(
        [
            {"type": "response.output_text.delta", "delta": "Hello."},
            {
                "type": "response.done",
                "response": {
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "total_tokens": 150,
                    }
                },
            },
        ]
    )

    assert content == "Hello."
    assert metadata is not None
    assert metadata.get("usage", {}).get("input_tokens") == 100
    assert metadata.get("usage", {}).get("output_tokens") == 50


def test_stream_reports_usage_to_telemetry():
    """Subscription requests feed the same token/request telemetry as the API clients."""
    with patch("gptme.llm.llm_openai_subscription.record_llm_request") as record:
        _drain_stream(
            [
                {
                    "type": "response.done",
                    "response": {
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 50,
                            "total_tokens": 150,
                            "input_tokens_details": {"cached_tokens": 40},
                        }
                    },
                }
            ]
        )

    record.assert_called_once()
    kwargs = record.call_args.kwargs
    assert kwargs["provider"] == "openai-subscription"
    assert kwargs["model"] == "gpt-5.4"
    assert kwargs["output_tokens"] == 50
    assert kwargs["total_tokens"] == 150
    assert kwargs["input_tokens"] == 60
    assert kwargs["cache_read_tokens"] == 40


@pytest.mark.parametrize("usage", [{}, {"input_tokens": None, "output_tokens": None}])
def test_stream_empty_usage_does_not_report_telemetry(usage):
    with patch("gptme.llm.llm_openai_subscription.record_llm_request") as record:
        _, metadata = _drain_stream(
            [{"type": "response.done", "response": {"usage": usage}}]
        )
    record.assert_not_called()
    assert metadata == {"reasoning_effort": "medium"}


def test_stream_zero_usage_reports_telemetry():
    with patch("gptme.llm.llm_openai_subscription.record_llm_request") as record:
        _drain_stream(
            [{"type": "response.done", "response": {"usage": {"input_tokens": 0}}}]
        )
    record.assert_called_once()
    assert record.call_args.kwargs["input_tokens"] == 0


def test_stream_without_usage_does_not_report_telemetry():
    with patch("gptme.llm.llm_openai_subscription.record_llm_request") as record:
        _drain_stream([{"type": "response.done"}])
    record.assert_not_called()


def test_stream_records_effort_when_response_done_has_no_usage():
    """response.done without usage still records the explicit Codex effort."""
    _, metadata = _drain_stream([{"type": "response.done"}])
    assert metadata == {"reasoning_effort": "medium"}


def test_stream_records_effort_when_usage_has_no_counts():
    """Empty usage object is treated as no usage, but effort stays on the record."""
    _, metadata = _drain_stream([{"type": "response.done", "response": {"usage": {}}}])
    assert metadata == {"reasoning_effort": "medium"}


def test_stream_captures_usage_without_cache_fields():
    """Subscription responses don't have cache token fields; must not crash."""
    _, metadata = _drain_stream(
        [
            {
                "type": "response.done",
                "response": {
                    "usage": {
                        "input_tokens": 200,
                        "output_tokens": 75,
                    }
                },
            }
        ]
    )
    assert metadata is not None
    usage = metadata.get("usage", {})
    assert usage.get("input_tokens") == 200
    assert usage.get("output_tokens") == 75
    assert "cache_read_tokens" not in usage
    assert "cache_creation_tokens" not in usage


def test_stream_closes_response_after_done_event():
    """response.close() must be called when the done event is received.

    Regression test for SIGSEGV (status=139) on interpreter teardown: a
    streaming requests.Response keeps its SSL socket open until explicitly
    closed.  If we return from _sse_events() without calling close(), the
    socket lingers in urllib3's pool and can SIGSEGV when _ssl is finalized
    during Python shutdown before the pool is torn down.
    """
    auth = _make_auth()
    response = _FakeSSEStreamResponse(
        [
            {"type": "response.output_text.delta", "delta": "Hi."},
            {"type": "response.done"},
        ]
    )

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.4"
            )
        )

    assert response.closed, "response.close() must be called after the done event"


def test_stream_closes_response_when_terminal_drain_fails():
    auth = _make_auth()
    response = _FakeSSEStreamResponse([{"done": True}])

    raw = MagicMock()
    raw.connection.sock.gettimeout.return_value = 600.0
    raw.stream.side_effect = OSError("connection closed during drain")
    response.raw = raw

    with (
        patch("gptme.llm.llm_openai_subscription.logger.debug") as debug_log,
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.4"
            )
        )

    assert response.closed
    assert any(
        "Could not drain completed Codex response" in call.args[0]
        for call in debug_log.call_args_list
    )
    raw.connection.sock.settimeout.assert_has_calls([call(0.25), call(600.0)])


def test_stream_closes_response_when_terminal_tail_exceeds_limit() -> None:
    response = _FakeSSEStreamResponse([{"type": "response.completed"}])
    raw = MagicMock()
    raw.connection.sock.gettimeout.return_value = 600.0
    raw.stream.return_value = (chunk for chunk in [b"x" * 8192, b"remaining tail"])
    response.raw = raw

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch.object(
            llm_openai_subscription._http_session, "post", return_value=response
        ),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.4"
            )
        )

    assert response.closed


def test_stream_restores_socket_timeout_after_draining_terminal_response() -> None:
    response = _FakeSSEStreamResponse([{"type": "response.completed"}])
    raw = MagicMock()
    raw.connection.sock.gettimeout.return_value = 600.0
    raw.stream.return_value = iter(())
    response.raw = raw

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch.object(
            llm_openai_subscription._http_session, "post", return_value=response
        ),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.4"
            )
        )

    raw.connection.sock.settimeout.assert_has_calls([call(0.25), call(600.0)])
    assert not response.closed


def test_stream_closes_response_on_retry(_backoff_delays):
    """The old response must be closed before opening the retry request.

    Without this, the abandoned SSL socket lingers until interpreter teardown,
    which can SIGSEGV when _ssl is finalized before urllib3 pools are GC'd.
    """
    auth = _make_auth()
    timed_out = _TimeoutThenEventsResponse()
    ok = _FakeSSEStreamResponse(
        [
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.done"},
        ]
    )

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            side_effect=[timed_out, ok],
        ),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert timed_out.closed, "timed-out response must be closed before retry"
    assert ok.closed, "final response must be closed after done event"


def _stream_session_ids(n: int, model: str = "gpt-5.4") -> list[str]:
    responses = [_FakeSSEStreamResponse([{"type": "response.done"}]) for _ in range(n)]
    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            side_effect=responses,
        ) as mock_post,
    ):
        for _ in range(n):
            list(
                llm_openai_subscription.stream(
                    [Message(role="user", content="hello")], model
                )
            )
    return [call.kwargs["headers"]["session_id"] for call in mock_post.call_args_list]


def test_codex_session_id_stable_within_conversation_and_differs_across():
    """Same conversation + model must reuse session_id; another conversation must not.

    OnlyTerp gotcha 9b: a per-request UUID as Codex session_id is a pod-routing
    hint and forces cold-cache pricing. Two stream() calls in one conversation
    have to send the same header.
    """
    token = current_conversation_id.set("conv-stable-a")
    try:
        first, second = _stream_session_ids(2, "gpt-5.4")
    finally:
        current_conversation_id.reset(token)

    assert first == second
    UUID(first)

    token = current_conversation_id.set("conv-stable-b")
    try:
        (other,) = _stream_session_ids(1, "gpt-5.4")
    finally:
        current_conversation_id.reset(token)

    assert other != first


def test_codex_session_id_differs_across_models_in_same_conversation():
    token = current_conversation_id.set("conv-stable-a")
    try:
        (model_a,) = _stream_session_ids(1, "gpt-5.4")
        (model_b,) = _stream_session_ids(1, "gpt-5.6-sol")
    finally:
        current_conversation_id.reset(token)

    assert model_a != model_b


def test_codex_session_id_same_for_equivalent_default_and_explicit_medium():
    """Default effort and explicit :medium are the same Codex request.

    Hashing the raw model spelling would split cache affinity between
    gpt-5.6-sol and gpt-5.6-sol:medium even though both become
    (model=gpt-5.6-sol, effort=medium). :high must still differ.
    """
    token = current_conversation_id.set("conv-stable-a")
    try:
        default = llm_openai_subscription._codex_session_id("gpt-5.6-sol")
        explicit_medium = llm_openai_subscription._codex_session_id(
            "gpt-5.6-sol:medium"
        )
        high = llm_openai_subscription._codex_session_id("gpt-5.6-sol:high")
    finally:
        current_conversation_id.reset(token)

    assert default == explicit_medium
    assert default != high
    UUID(default)


def test_codex_session_id_uses_telemetry_conversation_when_server_unset():
    set_conversation_context(conversation_id="cli-logdir-name")
    try:
        a = llm_openai_subscription._codex_session_id("gpt-5.4")
        b = llm_openai_subscription._codex_session_id("gpt-5.4")
    finally:
        clear_conversation_context()

    assert a == b
    UUID(a)


def test_codex_session_id_prefers_server_context_over_telemetry():
    set_conversation_context(conversation_id="cli-logdir-name")
    token = current_conversation_id.set("server-conv")
    try:
        server = llm_openai_subscription._codex_session_id("gpt-5.4")
    finally:
        current_conversation_id.reset(token)
        clear_conversation_context()

    set_conversation_context(conversation_id="cli-logdir-name")
    try:
        cli = llm_openai_subscription._codex_session_id("gpt-5.4")
    finally:
        clear_conversation_context()

    assert server != cli


def test_stream_records_reasoning_tokens_and_effort():
    """Codex usage carries output_tokens_details.reasoning_tokens; effort is always explicit."""
    _, metadata = _drain_stream(
        [
            {
                "type": "response.done",
                "response": {
                    "usage": {
                        "input_tokens": 200,
                        "output_tokens": 75,
                        "output_tokens_details": {"reasoning_tokens": 60},
                    }
                },
            }
        ]
    )
    assert metadata is not None
    assert metadata["usage"]["reasoning_tokens"] == 60
    # _drain_stream uses bare "gpt-5.4" → default Codex effort
    assert metadata["reasoning_effort"] == "medium"


@pytest.mark.slow
@pytest.mark.timeout(10)
def test_stalled_callback_connection_cannot_bypass_deadline():
    """An accepted socket that never sends HTTP must not hang past the OAuth timeout."""
    port = llm_openai_subscription.OAUTH_CALLBACK_PORT
    if not llm_openai_subscription._is_port_available(port):
        pytest.skip(f"OAuth callback port {port} is in use")

    errors: list[BaseException] = []

    def _run() -> None:
        try:
            llm_openai_subscription.oauth_authenticate(timeout=1.0)
        except BaseException as exc:
            errors.append(exc)

    with patch("gptme.llm.llm_openai_subscription.webbrowser.open"):
        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        sock: socket.socket | None = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=0.2)
                break
            except OSError:
                time.sleep(0.05)
        assert sock is not None, "callback server did not start"
        try:
            worker.join(timeout=4.0)
            assert not worker.is_alive(), (
                "oauth_authenticate hung on an incomplete callback connection"
            )
            assert errors and isinstance(errors[0], TimeoutError)
        finally:
            sock.close()
            llm_openai_subscription._OAuthCallbackHandler.timeout = None


@pytest.mark.slow
@pytest.mark.timeout(15)
def test_stray_or_stale_callbacks_do_not_abort_sign_in(monkeypatch):
    """A favicon request or a callback from an earlier attempt must not end the flow."""
    import urllib.error
    import urllib.request

    with (
        socket.socket() as probe
    ):  # a free port, so a real sign-in on 1455 is untouched
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setattr(llm_openai_subscription, "OAUTH_CALLBACK_PORT", port)

    errors: list[BaseException] = []

    def _run() -> None:
        try:
            llm_openai_subscription.oauth_authenticate(
                timeout=3.0, on_url_ready=lambda _url: False
            )
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    for path in (
        "/favicon.ico",
        "/auth/callback?code=old&state=from-an-earlier-attempt",
    ):
        try:
            urllib.request.urlopen(base + path, timeout=2)
        except urllib.error.HTTPError:
            pass
    assert worker.is_alive(), "a stray or stale request ended the sign-in"
    worker.join(timeout=6.0)
    assert errors and isinstance(errors[0], TimeoutError), errors


def test_stream_retries_503_on_initial_request(_backoff_delays):
    """A 503 on the very first request backs off and retries."""
    ok = _FakeSSEStreamResponse(
        [
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.done"},
        ]
    )
    unavailable = _Non200Response(503, "upstream unavailable")

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            side_effect=[unavailable, ok],
        ) as mock_post,
    ):
        output = "".join(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert output == "Done."
    assert mock_post.call_count == 2
    assert unavailable.closed
    assert len(_backoff_delays) == 1


def test_stream_429_honors_retry_after(_backoff_delays):
    limited = _Non200Response(429, "rate limited")
    limited.headers["Retry-After"] = "2"
    ok = _FakeSSEStreamResponse([{"type": "response.done"}])

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            side_effect=[limited, ok],
        ),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert _backoff_delays == [2.0]


def test_stream_does_not_retry_non_transient_status(_backoff_delays):
    unauthorized = _Non200Response(401, "unauthorized")

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=unauthorized,
        ) as mock_post,
        pytest.raises(requests.HTTPError, match="Codex API error 401"),
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert mock_post.call_count == 1
    assert _backoff_delays == []


class _ErrorBodyReadFails(_Non200Response):
    """Non-200 response whose body read drops mid-way."""

    @property
    def text(self) -> str:
        raise requests.exceptions.ChunkedEncodingError("body read dropped")

    @text.setter
    def text(self, value: str) -> None:
        pass


def test_stream_closes_response_when_error_body_read_fails(_backoff_delays):
    """A failure while reading an error body must not leak the response."""
    broken = _ErrorBodyReadFails(503, "")
    ok = _FakeSSEStreamResponse(
        [
            {"type": "response.output_text.delta", "delta": "Done."},
            {"type": "response.done"},
        ]
    )
    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            side_effect=[broken, ok],
        ),
    ):
        output = "".join(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )
    assert output == "Done."
    assert broken.closed


def test_stream_interrupt_during_request_aborts_retry(monkeypatch):
    """An interrupt that lands during a request (before the backoff wait
    starts) must abort the retry, using the real backoff_wait."""
    from gptme.llm import retry_abort

    monkeypatch.setattr(
        llm_openai_subscription, "backoff_wait", retry_abort.backoff_wait
    )
    unavailable = _Non200Response(503, "upstream unavailable")
    calls = 0

    def post(*args, **kwargs):
        nonlocal calls
        calls += 1
        retry_abort.interrupt_pending_retries()
        return unavailable

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch("gptme.llm.llm_openai_subscription._http_session.post", side_effect=post),
        pytest.raises(requests.HTTPError),
    ):
        "".join(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )
    assert calls == 1, "the interrupted call must not send another request"


def test_transform_clamps_instructions_to_codex_char_cap(caplog):
    """Regression: session 411c POSTed 1,053,460 chars and Codex 400'd the cap."""
    cap = llm_openai_subscription.CODEX_INSTRUCTIONS_MAX_CHARS
    head = "HEAD-MARKER"
    large_context = "x" * (cap + 4884)
    workspace = "WORKSPACE-MARKER"
    lesson = "LESSON-MARKER"
    over = f"{head}\n\n{large_context}\n\n{workspace}\n\n{lesson}"
    with caplog.at_level(logging.WARNING, logger="gptme.llm.llm_openai_subscription"):
        body = llm_openai_subscription._transform_to_codex_request(
            [], "gpt-5.6-sol", instructions=over
        )
    assert len(body["instructions"]) == cap
    # Cut only the middle of the largest context message. The smaller system
    # prompt and workspace/lesson instructions survive byte-for-byte.
    marker = llm_openai_subscription.CODEX_INSTRUCTIONS_TRUNCATION_MARKER
    keep = len(large_context) - (len(over) - cap) - len(marker)
    clamped_context = "x" * (keep // 2) + marker + "x" * (keep - keep // 2)
    assert body["instructions"] == (
        f"{head}\n\n{clamped_context}\n\n{workspace}\n\n{lesson}"
    )
    assert "removed" in caplog.text


def test_transform_keeps_instructions_under_codex_char_cap():
    text = "You are concise."
    body = llm_openai_subscription._transform_to_codex_request(
        [], "gpt-5.6-sol", instructions=text
    )
    assert body["instructions"] == text


def test_transform_marks_fallback_truncation_boundary(monkeypatch):
    """Fallback truncation must not concatenate unrelated text fragments."""
    monkeypatch.setattr(llm_openai_subscription, "CODEX_INSTRUCTIONS_MAX_CHARS", 24)
    text = "AAAAAA\n\nBBBBBB\n\nCCCCCC\n\nDDDDDD"
    marker = "<cut>"
    monkeypatch.setattr(
        llm_openai_subscription, "CODEX_INSTRUCTIONS_TRUNCATION_MARKER", marker
    )

    body = llm_openai_subscription._transform_to_codex_request(
        [], "gpt-5.6-sol", instructions=text
    )

    assert len(body["instructions"]) == 24
    assert marker in body["instructions"]
    assert body["instructions"].startswith(text[:9])
    assert body["instructions"].endswith(text[-10:])


def test_stream_clamps_joined_system_instructions_to_codex_char_cap():
    """Autocompact can leave joined system/context files a few KB over the cap."""
    cap = llm_openai_subscription.CODEX_INSTRUCTIONS_MAX_CHARS
    overflow = 4884
    first = "A" * 100
    second = "B" * (cap + overflow - len(first) - 2)
    response = _FakeSSEStreamResponse([{"type": "response.done"}])
    messages = [
        Message(role="system", content=first),
        Message(role="system", content=second),
        Message(role="user", content="hello"),
    ]

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as mock_post,
        patch(
            "gptme.llm.llm_openai_subscription._text_tool_format_note", return_value=""
        ),
    ):
        list(llm_openai_subscription.stream(messages, "gpt-5.6-sol"))

    request_json = mock_post.call_args.kwargs["json"]
    assert len(request_json["instructions"]) == cap
    assert request_json["instructions"].startswith(f"{first}\n\nB")
    assert request_json["instructions"].endswith("B")
    # The shared converter clamps first, so its marker is the one in the request.
    assert "truncated to fit the Responses API" in request_json["instructions"]


@pytest.mark.parametrize(
    ("tool_format", "api_tools", "overview", "expect_note"),
    [
        ("xml", None, "<tools>\n</tools>", True),
        ("markdown", None, "# Tools Overview\n\n*End of Tools List.*", True),
        ("tool", None, "# Tools Overview", False),
        ("markdown", [object()], "# Tools Overview", False),
        # A title or summary request has its own prompt, with no tools in it.
        ("markdown", None, "", False),
        ("xml", None, "", False),
    ],
    ids=[
        "xml",
        "markdown",
        "native-format",
        "api-tools-sent",
        "markdown-no-overview",
        "xml-no-overview",
    ],
)
def test_text_tool_format_tells_the_model_its_tools_are_in_the_prompt(
    tool_format: str,
    api_tools: list | None,
    overview: str,
    expect_note: bool,
):
    """No API tool list made gpt-5.6-sol answer "tool unavailable" or guess output."""
    from gptme.tools import clear_tools, get_tool_format, init_tools, set_tool_format

    previous_format = get_tool_format()
    init_tools(["shell"])
    set_tool_format(tool_format)  # type: ignore[arg-type]
    try:
        response = _FakeSSEStreamResponse([{"type": "response.done"}])
        messages = [
            Message(role="system", content=f"You are gptme.\n\n{overview}".strip()),
            Message(role="user", content="hello"),
        ]

        with (
            patch(
                "gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()
            ),
            patch(
                "gptme.llm.llm_openai_subscription._http_session.post",
                return_value=response,
            ) as mock_post,
            patch(
                "gptme.llm.llm_openai_subscription._tool_spec_to_responses_tool",
                return_value={"type": "function", "name": "shell"},
            ),
        ):
            list(llm_openai_subscription.stream(messages, "gpt-5.6-sol", api_tools))
    finally:
        # The format lives in a context variable that outlasts the test.
        set_tool_format(previous_format)
        clear_tools()

    instructions = mock_post.call_args.kwargs["json"]["instructions"]
    assert instructions.startswith("You are gptme.")
    assert (
        llm_openai_subscription.TEXT_TOOL_FORMAT_NOTE in instructions
    ) is expect_note


@pytest.mark.parametrize("chunked", [False, True], ids=["content-length", "chunked"])
@pytest.mark.parametrize(
    "terminal_event",
    [
        "[DONE]",
        '{"type": "response.completed"}',
        '{"type": "response.done"}',
        '{"type": "response.incomplete"}',
    ],
    ids=["sentinel", "completed", "done", "incomplete"],
)
def test_stream_reuses_connection_across_completed_calls(
    chunked: bool, terminal_event: str
) -> None:
    """Completed streams should return reusable HTTP/1.1 connections to the pool."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from socket import socket

    # Retain the sockets so separate connections cannot reuse an object id.
    connections: list[socket] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            # Drain the request body so keep-alive framing stays valid.
            length = int(self.headers.get("Content-Length", 0))
            if length:
                self.rfile.read(length)
            connections.append(self.connection)
            chunks = (
                b'data: {"type": "response.output_text.delta", "delta": "hi"}\n\n',
                f"data: {terminal_event}\n\n".encode(),
            )
            body = b"".join(chunks)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if chunked:
                for index, chunk in enumerate(chunks):
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk + b"\r\n")
                    self.wfile.flush()
                    if index == len(chunks) - 1:
                        # Keep the HTTP chunk terminator unread when the event is
                        # consumed so the stream has to drain before closing.
                        time.sleep(0.05)
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass
            else:
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    auth = _make_auth()
    # Use a test-local Session: closing the module-level singleton would destroy
    # its connection pool for the rest of the test process.
    test_session = requests.Session()
    try:
        with (
            patch("gptme.llm.llm_openai_subscription.get_auth", return_value=auth),
            patch(
                "gptme.llm.llm_openai_subscription.CODEX_ENDPOINT",
                f"http://127.0.0.1:{server.server_port}/responses",
            ),
            patch.object(llm_openai_subscription, "_http_session", test_session),
        ):
            for _ in range(2):
                gen = llm_openai_subscription.stream(
                    [Message(role="user", content="hello")], "gpt-5.4"
                )
                while True:
                    try:
                        next(gen)
                    except StopIteration:
                        break
    finally:
        server.shutdown()
        server.server_close()
        test_session.close()

    assert len(connections) == 2, f"expected 2 requests, saw {len(connections)}"
    assert len(set(connections)) == 1, (
        "connection was not reused across completed calls — "
        f"distinct connections: {len(set(connections))}"
    )


_USAGE_LIMIT_BODY = json.dumps(
    {
        "error": {
            "type": "usage_limit_reached",
            "message": "The usage limit has been reached",
            "plan_type": "plus",
            "resets_in_seconds": 7200,
        }
    }
)


class _CountingPost:
    """Return a fresh response per POST and count the requests sent."""

    def __init__(self, status_code: int, body: str) -> None:
        self.status_code = status_code
        self.body = body
        self.calls = 0

    def __call__(self, *_args, **_kwargs) -> _Non200Response:
        self.calls += 1
        return _Non200Response(self.status_code, self.body)


def test_usage_limit_reached_is_not_retried(_backoff_delays):
    """A plan usage cap resets in hours: one POST, no backoff (gptme/gptme#5907)."""
    post = _CountingPost(429, _USAGE_LIMIT_BODY)

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch("gptme.llm.llm_openai_subscription._http_session.post", post),
        pytest.raises(requests.HTTPError, match="usage_limit_reached") as ei,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert post.calls == 1
    assert _backoff_delays == []
    mark_llm_reply_origin(ei.value)
    assert not is_transient_provider_error(ei.value)


def test_plain_429_is_still_retried(_backoff_delays):
    """An ordinary rate-limit 429 keeps its backoff and retries."""
    post = _CountingPost(
        429, json.dumps({"error": {"type": "rate_limit_exceeded", "message": "slow"}})
    )

    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch("gptme.llm.llm_openai_subscription._http_session.post", post),
        pytest.raises(requests.HTTPError, match="Codex API error 429") as ei,
    ):
        list(
            llm_openai_subscription.stream(
                [Message(role="user", content="hello")], "gpt-5.6-sol"
            )
        )

    assert post.calls > 1
    assert _backoff_delays
    mark_llm_reply_origin(ei.value)
    assert is_transient_provider_error(ei.value)


def _reset_callback_state(state: str) -> None:
    handler = llm_openai_subscription._OAuthCallbackHandler
    handler.authorization_code = None
    handler.error = None
    handler.expected_state = state


def test_pasted_callback_url_rejects_wrong_state_then_accepts(capsys):
    _reset_callback_state("good-state")
    lines = iter(
        [
            "",
            "http://localhost:1455/auth/callback?code=stale&state=old-state",
            "http://localhost:1455/auth/callback?state=good-state",
            "http://localhost:1455/auth/callback?code=the-code&state=good-state",
        ]
    )
    llm_openai_subscription._read_pasted_callback(lambda: next(lines), "good-state")
    handler = llm_openai_subscription._OAuthCallbackHandler
    assert handler.authorization_code == "the-code"
    assert handler.error is None
    out = capsys.readouterr().out
    assert "state mismatch" in out
    assert "No authorization code" in out


@pytest.mark.parametrize("junk", ["http://[x", "hello", "http://localhost:1455/"])
def test_malformed_paste_does_not_end_the_reader(junk, capsys):
    _reset_callback_state("s")
    lines = iter([junk, "http://localhost:1455/auth/callback?code=c&state=s"])
    llm_openai_subscription._read_pasted_callback(lambda: next(lines), "s")
    out = capsys.readouterr().out
    assert "not a callback URL" in out
    assert "state mismatch" not in out
    assert llm_openai_subscription._OAuthCallbackHandler.authorization_code == "c"


def test_pasted_callback_url_error_and_eof(capsys):
    _reset_callback_state("s")
    lines = iter(["http://localhost:1455/auth/callback?error=access_denied&state=s"])
    llm_openai_subscription._read_pasted_callback(lambda: next(lines), "s")
    assert llm_openai_subscription._OAuthCallbackHandler.error == "access_denied"

    _reset_callback_state("s")

    def eof() -> str:
        raise EOFError

    llm_openai_subscription._read_pasted_callback(eof, "s")
    assert llm_openai_subscription._OAuthCallbackHandler.authorization_code is None
    # Ctrl+D ends the pasting, not the login: say so.
    assert "still waiting for the browser" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.timeout(10)
def test_oauth_authenticate_accepts_pasted_callback_url(monkeypatch):
    """--no-browser on a remote host: the pasted redirect URL completes the login."""
    import queue
    from urllib.parse import parse_qs, urlparse

    # Bind the callback server to a free port so the test doesn't depend on 1455.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
    monkeypatch.setattr(llm_openai_subscription, "OAUTH_CALLBACK_PORT", free_port)

    pasted: queue.Queue[str] = queue.Queue()

    def on_url_ready(url: str) -> bool:
        state = parse_qs(urlparse(url).query)["state"][0]
        pasted.put(
            f"{llm_openai_subscription.OAUTH_REDIRECT_URI}?code=c0de&state={state}"
        )
        return False

    token_resp = MagicMock(status_code=200)
    token_resp.json.return_value = {"access_token": "a.eyJzdWIiOiJ1In0.s"}
    with (
        patch("gptme.llm.llm_openai_subscription.webbrowser.open") as browser,
        patch(
            "gptme.llm.llm_openai_subscription.requests.post", return_value=token_resp
        ) as post,
        patch("gptme.llm.llm_openai_subscription._save_tokens") as save,
    ):
        auth = llm_openai_subscription.oauth_authenticate(
            timeout=5.0,
            on_url_ready=on_url_ready,
            read_callback_url=lambda: pasted.get(timeout=5),
        )
    browser.assert_not_called()
    assert post.call_args.kwargs["data"]["code"] == "c0de"
    assert (
        post.call_args.kwargs["data"]["redirect_uri"]
        == llm_openai_subscription.OAUTH_REDIRECT_URI
    )
    assert auth.account_id == "u"
    save.assert_called_once()


def test_paste_reader_is_gone_when_the_browser_callback_ends_the_login(monkeypatch):
    """A reader left behind would take the answer to setup's next question."""
    import threading
    import time
    from urllib.parse import parse_qs, urlparse
    from urllib.request import urlopen

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
    monkeypatch.setattr(llm_openai_subscription, "OAUTH_CALLBACK_PORT", free_port)
    reading = threading.Event()
    in_read = []

    def read_line() -> str:
        in_read.append(True)
        reading.set()
        time.sleep(0.3)
        in_read.pop()
        return ""

    def on_url_ready(url: str) -> bool:
        state = parse_qs(urlparse(url).query)["state"][0]

        def callback():
            reading.wait(5)
            urlopen(
                f"http://localhost:{free_port}/auth/callback?code=c0de&state={state}",
                timeout=5,
            ).read()

        threading.Thread(target=callback, daemon=True).start()
        return False

    token_resp = MagicMock(status_code=200)
    token_resp.json.return_value = {"access_token": "a.eyJzdWIiOiJ1In0.s"}
    with (
        patch(
            "gptme.llm.llm_openai_subscription.requests.post", return_value=token_resp
        ),
        patch("gptme.llm.llm_openai_subscription._save_tokens"),
    ):
        llm_openai_subscription.oauth_authenticate(
            timeout=5.0, on_url_ready=on_url_ready, read_callback_url=read_line
        )
    assert not in_read


def test_pasted_callback_reader_stops_when_login_ends_elsewhere():
    """The paste thread must exit once the flow ends (callback, timeout, error)."""
    _reset_callback_state("s")
    stop = threading.Event()
    calls = {"n": 0}

    def idle() -> str:
        calls["n"] += 1
        if calls["n"] == 3:
            stop.set()
        return ""

    llm_openai_subscription._read_pasted_callback(idle, "s", stop)
    assert calls["n"] == 3
    assert llm_openai_subscription._OAuthCallbackHandler.authorization_code is None


def _sent_input(messages: list[Message], model: str) -> list[dict[str, Any]]:
    """The conversation as it goes out to the ChatGPT backend."""
    response = _FakeSSEStreamResponse([{"type": "response.done"}])
    with (
        patch("gptme.llm.llm_openai_subscription.get_auth", return_value=_make_auth()),
        patch(
            "gptme.llm.llm_openai_subscription._http_session.post",
            return_value=response,
        ) as post,
    ):
        list(llm_openai_subscription.stream(messages, model))
    return post.call_args.kwargs["json"]["input"]


@pytest.fixture
def picture(tmp_path: Path) -> Path:
    path = tmp_path / "receipt.png"
    Image.new("RGB", (3, 2), "red").save(path)
    return path


def _picture_parts(path: Path) -> list[dict[str, Any]]:
    data = base64.b64encode(path.read_bytes()).decode()
    return [
        {"type": "input_text", "text": f"![{path.name}]({path.name}):"},
        {
            "type": "input_image",
            "image_url": f"data:image/png;base64,{data}",
            "detail": "auto",
        },
    ]


@pytest.mark.parametrize("model", ["gpt-5.5", "gpt-5.5:high"])
def test_stream_sends_an_attached_picture(picture: Path, model: str):
    sent = _sent_input([Message("user", "what do you see?", files=[picture])], model)

    assert sent == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "what do you see?"},
                *_picture_parts(picture),
            ],
        }
    ]


def test_stream_sends_the_pictures_of_tools_as_user_messages(picture: Path):
    init_tools(allowlist=["shell"])
    calls = (
        '@shell(call_A): {"command": "echo A"}\n@shell(call_B): {"command": "echo B"}'
    )
    sent = _sent_input(
        [
            Message("user", "look at both"),
            Message("assistant", calls),
            Message("system", "Viewing A", call_id="call_A", files=[picture]),
            Message("system", "Viewing B", call_id="call_B", files=[picture]),
            # Tool formats without call IDs
            Message("system", "Viewing C", files=[picture]),
        ],
        "gpt-5.5",
    )

    parts = _picture_parts(picture)
    assert sent[-6:] == [
        {"type": "function_call_output", "call_id": "call_A", "output": "Viewing A"},
        {"role": "user", "content": parts},
        {"type": "function_call_output", "call_id": "call_B", "output": "Viewing B"},
        {"role": "user", "content": parts},
        {"role": "developer", "content": "Viewing C"},
        {"role": "user", "content": parts},
    ]


def test_a_picture_among_the_startup_files_leaves_the_instructions(picture: Path):
    """``[prompt] files`` may name a picture; its text stays with the instructions."""
    instructions, items = _messages_to_responses_input(
        [
            Message("system", "You are gptme.", files=[picture]),
            Message("system", "It is Saturday."),
            Message("user", "hello"),
        ],
        get_model("openai-subscription/gpt-5.5"),
    )
    assert instructions == "You are gptme.\n\nIt is Saturday."
    assert items == [
        {"role": "user", "content": _picture_parts(picture)},
        {"role": "user", "content": "hello"},
    ]


def test_a_picture_in_a_later_system_message_stays_in_its_place(picture: Path):
    _, items = _messages_to_responses_input(
        [
            Message("user", "hello"),
            Message("system", "A notice.", files=[picture]),
            Message("system", "Another."),
        ],
        get_model("openai-subscription/gpt-5.5"),
    )
    assert items[1:] == [
        {"role": "developer", "content": "A notice."},
        {"role": "user", "content": _picture_parts(picture)},
        {"role": "developer", "content": "Another."},
    ]


def test_a_picture_with_only_system_messages_is_sent(picture: Path):
    instructions, items = _messages_to_responses_input(
        [Message("system", "You are gptme.", files=[picture])],
        get_model("openai-subscription/gpt-5.5"),
    )
    assert instructions == "You are gptme."
    assert items == [{"role": "user", "content": _picture_parts(picture)}]


def test_stream_says_why_a_file_is_not_shown(tmp_path: Path):
    photo = tmp_path / "IMG_2042.HEIC"
    photo.write_bytes(b"\x00\x01")
    init_tools(allowlist=["shell"])
    sent = _sent_input(
        [
            Message("user", "what do you see?", files=[photo]),
            Message("assistant", '@shell(call_A): {"command": "echo A"}'),
            Message("system", "Viewing", call_id="call_A", files=[photo]),
        ],
        "gpt-5.5",
    )

    assert sent[0]["content"].startswith("what do you see?\n\n[WARNING: Can't show")
    assert photo.name in sent[0]["content"]
    assert sent[-1]["output"].startswith("Viewing\n\n[WARNING: Can't show")


def test_port_with_only_a_closed_connection_in_time_wait_is_available():
    """The callback server closes a browser's spare connection first, which
    leaves a TIME_WAIT on its port; the next sign-in must still get the port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port))
        accepted, _ = listener.accept()
        accepted.close()  # the server side closes first: TIME_WAIT is on `port`
        client.recv(1)
        client.close()
    assert llm_openai_subscription._is_port_available(port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        busy.bind(("127.0.0.1", port))
        busy.listen()
        assert not llm_openai_subscription._is_port_available(port)


def test_port_check_does_not_set_reuseaddr_on_windows(monkeypatch):
    """On Windows SO_REUSEADDR lets a bind pass over a live listener, so the
    probe must not set it there."""
    options: list[tuple[int, int, int]] = []

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def setsockopt(self, level, name, value):
            options.append((level, name, value))

        def bind(self, addr):
            pass

    # Namespaces on the module, so only _is_port_available sees the fakes (the
    # real socket and sys modules are shared with every thread in the process).
    monkeypatch.setattr(
        llm_openai_subscription,
        "socket",
        SimpleNamespace(
            socket=lambda *a: FakeSocket(),
            AF_INET=socket.AF_INET,
            SOCK_STREAM=socket.SOCK_STREAM,
            SOL_SOCKET=socket.SOL_SOCKET,
            SO_REUSEADDR=socket.SO_REUSEADDR,
        ),
    )
    monkeypatch.setattr(
        llm_openai_subscription, "sys", SimpleNamespace(platform="win32")
    )
    assert llm_openai_subscription._is_port_available(1455)
    assert options == []
    monkeypatch.setattr(
        llm_openai_subscription, "sys", SimpleNamespace(platform="linux")
    )
    assert llm_openai_subscription._is_port_available(1455)
    assert [o[1] for o in options] == [socket.SO_REUSEADDR]
