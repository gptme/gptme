"""A thread-mode subagent's request on the ChatGPT login ends with the subagent."""

import json
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import requests

from gptme.llm import llm_openai_subscription, request_cancel, subagent_deadline
from gptme.message import Message

THINKING = {"type": "response.in_progress"}
DONE = {"type": "response.done"}
KEEP_ALIVE: dict[str, Any] = {}


class _Clock:
    now = 1000.0

    def time(self) -> float:
        return self.now


class _Response:
    """An open SSE response; the clock moves one second per event."""

    status_code = 200

    def __init__(self, clock: _Clock, events: list[dict[str, Any]]) -> None:
        self.clock = clock
        self.events = events
        self.read = 0
        self.read_timeouts: list[float] = []
        sock = SimpleNamespace(settimeout=self.read_timeouts.append)
        self.raw = SimpleNamespace(connection=SimpleNamespace(sock=sock))

    def iter_lines(self):
        for event in self.events:
            self.clock.now += 1.0
            self.read += 1
            yield f"data: {json.dumps(event)}".encode() if event else b": keep-alive"

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _default_settings(monkeypatch):
    monkeypatch.delenv("GPTME_SUBSCRIPTION_READ_TIMEOUT", raising=False)
    monkeypatch.delenv("GPTME_SUBSCRIPTION_STREAM_RETRIES", raising=False)


@pytest.fixture
def clock(monkeypatch):
    """The subagent has 5 seconds left."""
    clock = _Clock()
    monkeypatch.setattr(subagent_deadline, "time", clock)
    subagent_deadline.set_subagent_request_deadline(clock.now + 5)
    yield clock
    subagent_deadline.set_subagent_request_deadline(None)


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    waits: list[float] = []

    def wait(delay, *_):
        waits.append(delay)
        return False

    monkeypatch.setattr(llm_openai_subscription, "backoff_wait", wait)
    return waits


def _run(*responses, opening=lambda: None):
    def post(*_, **__):
        opening()
        return next(answers)

    answers = iter(responses)
    auth = llm_openai_subscription.SubscriptionAuth(
        access_token="t",
        refresh_token="r",
        account_id="a",
        expires_at=time.time() + 3600,
    )
    with (
        patch.object(llm_openai_subscription, "get_auth", return_value=auth),
        patch.object(
            llm_openai_subscription._http_session, "post", side_effect=post
        ) as mock_post,
    ):
        messages = [Message("user", "hello")]
        try:
            list(llm_openai_subscription.stream(messages, "gpt-5.6-sol"))
        finally:
            _run.posts = mock_post.call_args_list  # type: ignore[attr-defined]
    return mock_post.call_args_list


def test_request_timeouts_end_at_the_deadline(clock):
    posts = _run(_Response(clock, [DONE]))
    assert posts[0].kwargs["timeout"] == (5.0, 5.0)


def test_slow_headers_count_against_the_deadline(clock):
    def opening():
        clock.now += 2

    response = _Response(clock, [DONE])
    _run(response, opening=opening)
    assert response.read_timeouts == [3.0]


@pytest.mark.parametrize("event", [THINKING, KEEP_ALIVE])
def test_steady_stream_ends_at_the_deadline(clock, event):
    response = _Response(clock, [event] * 20)
    with pytest.raises(TimeoutError, match="deadline"):
        _run(response)
    assert response.read == 5


def test_pause_after_events_ends_at_the_deadline(clock):
    response = _Response(clock, [THINKING, THINKING, THINKING])
    with pytest.raises(llm_openai_subscription.SubscriptionStreamIncompleteError):
        _run(response)
    assert response.read_timeouts == [5.0, 4.0, 3.0, 2.0]


def test_no_retry_wait_past_the_deadline(clock, waits):
    limited = requests.Response()
    limited.status_code = 429
    limited._content = b"slow down"
    limited.headers["Retry-After"] = "25"
    with pytest.raises(requests.HTTPError, match="429"):
        _run(limited, _Response(clock, [DONE]))
    assert waits == []
    assert len(_run.posts) == 1  # type: ignore[attr-defined]


def test_cancelled_subagent_sends_nothing_more():
    errors: list[BaseException] = []

    def work():
        request_cancel.bind_thread_request_cancel()
        request_cancel.abort_thread(threading.current_thread())
        try:
            _run(_Response(_Clock(), [DONE]))
        except request_cancel.RequestAborted as e:
            errors.append(e)
        finally:
            request_cancel.release_thread_request_cancel()

    worker = threading.Thread(target=work)
    worker.start()
    worker.join(10)
    assert len(errors) == 1
    assert _run.posts == []  # type: ignore[attr-defined]
