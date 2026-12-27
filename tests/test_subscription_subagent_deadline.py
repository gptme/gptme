"""A thread-mode subagent's request on the ChatGPT login ends with the subagent."""

import json
import threading
import time
from types import SimpleNamespace
from typing import Any, cast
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
            _run.output = list(  # type: ignore[attr-defined]
                llm_openai_subscription.stream(messages, "gpt-5.6-sol")
            )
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


def test_terminal_event_reached_at_the_deadline_is_delivered(clock):
    """A complete reply is delivered even when it is the last thing the deadline allows."""
    text = {"type": "response.output_text.delta", "delta": "hello"}
    completed = {
        "type": "response.completed",
        "response": {"output": [], "usage": {}},
    }
    # The terminal event is the 5th read: it arrives exactly as time runs out,
    # and the events after it are never read (the response is closed, not drained).
    response = _Response(clock, [text, THINKING, THINKING, THINKING, completed, text])
    _run(response)
    assert response.read == 5
    assert "".join(_run.output) == "hello"  # type: ignore[attr-defined]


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


@pytest.mark.parametrize("stopped", ["cancelled", "expired"])
@pytest.mark.parametrize("failure", ["connection", "rate-limit", "incomplete"])
def test_retry_preserves_subagent_stop(clock, waits, stopped, failure):
    """A stop during the first failing request is not a provider failure."""
    request_cancel.bind_thread_request_cancel()

    def opening():
        if stopped == "cancelled":
            request_cancel.abort_thread(threading.current_thread())
        else:
            clock.now += 5
        if failure == "connection":
            raise requests.ConnectionError("dropped connection")
        if failure == "rate-limit":
            response = requests.Response()
            response.status_code = 429
            raise requests.HTTPError("429", response=response)
        raise llm_openai_subscription.SubscriptionStreamIncompleteError(
            received_events=False, emitted_output=False
        )

    expected = request_cancel.RequestAborted if stopped == "cancelled" else TimeoutError
    try:
        with pytest.raises(expected, match="cancelled|deadline"):
            _run(opening=opening)
        assert waits == []
        assert len(_run.posts) == 1  # type: ignore[attr-defined]
    finally:
        request_cancel.release_thread_request_cancel()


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


@pytest.mark.slow
@pytest.mark.parametrize(
    "framing", ["content-length", "chunked", "single-chunk", "close"]
)
@pytest.mark.parametrize("status_code", [200, 429])
@pytest.mark.parametrize("deadline", [0.4, None])
def test_fragmented_sse_line_cannot_extend_subagent_deadline(
    monkeypatch, framing, status_code, deadline
):
    """Exercise requests/urllib3 buffering, not a fake iter_lines generator."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    stopped = threading.Event()
    body = b'data: {"type": "response.done", "padding": "' + b"x" * 1024 + b'"}\n\n'

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.close_connection = True
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status_code)
            self.send_header("Content-Type", "text/event-stream")
            if status_code == 429:
                self.send_header("Retry-After", "60")
            if framing in ("chunked", "single-chunk"):
                self.send_header("Transfer-Encoding", "chunked")
            elif framing == "close":
                self.send_header("Connection", "close")
            else:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                if framing == "single-chunk":
                    self.wfile.write(f"{len(body):X}\r\n".encode())
                for offset in range(0, len(body), 32):
                    fragment = body[offset : offset + 32]
                    if framing == "chunked":
                        fragment = (
                            f"{len(fragment):X}\r\n".encode() + fragment + b"\r\n"
                        )
                    self.wfile.write(fragment)
                    self.wfile.flush()
                    if stopped.wait(0.05):
                        return
                if framing == "single-chunk":
                    self.wfile.write(b"\r\n")
                if framing in ("chunked", "single-chunk"):
                    self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                pass  # The deadline closes the client socket mid-line.

        def log_message(self, *_):
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = False  # server_close joins every request handler.

    server = Server(("127.0.0.1", 0), Handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    auth = llm_openai_subscription.SubscriptionAuth(
        access_token="t",
        refresh_token="r",
        account_id="a",
        expires_at=time.time() + 3600,
    )
    monkeypatch.setattr(llm_openai_subscription, "get_auth", lambda: auth)
    monkeypatch.setenv("GPTME_SUBSCRIPTION_STREAM_RETRIES", "0")
    endpoint = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(llm_openai_subscription, "CODEX_ENDPOINT", endpoint)
    with requests.Session() as session:
        monkeypatch.setattr(llm_openai_subscription, "_http_session", session)
        subagent_deadline.set_subagent_request_deadline(
            time.time() + deadline if deadline is not None else None
        )
        started = time.monotonic()
        try:
            if deadline is not None or status_code != 200:
                with pytest.raises(
                    (
                        TimeoutError,
                        requests.RequestException,
                        llm_openai_subscription.SubscriptionStreamIncompleteError,
                    )
                ):
                    list(
                        llm_openai_subscription.stream(
                            [Message("user", "hello")], "gpt-5.6-sol"
                        )
                    )
            else:
                list(
                    llm_openai_subscription.stream(
                        [Message("user", "hello")], "gpt-5.6-sol"
                    )
                )
            elapsed = time.monotonic() - started
            adapter = session.get_adapter(endpoint)
            assert isinstance(adapter, requests.adapters.HTTPAdapter)
            pool = adapter.poolmanager.connection_from_url(endpoint)
            assert pool.pool is not None
            assert pool.pool.qsize() == pool.pool.maxsize
        finally:
            subagent_deadline.set_subagent_request_deadline(None)
            stopped.set()
            server.shutdown()
            server.server_close()
            server_thread.join(2)
    if deadline is not None:
        assert elapsed < 1.0, f"fragmented response held the worker for {elapsed:.2f}s"
    else:
        assert elapsed >= 1.0  # Ordinary requests keep reading the same fragments.


@pytest.mark.parametrize("fails", [False, True])
def test_watchdog_stops_before_pool_slot_is_returned(clock, monkeypatch, fails):
    timers = []
    timer_class = threading.Timer

    def timer(*args):
        watchdog = timer_class(*args)
        timers.append(watchdog)
        return watchdog

    response = _Response(clock, [])
    pool = object()
    response.raw._pool = pool
    cleanup = []

    def close():
        assert not timers[0].is_alive()
        assert response.raw._pool is None
        cleanup.append("close")

    def release():
        assert not timers[0].is_alive()
        assert response.raw._pool is pool
        cleanup.append("release")

    monkeypatch.setattr(llm_openai_subscription.threading, "Timer", timer)
    monkeypatch.setattr(response, "close", close)
    response.raw.release_conn = release
    try:
        with llm_openai_subscription._response_deadline(
            cast(requests.Response, response)
        ) as watched:
            assert watched
            assert response.raw._pool is None
            assert timers[0].is_alive()
            if fails:
                raise ValueError("reader failed")
    except ValueError:
        assert fails
    assert cleanup == ["close", "release"]
