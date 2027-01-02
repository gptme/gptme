"""Web search through the conversation's ChatGPT login."""

import json
import socket
import threading
import time
from unittest.mock import MagicMock, patch

import pytest
import requests

from gptme.llm import llm_openai_subscription as subscription
from gptme.llm import request_cancel, subagent_deadline
from gptme.llm.models import set_default_model
from gptme.llm.models.resolution import _default_model_var
from gptme.tools import browser
from gptme.tools._url_safety import set_session_allow_hosts

SEARCHED = {"type": "web_search_call", "status": "completed"}


FAILED = {"type": "web_search_call", "status": "failed"}


def message(text, *cited, phase="final_answer"):
    notes = [{"type": "url_citation", "url": u, "title": t} for u, t in cited]
    return {
        "type": "message",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": notes}],
    }


def stream(*items, end="response.completed", status=200, error=None):
    events = [{"type": "response.output_item.done", "item": i} for i in items]
    if end:
        events.append({"type": end, "response": {"error": error}})
    response = MagicMock(status_code=status, text="refused")
    response.__enter__.return_value = response
    response.iter_lines.return_value = [
        f"data: {json.dumps(event)}".encode() for event in events
    ]
    return response


@pytest.fixture(autouse=True)
def _lynx_without_keys(monkeypatch):
    monkeypatch.setattr(browser, "browser", "lynx")
    monkeypatch.setattr(browser, "has_perplexity", False)
    monkeypatch.setattr(
        browser, "search_lynx", lambda query, engine: f"{engine} result", raising=False
    )
    auth = subscription.SubscriptionAuth(
        access_token="t",
        refresh_token=None,
        account_id="a",
        expires_at=time.time() + 3600,
    )
    monkeypatch.setattr(subscription, "_auth", auth)
    token = _default_model_var.set(None)
    yield
    _default_model_var.reset(token)
    set_session_allow_hosts(None)


@pytest.fixture
def post():
    with patch.object(subscription._http_session, "post") as post:
        yield post


def test_a_chatgpt_conversation_searches_through_its_login(post, monkeypatch):
    monkeypatch.setenv("GPTME_THINKING_EFFORT", "xhigh")
    set_default_model("openai-subscription/gpt-6-astra:high")
    post.return_value = stream(SEARCHED, message("91 x 55 mm"))
    assert browser.search("meishi size") == "91 x 55 mm"
    body = post.call_args.kwargs["json"]
    assert body["model"] == "gpt-6-astra"
    assert body["input"][-1]["content"][0]["text"] == "meishi size"
    assert body["tools"] == [{"type": "web_search"}]
    assert body["tool_choice"] == "required"
    assert body["reasoning"] == {"effort": "low"}


def test_cited_pages_missing_from_the_text_are_listed(post):
    set_default_model("openai-subscription/gpt-6-astra")
    post.return_value = stream(
        SEARCHED,
        message(
            "See https://a.example/deep.",
            ("https://a.example/deep", "Deep"),
            ("https://a.example/", "Front"),
        ),
    )
    assert browser.search("query") == (
        "See https://a.example/deep.\n\nSources:\n- Front: https://a.example/"
    )


def test_an_answer_may_end_with_the_done_marker_alone(post):
    set_default_model("openai-subscription/gpt-6-astra")
    post.return_value = stream(SEARCHED, message("Found."), end=None)
    post.return_value.iter_lines.return_value.append(b"data: [DONE]")
    assert browser.search("query") == "Found."


def test_what_the_model_says_before_searching_is_left_out(post):
    set_default_model("openai-subscription/gpt-6-astra")
    post.return_value = stream(
        message("Let me look.", phase="commentary"), SEARCHED, message("Found.")
    )
    assert browser.search("query") == "Found."


def test_the_reason_for_a_failure_is_named(post):
    set_default_model("openai-subscription/gpt-6-astra")
    post.return_value = stream(
        end="response.failed", error={"code": "rate_limit", "message": "Try later"}
    )
    assert "rate_limit: Try later" in browser.search("query", "chatgpt")


def test_a_cancelled_subagent_sends_no_search(post, monkeypatch):
    def cancelled():
        raise subscription.RequestAborted("cancelled")

    monkeypatch.setattr(subscription, "_subagent_time_left", cancelled)
    set_default_model("openai-subscription/gpt-6-astra")
    assert browser.search("query", "chatgpt").startswith("Error:")
    post.assert_not_called()


@pytest.mark.parametrize("engine", [None, "chatgpt"], ids=["any", "only-chatgpt"])
@pytest.mark.parametrize("fails", [False, True], ids=["answering", "silent"])
def test_a_subagent_cancelled_while_searching_asks_no_other_engine(
    post, monkeypatch, fails, engine
):
    asked = []
    monkeypatch.setattr(browser, "search_lynx", lambda q, engine: asked.append(engine))
    set_default_model("openai-subscription/gpt-6-astra")
    worker = threading.current_thread()

    def cancelled_meanwhile(*args, **kwargs):
        request_cancel.abort_thread(worker)
        if fails:
            raise requests.ReadTimeout("silent")
        return stream(SEARCHED, message("Too late."))

    post.side_effect = cancelled_meanwhile
    request_cancel.bind_thread_request_cancel()
    try:
        with pytest.raises(request_cancel.RequestAborted):
            browser.search("query", engine)
    finally:
        request_cancel.release_thread_request_cancel()
    assert asked == []


@pytest.mark.parametrize("engine", [None, "chatgpt"], ids=["any", "only-chatgpt"])
def test_a_subagent_out_of_time_asks_no_other_engine(post, monkeypatch, engine):
    asked = []
    monkeypatch.setattr(browser, "search_lynx", lambda q, engine: asked.append(engine))
    set_default_model("openai-subscription/gpt-6-astra")

    def time_runs_out(*args, **kwargs):
        monkeypatch.setattr(subagent_deadline._deadline, "value", 1.0, raising=False)
        raise requests.ReadTimeout("silent")

    post.side_effect = time_runs_out
    with pytest.raises(TimeoutError, match="deadline"):
        browser.search("query", engine)
    assert asked == []


@pytest.fixture
def silent_server(monkeypatch, request):
    """A real connection that sends its headers and then goes silent."""
    more_headers = getattr(request, "param", b"")
    server = socket.create_server(("127.0.0.1", 0))
    done = threading.Event()
    requested = threading.Event()

    def serve():
        connection, _ = server.accept()
        with connection:
            connection.recv(65536)
            requested.set()
            connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + more_headers
                + b"\r\n"
            )
            done.wait(20)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.getsockname()[1]}/"
    monkeypatch.setattr(subscription, "CODEX_ENDPOINT", url)
    monkeypatch.setattr("gptme.tools._browser_chatgpt._SILENCE_TIMEOUT", 10)
    yield requested
    done.set()
    thread.join(5)
    server.close()


def test_a_search_does_not_outlast_the_subagent(silent_server, monkeypatch):
    set_default_model("openai-subscription/gpt-6-astra")
    started = time.time()
    monkeypatch.setattr(
        subagent_deadline._deadline, "value", started + 1, raising=False
    )
    with pytest.raises(TimeoutError, match="deadline"):
        browser.search("query")
    assert time.time() - started < 5


@pytest.mark.parametrize(
    "silent_server",
    [b"", b"Transfer-Encoding: chunked\r\n"],
    ids=["plain", "chunked"],
    indirect=True,
)
def test_a_silent_read_ends_with_the_search_time(silent_server, monkeypatch, caplog):
    """Outside a subagent, too, and before the longer limit for silence."""
    monkeypatch.setattr("gptme.tools._browser_chatgpt._TOTAL_TIMEOUT", 1)
    # The limit for a read is set once, when there is still more time.
    post = subscription._http_session.post
    monkeypatch.setattr(
        subscription._http_session,
        "post",
        lambda *args, **kwargs: post(*args, **{**kwargs, "timeout": 10}),
    )
    set_default_model("openai-subscription/gpt-6-astra")
    started = time.monotonic()
    assert browser.search("query") == "google result"
    assert time.monotonic() - started < 5
    assert silent_server.is_set()
    assert "took too long" in caplog.text


def test_the_timeouts_shrink_to_the_time_the_subagent_has_left(post, monkeypatch):
    monkeypatch.setattr(subscription, "_subagent_time_left", lambda: 5.0)
    set_default_model("openai-subscription/gpt-6-astra")
    post.return_value = stream(SEARCHED, message("Found."))
    assert browser.search("query") == "Found."
    assert post.call_args.kwargs["timeout"] == (5.0, 5.0)


@pytest.mark.parametrize(
    ("seconds_left", "waits"),
    [
        pytest.param(None, [(10, 30)], id="no-subagent"),
        pytest.param(100.0, [(10, 30)], id="enough-time"),
        pytest.param(60.0, [], id="too-little-time"),
    ],
)
def test_the_login_is_renewed_with_enough_time_or_not_at_all(
    post, monkeypatch, seconds_left, waits
):
    """A renewal that is cut short can cost the user the login."""
    old = subscription.SubscriptionAuth(
        access_token="t", refresh_token="r", account_id="a", expires_at=0
    )
    asked: list[tuple[float, float]] = []

    def silent(url, timeout, **kwargs):
        asked.append(timeout)
        raise requests.ReadTimeout("silent")

    monkeypatch.setattr(subscription, "_auth", old)
    monkeypatch.setattr(subscription, "_load_tokens", lambda: old)
    monkeypatch.setattr(requests, "post", silent)
    monkeypatch.setattr(subscription, "_subagent_time_left", lambda: seconds_left)
    set_default_model("openai-subscription/gpt-6-astra")
    assert browser.search("query") == "google result"
    assert asked == waits
    post.assert_not_called()


def test_a_login_renewed_by_another_process_needs_no_extra_time(post, monkeypatch):
    old, renewed = (
        subscription.SubscriptionAuth(
            access_token="t", refresh_token="r", account_id="a", expires_at=expires
        )
        for expires in (0, time.time() + 3600)
    )
    monkeypatch.setattr(subscription, "_auth", old)
    monkeypatch.setattr(subscription, "_load_tokens", lambda: renewed)
    monkeypatch.setattr(subscription, "_subagent_time_left", lambda: 60.0)
    set_default_model("openai-subscription/gpt-6-astra")
    post.return_value = stream(SEARCHED, message("Found."))
    assert browser.search("query") == "Found."


@pytest.mark.parametrize("model", [None, "openai/gpt-6-luna", "local/llama3.2:3b"])
def test_other_conversations_never_use_the_login(post, model):
    if model:
        set_default_model(model)
    assert browser.search("query") == "google result"
    assert browser.search("query", "chatgpt").startswith("Error:")
    post.assert_not_called()


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(requests.ReadTimeout("silent"), id="silent"),
        pytest.param(stream(status=429), id="refused"),
        pytest.param(stream(message("From memory.")), id="not-searched"),
        pytest.param(stream(FAILED, message("From memory.")), id="search-failed"),
        pytest.param(stream(SEARCHED), id="no-answer"),
        pytest.param(
            stream(message("Let me look.", phase="commentary"), SEARCHED),
            id="only-commentary",
        ),
        pytest.param(stream(SEARCHED, message(" \n")), id="empty-answer"),
        pytest.param(
            stream(SEARCHED, message("1. Foo, 2."), end="response.incomplete"),
            id="cut-off",
        ),
        pytest.param(stream(SEARCHED, message("1. Foo"), end=None), id="dropped"),
    ],
)
def test_a_failed_search_asks_the_next_engine_at_once(post, reply):
    set_default_model("openai-subscription/gpt-6-astra")
    post.side_effect = [reply]  # a second request would fail the test
    assert browser.search("query") == "google result"
    assert max(post.call_args.kwargs["timeout"]) <= 60


def test_an_answer_that_never_ends_is_given_up(post, monkeypatch):
    monkeypatch.setattr("gptme.tools._browser_chatgpt._TOTAL_TIMEOUT", 0.2)
    set_default_model("openai-subscription/gpt-6-astra")

    def endless():
        while True:
            time.sleep(0.01)
            yield b'data: {"type": "response.in_progress"}'

    post.return_value = stream()
    post.return_value.iter_lines.return_value = endless()
    assert browser.search("query") == "google result"
    post.assert_called_once()


def test_no_search_past_the_host_allowlist(post):
    set_default_model("openai-subscription/gpt-6-astra")
    set_session_allow_hosts(["chatgpt.com"])
    assert "chatgpt" not in browser._available_search_engines()
    assert "chatgpt" not in browser._tool_instructions()
    assert browser.search("query", "chatgpt").startswith("Error:")
    assert browser._search_with_engine("query", "chatgpt").startswith("Error:")
    assert browser.search("query") == "google result"
    post.assert_not_called()
