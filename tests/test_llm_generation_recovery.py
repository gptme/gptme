"""Offline generation replay: only complete attempts may escape reply()."""

import asyncio
import copy
import socket
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, NoReturn
from unittest.mock import Mock

import httpx
import httpx2
import pytest
import requests

from gptme import llm
from gptme.config import get_config
from gptme.hooks import HookType, clear_hooks, register_hook
from gptme.llm import recovery
from gptme.message import Message

MODEL = "openai/gpt-4o"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    clear_hooks()
    monkeypatch.setattr(llm, "init_llm", lambda *a: None)
    monkeypatch.setattr(llm, "is_output_quiet", lambda: True)
    monkeypatch.setattr(
        llm, "get_model", lambda *a: Mock(supports_parallel_tool_calls=False)
    )
    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
    monkeypatch.setattr(recovery, "get_max_retries", lambda: 3)
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a: False)
    # Neither the environment nor a developer's config.toml may set a timeout.
    monkeypatch.setattr(get_config(), "env_overrides", {"LLM_API_TIMEOUT": "600"})
    yield
    clear_hooks()


def install_stream(monkeypatch, attempts):
    calls: list[list[Message]] = []
    closed: list[int] = []

    def stream(messages, model, tools, **kwargs):
        index = len(calls)
        calls.append(copy.deepcopy(messages))

        def gen():
            try:
                for value in attempts[index]:
                    if isinstance(value, BaseException):
                        raise value
                    yield value
                return {"model": model, "usage": {"output_tokens": index + 1}}
            finally:
                closed.append(index)

        return llm._StreamWithMetadata(gen(), model)

    monkeypatch.setattr(llm, "_stream", stream)
    return calls, closed


def test_partial_text_is_discarded_and_preview_reset(monkeypatch):
    calls, closed = install_stream(
        monkeypatch, [["discard me\n", requests.ConnectionError("cut")], ["success"]]
    )
    messages = [Message("user", "hello"), Message("assistant", "already committed")]
    before = copy.deepcopy(messages)
    preview: list[str] = []
    notices: list[recovery.RetryNotice] = []

    def reset(notice):
        notices.append(notice)
        preview.clear()

    with recovery.recovery_notifications(reset):
        result = llm.reply(messages, MODEL, stream=True, on_token=preview.append)
    assert result.content == "success"
    assert preview == ["success"]
    assert len(notices) == 1 and notices[0].partial_output
    assert notices[0].attempt == 1 and notices[0].max_attempts == 3
    assert messages == before and calls == [before, before]
    assert closed == [0, 1]
    assert result.metadata is not None
    assert result.metadata["usage"]["output_tokens"] == 2
    assert not recovery.recovery_active()


CALL = '@shell(call_first): {"command": "echo first"}'
REPLAYED = '@shell(call_second): {"command": "echo second"}'


def reply_with_lost_tail(monkeypatch, error, first=CALL):
    """reply() breaks at the call in ``first``; reading the rest raises ``error``."""
    from gptme.tools import init_tools
    from gptme.tools.base import set_tool_format

    set_tool_format("tool")
    tools = init_tools(allowlist=["shell"])
    calls, closed = install_stream(monkeypatch, [[first, error], [REPLAYED]])
    result = llm.reply([Message("user", "tool")], MODEL, stream=True, tools=tools)
    return result, calls, closed


def openai_connection_error():
    from openai import APIConnectionError

    return APIConnectionError(request=httpx2.Request("POST", "http://test/v1"))


@pytest.mark.parametrize(
    "error",
    [
        httpx.RemoteProtocolError("cut"),
        httpx.ReadTimeout("stalled"),
        httpx2.ReadError("cut"),
        requests.exceptions.ChunkedEncodingError("cut"),
        openai_connection_error(),
    ],
    ids=lambda e: type(e).__module__.split(".")[0] + "." + type(e).__name__,
)
def test_connection_lost_after_a_complete_call_keeps_it(monkeypatch, caplog, error):
    """What follows the call is dropped anyway, so losing it costs no new request."""
    result, calls, closed = reply_with_lost_tail(monkeypatch, error)
    assert result.content == CALL
    assert len(calls) == 1 and closed == [0]
    # The final usage event was in the lost part: none is made up.
    assert result.metadata is not None
    assert result.metadata["model"] == MODEL and "usage" not in result.metadata
    assert "keeping the reply" in caplog.text


def test_connection_lost_after_an_invented_result_keeps_the_reply(monkeypatch):
    """The text from the invented result on is dropped too, received or not."""
    from gptme.tools import init_tools
    from gptme.tools.base import set_tool_format

    monkeypatch.setenv("GPTME_BREAK_ON_TOOLUSE", "0")
    set_tool_format("markdown")
    tools = init_tools(allowlist=["shell"])
    call = "```shell\necho hi\n"
    calls, closed = install_stream(
        monkeypatch,
        [
            [call, "```Ran command: `echo hi`\n", httpx.ReadError("cut")],
            ["replayed"],
        ],
    )
    result = llm.reply([Message("user", "tool")], MODEL, stream=True, tools=tools)
    assert result.content.startswith(call) and "Ran command" not in result.content
    assert len(calls) == 1 and closed == [0]


def responses_error():
    from gptme.llm.openai_responses import ResponsesStreamError

    return ResponsesStreamError.from_error("response.failed", {"code": "server_error"})


def test_provider_failure_after_a_complete_call_still_replays(monkeypatch):
    """The provider said that this generation failed: its call must not run."""
    result, calls, closed = reply_with_lost_tail(monkeypatch, responses_error())
    assert result.content == REPLAYED
    assert len(calls) == 2 and closed == [0, 1]


def test_other_error_after_a_complete_call_is_raised(monkeypatch):
    with pytest.raises(ValueError, match="bug"):
        reply_with_lost_tail(monkeypatch, ValueError("bug"))


def test_connection_lost_inside_a_call_still_replays(monkeypatch):
    result, calls, _ = reply_with_lost_tail(
        monkeypatch, httpx.RemoteProtocolError("cut"), first=CALL[:-2]
    )
    assert result.content == REPLAYED and len(calls) == 2


def test_cancel_after_a_complete_call_does_not_keep_it(monkeypatch):
    """A cancel can cut the connection itself; that must not run the call."""
    from gptme.llm import request_cancel

    monkeypatch.setattr(request_cancel, "request_aborted", lambda: True)
    with pytest.raises(request_cancel.RequestAborted):
        reply_with_lost_tail(monkeypatch, httpx.ReadError("cut"))


def test_stop_after_a_complete_call_does_not_keep_it(monkeypatch):
    class Stopped(Exception):
        pass

    checks: list[int] = []

    def gate():
        checks.append(1)
        # reply() and the first attempt pass; the Stop lands during the stream.
        if len(checks) > 2:
            raise Stopped

    with recovery.generation_gate(gate), pytest.raises((Stopped, httpx.ReadError)):
        reply_with_lost_tail(monkeypatch, httpx.ReadError("cut"))
    assert len(checks) > 2


@pytest.mark.parametrize(
    "error",
    [
        ValueError("bug"),
        requests.HTTPError(response=Mock(status_code=401)),
        requests.HTTPError(response=Mock(status_code=403)),
        requests.HTTPError(response=Mock(status_code=400)),
    ],
)
def test_permanent_errors_do_not_retry(monkeypatch, error):
    calls, _ = install_stream(monkeypatch, [[error]])
    with pytest.raises(type(error)) as caught:
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert caught.value is error and len(calls) == 1


@pytest.mark.parametrize("cancel", [KeyboardInterrupt(), asyncio.CancelledError()])
def test_cancellation_propagates_without_partial_message(monkeypatch, cancel):
    calls, closed = install_stream(monkeypatch, [["partial", cancel]])
    with pytest.raises(type(cancel)):
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert len(calls) == 1 and closed == [0]
    assert not recovery.recovery_active()


def test_exhaustion_returns_last_error_not_partial_message(monkeypatch):
    errors = [requests.exceptions.ChunkedEncodingError(str(i)) for i in range(3)]
    calls, _ = install_stream(monkeypatch, [["partial\n", e] for e in errors])
    with pytest.raises(requests.exceptions.ChunkedEncodingError) as caught:
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert caught.value is errors[-1] and len(calls) == 3


def test_callback_transport_exception_is_not_provider_failure(monkeypatch):
    calls, _ = install_stream(monkeypatch, [["hello\n"]])
    error = requests.ConnectionError("callback, not provider")

    def callback(_):
        raise error

    with pytest.raises(requests.ConnectionError) as caught:
        llm.reply([Message("user", "hi")], MODEL, stream=True, on_token=callback)
    assert caught.value is error and len(calls) == 1
    assert not llm.is_provider_error(error)


def test_generation_hooks_run_once_and_hook_errors_are_not_retried(monkeypatch):
    calls, _ = install_stream(monkeypatch, [[httpx.ReadTimeout("timeout")], ["ok"]])
    hook = Mock(return_value=iter([Message("system", "context")]))
    register_hook("context", HookType.GENERATION_PRE, hook)
    llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert hook.call_count == 1 and len(calls[0]) == 2


def test_retry_after_cannot_fit_deadline(monkeypatch):
    response = requests.Response()
    response.status_code = 429
    response.headers["Retry-After"] = "1000"
    error = requests.HTTPError(response=response)
    calls, _ = install_stream(monkeypatch, [[error]])
    sleep = Mock(return_value=False)
    monkeypatch.setattr(recovery, "backoff_wait", sleep)
    with pytest.raises(requests.HTTPError):
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert len(calls) == 1
    sleep.assert_not_called()


def test_recovery_notification_error_propagates(monkeypatch):
    calls, _ = install_stream(monkeypatch, [[httpx.ReadError("provider")]])

    def callback(notice):
        raise requests.ConnectionError("reset failed")

    with (
        recovery.recovery_notifications(callback),
        pytest.raises(requests.ConnectionError, match="reset failed"),
    ):
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert len(calls) == 1 and not recovery.recovery_active()


def test_nonstreaming_transport_retry_and_active_budget(monkeypatch):
    budgets = []

    def complete(*args, **kwargs):
        budgets.append(recovery.get_recovery_budget())
        if len(budgets) == 1:
            raise httpx.ReadTimeout("timeout")
        return "ok", {"model": MODEL}

    monkeypatch.setattr(llm, "_chat_complete", complete)
    result = llm.reply([Message("user", "hi")], MODEL)
    assert result.content == "ok"
    assert budgets[0] is not None
    assert budgets[0] is budgets[1] and budgets[0].attempts == 2


@pytest.mark.parametrize("entrypoint", ["reply", "adapter"])
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("body", "expected_sends"),
    [
        pytest.param({"code": "insufficient_quota"}, 1, id="quota-code"),
        pytest.param({"type": "insufficient_quota"}, 1, id="quota-type"),
        pytest.param(
            {"error": {"code": "insufficient_quota"}}, 1, id="nested-quota-code"
        ),
        pytest.param(
            {"error": {"type": "insufficient_quota"}}, 1, id="nested-quota-type"
        ),
        pytest.param({"code": "rate_limit_exceeded"}, 3, id="rate-limit"),
        pytest.param("rate limit without a structured body", 3, id="unstructured"),
    ],
)
def test_openai_429_retries_only_transient_errors(
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    stream: bool,
    body: dict[str, object] | str,
    expected_sends: int,
) -> None:
    from openai import OpenAI, RateLimitError

    from gptme.llm import llm_openai

    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(429, json={"error": body})

    monkeypatch.setattr(llm_openai, "get_max_retries", lambda: 3)
    monkeypatch.setattr(llm_openai, "backoff_wait", lambda *args, **kwargs: False)
    messages = [Message("user", "hi")]
    transport = httpx2.MockTransport(respond)
    with OpenAI(
        api_key="offline",
        base_url="https://offline.invalid/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=transport),
    ) as client:
        monkeypatch.setitem(llm_openai.clients, "openai", client)
        with pytest.raises(RateLimitError) as caught:
            if entrypoint == "reply":
                llm.reply(messages, MODEL, stream=stream)
            elif stream:
                list(llm_openai.stream(messages, MODEL, None))
            else:
                llm_openai.chat(messages, MODEL, None)

    assert caught.value.body == body
    assert len(sent) == expected_sends


@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 409, 429, 500, 503])
@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_sdk_status_classification(status, sdk):
    import importlib

    module = importlib.import_module(sdk)
    transport = importlib.import_module("httpx2" if sdk == "anthropic" else "httpx")
    response = transport.Response(
        status, request=transport.Request("POST", "https://offline.invalid")
    )
    error = module.APIStatusError("fixture", response=response, body=None)
    llm.mark_llm_reply_origin(error)
    assert recovery.is_transient_provider_error(error) == (
        status in (408, 409, 429) or status >= 500
    )


@pytest.mark.parametrize(
    ("code", "transient"),
    [
        ("server_error", True),
        ("rate_limit_exceeded", True),
        ("invalid_api_key", False),
        ("invalid_request_error", False),
        ("context_length_exceeded", False),
        ("insufficient_quota", False),
        ("unknown", False),
    ],
)
def test_responses_failed_classification(code, transient):
    from gptme.llm.openai_responses import ResponsesStreamError

    error = ResponsesStreamError("response.failed", code, "fixture")
    llm.mark_llm_reply_origin(error)
    assert recovery.is_transient_provider_error(error) == transient


@pytest.mark.parametrize("transport_name", ["httpx", "httpx2"])
@pytest.mark.parametrize(
    ("error_name", "transient"),
    [
        ("ReadError", True),
        ("ReadTimeout", True),
        ("RemoteProtocolError", True),
        ("LocalProtocolError", False),
        ("UnsupportedProtocol", False),
    ],
)
def test_transport_classification(transport_name, error_name, transient):
    import importlib

    transport = importlib.import_module(transport_name)
    error = getattr(transport, error_name)("fixture")
    llm.mark_llm_reply_origin(error)
    assert recovery.is_transient_provider_error(error) == transient


def test_chunk_hooks_with_external_effects_prevent_replay(monkeypatch):
    calls, _ = install_stream(monkeypatch, [["spoken aloud\n", httpx.ReadError("cut")]])
    spoken = []

    def speak(*args, **kwargs):
        spoken.append(kwargs["chunk"])
        return iter([])

    register_hook("speech", HookType.GENERATION_CHUNK, speak)
    with pytest.raises(httpx.ReadError):
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert len(calls) == 1 and spoken == ["spoken aloud\n"]


@pytest.mark.parametrize("text", ["\n", "\n\n", " \n", "\t\n"])
@pytest.mark.parametrize("with_hook", [False, True])
def test_whitespace_terminal_preserves_hook_replay_boundary(
    monkeypatch: pytest.MonkeyPatch, text: str, with_hook: bool
) -> None:
    calls, closed = install_stream(monkeypatch, [[text], ["complete"]])
    spoken: list[str] = []

    def speak(*args, **kwargs):
        spoken.append(kwargs["chunk"])
        return iter([])

    if with_hook:
        register_hook("speech", HookType.GENERATION_CHUNK, speak)
    notices: list[recovery.RetryNotice] = []
    with recovery.recovery_notifications(notices.append):
        if with_hook:
            with pytest.raises(llm.EmptyStreamError) as caught:
                llm.reply([Message("user", "hi")], MODEL, stream=True)
            assert llm.is_llm_reply_error(caught.value)
            assert not recovery.is_transient_provider_error(caught.value)
        else:
            result = llm.reply([Message("user", "hi")], MODEL, stream=True)
            assert result.content == "complete"
    assert len(calls) == len(closed) == (1 if with_hook else 2)
    assert len(notices) == (0 if with_hook else 1)
    assert "".join(spoken) == (text if with_hook else "")


def test_backoff_abort_stops_replay(monkeypatch):
    error = httpx.ReadError("cut")
    calls, _ = install_stream(monkeypatch, [[error]])
    monkeypatch.setattr(recovery, "backoff_wait", lambda *args: True)
    with pytest.raises(httpx.ReadError) as caught:
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert caught.value is error and len(calls) == 1


def test_generation_gate_blocks_retry_after_stop(monkeypatch):
    """A Stop during the retry backoff must not start another request.

    ``reply()`` checks the gate once before the first attempt; the replay loop
    must check it again before each retry, otherwise Stop that lands during the
    backoff still spends a provider request.
    """
    error = httpx.ReadError("cut")
    calls, _ = install_stream(monkeypatch, [[error], ["retried"]])
    stopped: list[bool] = []

    class _Stopped(BaseException):
        pass

    def gate() -> None:
        if stopped:
            raise _Stopped

    def wait(delay, generation=None, abort=None):
        stopped.append(True)  # Stop arrives while the backoff wait runs
        return False

    monkeypatch.setattr(recovery, "backoff_wait", wait)
    with recovery.generation_gate(gate), pytest.raises(_Stopped):
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert len(calls) == 1


def test_generation_gate_aborted_keeps_keyboard_interrupt():
    """Ctrl+C inside the gate must reach the CLI, not read as an ACP Stop.

    The abort predicate is polled from the retry wait; folding
    ``KeyboardInterrupt`` into "aborted" would re-raise the provider error
    instead and leave the queued prompt uncleared.
    """

    def gate() -> None:
        raise KeyboardInterrupt

    with recovery.generation_gate(gate), pytest.raises(KeyboardInterrupt):
        recovery.generation_gate_aborted()


def test_generation_gate_aborted_reports_base_exception_stop():
    class _Stopped(BaseException):
        pass

    def gate() -> None:
        raise _Stopped

    with recovery.generation_gate(gate):
        assert recovery.generation_gate_aborted() is True


def test_reset_callback_consumes_deadline(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: now[0])
    calls, _ = install_stream(monkeypatch, [[httpx.ReadError("cut")]])
    wait = Mock(return_value=False)
    monkeypatch.setattr(recovery, "backoff_wait", wait)

    def reset(notice):
        now[0] += 601

    with recovery.recovery_notifications(reset), pytest.raises(httpx.ReadError):
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert len(calls) == 1
    wait.assert_not_called()


def test_subagent_deadline_prevents_retry_after_retry_after(monkeypatch):
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    response = requests.Response()
    response.status_code = 429
    response.headers["Retry-After"] = "60"
    error = requests.HTTPError(response=response)
    calls, _ = install_stream(monkeypatch, [[error]])
    wait = Mock(return_value=False)
    monkeypatch.setattr(recovery, "backoff_wait", wait)
    max_time = 0.1

    def subagent_request():
        set_subagent_request_deadline(time.time() + max_time)
        try:
            return llm.reply([Message("user", "hi")], MODEL, stream=True)
        finally:
            set_subagent_request_deadline(None)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as executor:
        worker = executor.submit(subagent_request)
        with pytest.raises(requests.HTTPError):
            worker.result(timeout=1.0)

    assert worker.done()
    assert len(calls) == 1
    wait.assert_not_called()
    assert time.monotonic() - started < 1.0


def test_anthropic_asymmetric_timeout_inside_recovery_scope(monkeypatch):
    import httpx2
    from anthropic import Anthropic

    import gptme.llm.llm_anthropic as llm_anthropic
    from gptme.llm.subagent_deadline import set_subagent_request_deadline

    requests_seen = []

    def serve(request: httpx2.Request) -> httpx2.Response:
        requests_seen.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "msg_timeout",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "offline response"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        )

    timeout = httpx2.Timeout(connect=2.0, read=60.0, write=5.0, pool=12.0)
    with httpx2.Client(transport=httpx2.MockTransport(serve)) as http_client:
        client = Anthropic(
            api_key="offline-test-key",
            http_client=http_client,
            max_retries=0,
            timeout=timeout,
        )
        monkeypatch.setattr(llm_anthropic, "_anthropic", client)
        set_subagent_request_deadline(time.time() + 30.0)
        try:
            with recovery.recovery_scope():
                answer, _ = llm_anthropic.chat(
                    [Message("system", "sys"), Message("user", "hello")],
                    model="claude-sonnet-4-6",
                    tools=None,
                )
        finally:
            set_subagent_request_deadline(None)

    assert answer == "offline response"
    assert len(requests_seen) == 1


def test_actual_sends_share_budget_even_with_fallback(monkeypatch):
    requests_sent = []

    def generate():
        for _ in range(4):
            recovery.reserve_recovery_request()
            requests_sent.append(1)

    with pytest.raises(recovery.RecoveryBudgetExceeded, match="request budget"):
        recovery.recover_generation(generate)
    assert len(requests_sent) == 3 and not recovery.recovery_active()


def test_send_deadline_and_remaining(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: now[0])

    def generate():
        assert recovery.recovery_remaining_seconds() == 600
        now[0] += 601
        assert recovery.recovery_remaining_seconds() == 0
        recovery.reserve_recovery_request()

    with pytest.raises(recovery.RecoveryBudgetExceeded, match="deadline"):
        recovery.recover_generation(generate)
    assert recovery.recovery_remaining_seconds() is None
    recovery.reserve_recovery_request()  # no-op outside generation scope


def test_independent_scope_deadline_capped_by_enclosing_request(monkeypatch):
    """An auxiliary reply must not outlive the main request's deadline."""
    now = 1000.0
    monkeypatch.setattr(recovery.time, "monotonic", lambda: now)

    with recovery.recovery_scope() as main:
        main.deadline = now + 5
        with recovery.independent_recovery_scope():
            assert recovery.get_recovery_budget() is None
            with recovery.recovery_scope() as aux:
                assert aux is not main
                assert aux.deadline == main.deadline
                assert recovery.recovery_remaining_seconds() == 5
            # The cap is dropped again once the independent scope exits.
        assert recovery.get_recovery_budget() is main

    # Outside any request the auxiliary scope keeps its full default allowance.
    with recovery.independent_recovery_scope(), recovery.recovery_scope() as solo:
        assert solo.deadline == now + recovery.DEFAULT_RECOVERY_SECONDS
    with recovery.recovery_scope() as later:
        assert later.deadline == now + recovery.DEFAULT_RECOVERY_SECONDS


def test_independent_scope_does_not_report_retries_to_the_main_consumer():
    """A hook's own failed request must not show up as "the reply failed"."""
    notices: list[recovery.RetryNotice] = []
    error = ConnectionError("transient")
    with recovery.recovery_notifications(notices.append, adapter_retries=True):
        with recovery.independent_recovery_scope():
            assert recovery._notification.get() is None
            recovery.notify_retry(1, 3, error, 0.0)
        assert notices == []
        recovery.notify_retry(1, 3, error, 0.0)
    assert len(notices) == 1


def test_shared_scope_retries_and_does_not_reset_allowance(monkeypatch):
    calls = []

    def generate():
        recovery.reserve_recovery_request()
        calls.append(1)
        if len(calls) == 1:
            error = httpx.ReadError("transient")
            llm.mark_llm_reply_origin(error)
            raise error
        return "ok"

    with recovery.recovery_scope() as budget:
        with recovery.recovery_scope() as nested:
            assert budget is nested
        assert recovery.recover_generation(generate) == "ok"
        assert budget.requests == 2 and budget.attempts == 2
        assert recovery.recover_generation(generate) == "ok"
        assert budget.requests == 3
        with pytest.raises(recovery.RecoveryBudgetExceeded):
            recovery.recover_generation(generate)
        assert len(calls) == 3
    assert not recovery.recovery_active()


@pytest.mark.parametrize(
    ("limit", "expected"), [("1", 1), ("2", 2), ("100", 3), ("0", 3), ("bad", 3)]
)
def test_legacy_test_ceiling_never_increases_policy(monkeypatch, limit, expected):
    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", limit)
    with recovery.recovery_scope() as budget:
        assert budget.max_attempts == expected


def test_recovery_disabled_keeps_budget_and_restores_replay(monkeypatch):
    error = httpx.ReadError("non-resettable preview")
    calls, _ = install_stream(monkeypatch, [["partial\n", error], ["ok"]])
    with recovery.recovery_disabled(), pytest.raises(httpx.ReadError) as caught:
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert caught.value is error and len(calls) == 1
    assert llm.reply([Message("user", "hi")], MODEL, stream=True).content == "ok"
    assert len(calls) == 2


def test_untagged_recovery_budget_error_is_not_failed_reply():
    error = recovery.RecoveryBudgetExceeded("consumer error")
    assert not llm.is_llm_reply_error(error)
    llm.mark_llm_reply_origin(error)
    assert llm.is_llm_reply_error(error)
    assert not recovery.is_transient_provider_error(error)


def test_expired_subagent_deadline_reraises_original_error(monkeypatch):
    error = httpx.ReadError("transient")
    llm.mark_llm_reply_origin(error)

    def expired():
        raise TimeoutError("Subagent deadline expired before LLM request")

    monkeypatch.setattr(recovery, "remaining_subagent_timeout", expired)

    def generate():
        recovery.reserve_recovery_request()
        raise error

    with recovery.recovery_scope(), pytest.raises(httpx.ReadError) as caught:
        recovery.recover_generation(generate)
    assert caught.value is error


@pytest.mark.parametrize(
    ("configured", "allowance"),
    [("600", 1.0), ("300", 1.0), ("bad", 1.0), ("1800", 1800.0), ("inf", 2_000_000.0)],
)
def test_long_api_timeout_is_not_capped_by_the_recovery_deadline(
    monkeypatch, configured, allowance
):
    """A request that starts in time may run for the whole LLM_API_TIMEOUT."""
    now = [100.0]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: now[0])
    monkeypatch.setitem(get_config().env_overrides, "LLM_API_TIMEOUT", configured)
    with recovery.recovery_scope():
        now[0] += 599
        recovery.reserve_recovery_request()
        assert recovery.recovery_remaining_seconds() == allowance
        # An auxiliary reply still has to end within the main deadline.
        with recovery.independent_recovery_scope(), recovery.recovery_scope():
            assert recovery.recovery_remaining_seconds() == 1.0
        # The longer timeout must not admit another request after the deadline.
        now[0] += 2
        with pytest.raises(recovery.RecoveryBudgetExceeded, match="deadline"):
            recovery.reserve_recovery_request()


def test_subagent_cancel_ends_the_replay_backoff(monkeypatch):
    """A cancelled worker must not sleep out a long Retry-After."""
    from gptme.llm.request_cancel import (
        RequestAborted,
        abort_thread,
        bind_thread_request_cancel,
        release_thread_request_cancel,
    )
    from gptme.llm.retry_abort import backoff_wait

    monkeypatch.setattr(recovery, "backoff_wait", backoff_wait)
    monkeypatch.setattr(recovery, "retry_delay_for_error", lambda *a: 30.0)
    calls, _ = install_stream(monkeypatch, [[requests.ConnectionError("cut")]] * 2)
    waiting = threading.Event()
    caught: list[BaseException] = []

    def run():
        bind_thread_request_cancel()
        try:
            with recovery.recovery_notifications(lambda notice: waiting.set()):
                llm.reply([Message("user", "hi")], MODEL, stream=True)
        except BaseException as error:
            caught.append(error)
        finally:
            release_thread_request_cancel()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    assert waiting.wait(10)
    abort_thread(worker)
    worker.join(10)
    assert not worker.is_alive()
    assert [type(error) for error in caught] == [RequestAborted]
    assert len(calls) == 1


@pytest.mark.parametrize("raw", ["inf", "1e12"])
def test_huge_api_timeout_is_accepted_by_a_socket(raw):
    """`inf` is documented as "no timeout", but a socket refuses it."""
    from gptme.llm.constants import parse_api_timeout

    ours, theirs = socket.socketpair()
    with ours, theirs:
        ours.settimeout(parse_api_timeout(raw, None))
        theirs.send(b"x")
        assert ours.recv(1) == b"x"


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    "guard",
    ["last-attempt", "last-request", "strict-budget", "permanent", "replay-disabled"],
)
@pytest.mark.parametrize("cancel", [False, True], ids=["provider-error", "cancelled"])
def test_inflight_cancel_wins_over_retry_eligibility(
    monkeypatch: pytest.MonkeyPatch, stream: bool, guard: str, cancel: bool
) -> None:
    """reply() must surface cancellation even when the error cannot be retried."""
    from gptme.llm import request_cancel, request_limits

    if guard == "last-attempt":
        monkeypatch.setattr(recovery, "get_max_retries", lambda: 1)
    error = (
        ValueError("not transient") if guard == "permanent" else httpx.ReadError("cut")
    )
    calls: list[int] = []
    notices: list[recovery.RetryNotice] = []
    wait = Mock(return_value=False)
    monkeypatch.setattr(recovery, "backoff_wait", wait)

    def generate(*args: Any, **kwargs: Any) -> NoReturn:
        calls.append(1)
        # Actual adapters reserve each send, including fallback sends sharing
        # one generation attempt. Exhaust that ceiling inside the request.
        for _ in range(3 if guard == "last-request" else 1):
            recovery.reserve_recovery_request()
        if guard == "strict-budget":
            client = Mock(base_url="https://openrouter.ai/api/v1", max_retries=0)
            client._client.follow_redirects = False
            for _ in range(2):
                request_limits.reserve_request(client, "openrouter", {})
        if cancel:
            request_cancel.abort_thread(threading.current_thread())
        raise error

    def generate_stream() -> Generator[str, None, None]:
        generate()
        yield ""  # The failure happens while consuming the provider stream.

    monkeypatch.setattr(llm, "_chat_complete", generate)
    monkeypatch.setattr(
        llm,
        "_stream",
        lambda *a, **kw: llm._StreamWithMetadata(generate_stream(), MODEL),
    )
    request_cancel.bind_thread_request_cancel()
    try:
        with (
            recovery.recovery_scope(),
            recovery.recovery_notifications(notices.append),
            request_limits.request_limits("openrouter/test", 1024, 2)
            if guard == "strict-budget"
            else nullcontext(),
            recovery.recovery_disabled()
            if guard == "replay-disabled"
            else nullcontext(),
        ):
            expected = request_cancel.RequestAborted if cancel else type(error)
            with pytest.raises(expected) as caught:
                llm.reply([Message("user", "hi")], MODEL, stream=stream)
            if not cancel:
                assert caught.value is error
    finally:
        request_cancel.release_thread_request_cancel()
    assert calls == [1] and notices == []
    wait.assert_not_called()
    assert not recovery.recovery_active()


def test_subagent_cancel_during_the_request_is_not_reported_as_a_retry(monkeypatch):
    """The cancel cuts the connection; that error is not the provider's."""
    from gptme.llm import request_cancel

    monkeypatch.setattr(request_cancel, "request_aborted", lambda: True)
    calls, _ = install_stream(monkeypatch, [[requests.ConnectionError("cut")]] * 2)
    notices: list[recovery.RetryNotice] = []
    with (
        recovery.recovery_notifications(notices.append),
        pytest.raises(request_cancel.RequestAborted),
    ):
        llm.reply([Message("user", "hi")], MODEL, stream=True)
    assert len(calls) == 1 and notices == []
