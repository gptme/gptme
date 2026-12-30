"""Tests for the shared LLM retry policy.

Regression tests for https://github.com/gptme/gptme/issues/3668:
provider SDKs retried on their own on top of gptme's retry loop (so one 429
became sdk_retries * max_retries requests), and the backoff window was too
short to outlast a brief upstream rate-limit.
"""

import json
from email.utils import format_datetime
from types import SimpleNamespace

import httpx
import httpx2
import pytest

from gptme.llm.retry_policy import (
    DEFAULT_BASE_DELAY,
    DEFAULT_MAX_RETRIES,
    MAX_RETRY_DELAY,
    SDK_MAX_RETRIES,
    get_max_retries,
    limit_attempts,
    outlasts_retries,
    retry_delay,
    retry_delay_for_error,
)


def test_backoff_is_exponential_then_capped():
    assert retry_delay(0) == DEFAULT_BASE_DELAY
    assert retry_delay(1) == 2 * DEFAULT_BASE_DELAY
    assert retry_delay(2) == 4 * DEFAULT_BASE_DELAY
    # Without a cap, attempt 10 would sleep for over 17 minutes
    assert retry_delay(10) == MAX_RETRY_DELAY


def _status_error_with_retry_after(value: str | None):
    from openai import RateLimitError

    headers = {"Retry-After": value} if value is not None else {}
    response = httpx2.Response(
        429,
        headers=headers,
        request=httpx2.Request("POST", "https://example.test/v1/chat/completions"),
    )
    return RateLimitError("rate limited", response=response, body=None)


def test_retry_after_seconds_overrides_shorter_exponential_delay():
    error = _status_error_with_retry_after("17")
    assert retry_delay_for_error(error, attempt=0) == 17


def test_retry_after_does_not_shorten_exponential_delay():
    error = _status_error_with_retry_after("1")
    assert retry_delay_for_error(error, attempt=5) == 32


def test_retry_after_http_date_is_honored(monkeypatch):
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 9, 10, 6, 0, tzinfo=timezone.utc)
    error = _status_error_with_retry_after(format_datetime(now + timedelta(seconds=23)))
    monkeypatch.setattr("gptme.llm.retry_policy._utcnow", lambda: now)
    assert retry_delay_for_error(error, attempt=0) == 23


@pytest.mark.parametrize("value", [None, "", "not-a-delay", "-4"])
def test_missing_or_invalid_retry_after_falls_back_to_exponential(value):
    error = _status_error_with_retry_after(value)
    assert retry_delay_for_error(error, attempt=2) == 4


def test_retry_after_is_capped_to_the_per_attempt_limit():
    error = _status_error_with_retry_after("600")
    assert retry_delay_for_error(error, attempt=0) == MAX_RETRY_DELAY


def test_default_retry_window_is_about_five_minutes():
    """A <1min upstream blip must not kill a long autonomous session."""
    total = sum(retry_delay(a) for a in range(DEFAULT_MAX_RETRIES - 1))
    assert 280 <= total <= 360, f"retry window is {total}s, expected ~5min"


def test_sdk_retries_are_disabled():
    """gptme owns retries; SDK-level retries would multiply the attempts."""
    assert SDK_MAX_RETRIES == 0


def test_max_retries_env_override(monkeypatch):
    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "3")
    assert get_max_retries() == 3


@pytest.mark.parametrize("value", ["not-a-number", "0", "-1"])
def test_invalid_max_retries_falls_back_to_default(monkeypatch, value):
    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", value)
    assert get_max_retries() == DEFAULT_MAX_RETRIES


def test_openai_lazy_client_materializes_with_sdk_retries_disabled(monkeypatch):
    """The production lazy-client path must disable retries before construction."""
    from gptme.config import Config
    from gptme.llm import llm_openai

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delitem(llm_openai.clients, "openai", raising=False)
    llm_openai.init("openai", Config())

    client = llm_openai.get_client("openai")
    assert isinstance(client, llm_openai._LazyClient)
    assert client._kwargs["max_retries"] == SDK_MAX_RETRIES
    assert client._materialize().max_retries == SDK_MAX_RETRIES


def test_openai_client_ignores_shell_openai_base_url(monkeypatch):
    """OPENAI_BASE_URL is for local/ only; openai/ must not send its key there (#5179)."""
    from gptme.config import Config
    from gptme.llm import llm_openai

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.delenv("LLM_PROXY_URL", raising=False)
    monkeypatch.delitem(llm_openai.clients, "openai", raising=False)
    llm_openai.init("openai", Config())

    client = llm_openai.get_client("openai")
    assert isinstance(client, llm_openai._LazyClient)
    assert (
        str(client._materialize().base_url).rstrip("/") == "https://api.openai.com/v1"
    )


@pytest.mark.parametrize(
    ("provider", "env_var", "extra_env"),
    [
        ("openai", "OPENAI_API_KEY", {}),
        ("openrouter", "OPENROUTER_API_KEY", {}),
        ("groq", "GROQ_API_KEY", {}),
        ("deepseek", "DEEPSEEK_API_KEY", {}),
        ("xai", "XAI_API_KEY", {}),
        ("gemini", "GEMINI_API_KEY", {}),
        ("moonshot", "MOONSHOT_API_KEY", {}),
        ("nvidia", "NVIDIA_API_KEY", {}),
        (
            "azure",
            "AZURE_OPENAI_API_KEY",
            {"AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com"},
        ),
        ("local", "OPENAI_API_KEY", {"OPENAI_BASE_URL": "http://localhost:11434/v1"}),
    ],
)
def test_openai_compat_providers_disable_sdk_retries(
    monkeypatch, provider, env_var, extra_env
):
    """Every OpenAI-compatible init path must disable SDK retries, not just openai."""
    from gptme.config import Config
    from gptme.llm import llm_openai

    monkeypatch.setenv(env_var, "test-key")
    for key, value in extra_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delitem(llm_openai.clients, provider, raising=False)
    llm_openai.init(provider, Config())

    client = llm_openai.get_client(provider)
    assert isinstance(client, llm_openai._LazyClient)
    assert client._kwargs["max_retries"] == SDK_MAX_RETRIES


def test_streaming_provider_error_records_whether_output_was_emitted(monkeypatch):

    from gptme.llm import did_llm_reply_emit_visible_output, reply
    from gptme.message import Message

    monkeypatch.setattr("gptme.hooks.trigger_hook", lambda *_a, **_k: iter([]))
    monkeypatch.setattr("gptme.llm.init_llm", lambda *_a, **_k: None)

    class FakeStream:
        def __init__(self, generate):
            self.gen = generate()
            self.metadata = None

        def __iter__(self):
            return self.gen

    def fail_before_output(*_args, **_kwargs):
        def generate():
            raise httpx.HTTPStatusError(
                "maximum context length exceeded",
                request=httpx.Request("POST", "https://example.test"),
                response=httpx.Response(400),
            )
            yield "unreachable"

        return FakeStream(generate)

    monkeypatch.setattr("gptme.llm._stream", fail_before_output)
    with pytest.raises(httpx.HTTPStatusError) as before:
        reply([Message("user", "hi")], "openai/gpt-4", stream=True)
    assert not did_llm_reply_emit_visible_output(before.value)

    def fail_after_output(*_args, **_kwargs):
        def generate():
            yield "visible prefix"
            raise httpx.HTTPStatusError(
                "maximum context length exceeded",
                request=httpx.Request("POST", "https://example.test"),
                response=httpx.Response(400),
            )

        return FakeStream(generate)

    monkeypatch.setattr("gptme.llm._stream", fail_after_output)
    with pytest.raises(httpx.HTTPStatusError) as after:
        reply([Message("user", "hi")], "openai/gpt-4", stream=True)
    assert did_llm_reply_emit_visible_output(after.value)


def test_headless_stream_error_does_not_mark_buffered_output_visible(monkeypatch):

    from gptme.llm import did_llm_reply_emit_visible_output, reply
    from gptme.message import Message

    monkeypatch.setattr("gptme.hooks.trigger_hook", lambda *_a, **_k: iter([]))
    monkeypatch.setattr("gptme.llm.init_llm", lambda *_a, **_k: None)
    monkeypatch.setattr("gptme.llm.is_output_quiet", lambda: True)

    class FakeStream:
        def __init__(self):
            self.gen = self._generate()
            self.metadata = None

        def __iter__(self):
            return self.gen

        @staticmethod
        def _generate():
            yield "buffered prefix"
            raise httpx.HTTPStatusError(
                "maximum context length exceeded",
                request=httpx.Request("POST", "https://example.test"),
                response=httpx.Response(400),
            )

    monkeypatch.setattr("gptme.llm._stream", lambda *_a, **_k: FakeStream())
    with pytest.raises(httpx.HTTPStatusError) as error:
        reply([Message("user", "hi")], "openai/gpt-4", stream=True)

    assert not did_llm_reply_emit_visible_output(error.value)


def test_is_provider_error_requires_reply_origin_tag():
    """Untagged SDK/httpx errors (tools, hooks) do not recover; tagged ones do."""
    from unittest.mock import MagicMock

    from openai import RateLimitError

    from gptme.llm import is_provider_error, mark_llm_reply_origin

    response = MagicMock()
    response.status_code = 429
    sdk_err = RateLimitError("upstream", response=response, body=None)
    assert not is_provider_error(sdk_err)
    mark_llm_reply_origin(sdk_err)
    assert is_provider_error(sdk_err)

    tool_err = httpx.ConnectError("browser failed")
    assert not is_provider_error(tool_err)
    mark_llm_reply_origin(tool_err)
    assert is_provider_error(tool_err)

    bug = ValueError("bug in gptme")
    mark_llm_reply_origin(bug)
    assert not is_provider_error(bug)

    # openai-subscription / grok-subscription talk HTTP via `requests`, not the
    # OpenAI SDK. Tagged requests errors must recover; untagged ones must not
    # (a tool using `requests` is still a tool bug).
    import requests

    tagged_http = requests.HTTPError("Codex API error 429: usage_limit_reached")
    assert not is_provider_error(tagged_http)
    mark_llm_reply_origin(tagged_http)
    assert is_provider_error(tagged_http)

    tagged_timeout = requests.exceptions.Timeout("read timeout")
    mark_llm_reply_origin(tagged_timeout)
    assert is_provider_error(tagged_timeout)


def test_reply_does_not_tag_generation_pre_hook_errors(monkeypatch):
    """httpx from GENERATION_PRE must not look like a recoverable LLM failure."""

    from gptme.llm import is_provider_error, reply
    from gptme.message import Message

    def boom(*_args, **_kwargs):
        raise httpx.ConnectError("hook fetch failed")

    monkeypatch.setattr("gptme.hooks.trigger_hook", boom)

    with pytest.raises(httpx.ConnectError, match="hook fetch failed") as ei:
        reply([Message("user", "hi")], "openai/gpt-4")
    assert not is_provider_error(ei.value)


@pytest.mark.slow
def test_reply_tags_provider_call_errors(monkeypatch):
    """httpx/SDK errors from the provider call after hooks are recoverable."""

    from gptme.llm import is_provider_error, reply
    from gptme.message import Message

    monkeypatch.setattr("gptme.hooks.trigger_hook", lambda *_a, **_k: iter([]))
    monkeypatch.setattr("gptme.llm.init_llm", lambda *_a, **_k: None)

    def fail_complete(*_args, **_kwargs):
        raise httpx.ConnectError("upstream")

    monkeypatch.setattr("gptme.llm._chat_complete", fail_complete)

    with pytest.raises(httpx.ConnectError, match="upstream") as ei:
        reply([Message("user", "hi")], "openai/gpt-4", stream=False)
    assert is_provider_error(ei.value)


def test_is_context_length_error_requires_provider_origin():
    """Only provider-call context overflows qualify for compaction recovery."""
    from unittest.mock import MagicMock

    from openai import BadRequestError

    from gptme.llm import is_context_length_error, mark_llm_reply_origin

    response = MagicMock()
    response.status_code = 400
    overflow = BadRequestError(
        "maximum context length is 200000 tokens",
        response=response,
        body={"error": {"code": "context_length_exceeded"}},
    )
    assert not is_context_length_error(overflow)
    mark_llm_reply_origin(overflow)
    assert is_context_length_error(overflow)

    for message in (
        "max_tokens must be a positive integer",
        "input is too long: maximum field length is 1000 characters",
        "prompt is too long: maximum field length is 1000 characters",
    ):
        unrelated = BadRequestError(
            message,
            response=response,
            body={"error": {"code": "invalid_request_error"}},
        )
        mark_llm_reply_origin(unrelated)
        assert not is_context_length_error(unrelated)

    # Anthropic's own overflow error carries no dedicated code.
    anthropic_overflow = BadRequestError(
        "Error code: 400",
        response=response,
        body={
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "prompt is too long: 208310 tokens > 200000 maximum",
            },
        },
    )
    mark_llm_reply_origin(anthropic_overflow)
    assert is_context_length_error(anthropic_overflow)


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            "request (11214 tokens) exceeds the available context size "
            "(8192 tokens), try increasing it",
            id="llama.cpp",
        ),
        pytest.param(
            "The number of tokens to keep from the initial prompt is greater "
            "than the context length.",
            id="lm-studio",
        ),
        pytest.param(
            "prompt too long; exceeded max context length by 3022 tokens", id="ollama"
        ),
        pytest.param(
            "The decoder prompt (length 9000) is longer than the maximum model "
            "length of 8192.",
            id="vllm",
        ),
        pytest.param(
            "The input (9000 tokens) is longer than the model's context length "
            "(8192 tokens).",
            id="together",
        ),
        pytest.param(
            "Your input exceeds the context window of this model.", id="openai"
        ),
        pytest.param(
            "The input token count (1196265) exceeds the maximum number of "
            "tokens allowed (1048575).",
            id="gemini",
        ),
        pytest.param(
            "This model's maximum prompt length is 131072 but the request "
            "contains 537812 tokens.",
            id="xai",
        ),
        pytest.param(
            "Please reduce the length of the messages or completion.", id="groq"
        ),
        pytest.param("Input is too long for requested model.", id="bedrock"),
        pytest.param(
            "Your request exceeded model token limit: 262144 (requested: 291351)",
            id="kimi",
        ),
        pytest.param("invalid params, context window exceeds limit", id="minimax"),
        pytest.param("Prompt exceeds max length", id="z.ai"),
    ],
)
def test_is_context_length_error_knows_each_servers_wording(message):
    """An unrecognised overflow ends the session instead of being compacted."""
    from unittest.mock import MagicMock

    from openai import BadRequestError

    from gptme.llm import is_context_length_error, mark_llm_reply_origin

    response = MagicMock()
    response.status_code = 400
    overflow = BadRequestError(
        f"Error code: 400 - {message}",
        response=response,
        body={"code": 400, "message": message},
    )
    mark_llm_reply_origin(overflow)
    assert is_context_length_error(overflow)


def test_anthropic_clients_have_sdk_retries_disabled():
    """The Anthropic clients are constructed with SDK retries disabled."""
    import inspect

    from gptme.llm import llm_anthropic

    source = inspect.getsource(llm_anthropic)
    assert "max_retries=SDK_MAX_RETRIES" in source
    assert "max_retries=5" not in source


def test_is_quota_exhausted_reads_requests_response_body():
    """openai-subscription errors carry the body on the response (gptme/gptme#5907)."""
    import requests

    from gptme.llm.retry_policy import is_quota_exhausted

    def http_error(text: str) -> requests.HTTPError:
        resp = requests.Response()
        resp.status_code = 429
        resp._content = text.encode()
        return requests.HTTPError("Codex API error 429", response=resp)

    # Hours-away or unknown reset is permanent quota exhaustion.
    assert is_quota_exhausted(
        http_error(
            '{"error": {"type": "usage_limit_reached", "resets_in_seconds": 3600}}'
        )
    )
    assert is_quota_exhausted(http_error('{"error": {"type": "usage_limit_reached"}}'))
    # Imminent reset within MAX_QUOTA_WAIT is retryable and honored as Retry-After.
    imminent = http_error(
        '{"error": {"type": "usage_limit_reached", "resets_in_seconds": 15}}'
    )
    assert not is_quota_exhausted(imminent)
    assert retry_delay_for_error(imminent, attempt=0) == 15
    assert not is_quota_exhausted(
        http_error(
            '{"error": {"type": "usage_limit_reached", "resets_in_seconds": 300}}'
        )
    )
    assert is_quota_exhausted(
        http_error(
            '{"error": {"type": "usage_limit_reached", "resets_in_seconds": 301}}'
        )
    )
    # Invalid resets_in_seconds (bool, negative, string) stays permanent.
    assert is_quota_exhausted(
        http_error(
            '{"error": {"type": "usage_limit_reached", "resets_in_seconds": true}}'
        )
    )
    assert is_quota_exhausted(
        http_error(
            '{"error": {"type": "usage_limit_reached", "resets_in_seconds": -5}}'
        )
    )
    # Billing exhaustion is always permanent regardless of resets_in_seconds.
    assert is_quota_exhausted(
        http_error('{"error": {"code": "insufficient_quota", "resets_in_seconds": 1}}')
    )
    assert not is_quota_exhausted(
        http_error('{"error": {"type": "rate_limit_exceeded"}}')
    )
    assert not is_quota_exhausted(http_error("usage_limit_reached"))  # not JSON
    # Unhashable fields must not raise while classifying a provider failure.
    assert not is_quota_exhausted(http_error('{"error": {"type": ["x"], "code": {}}}'))


def test_is_quota_exhausted_tolerates_unread_httpx_stream():
    """An unread streamed httpx body raises ResponseNotRead; that is not quota."""
    request = httpx.Request("POST", "https://example.invalid")
    response = httpx.Response(429, request=request, stream=httpx.ByteStream(b"{}"))
    error = httpx.HTTPStatusError("429", request=request, response=response)

    from gptme.llm.retry_policy import is_quota_exhausted

    assert not is_quota_exhausted(error)


@pytest.mark.parametrize(
    ("headers", "retries_left", "outlasts"),
    [
        ({}, 10, False),
        ({"Retry-After": "30"}, 10, False),
        ({"Retry-After": "600"}, 10, False),
        ({"Retry-After": "28800"}, 10, True),  # a daily limit, hours from reset
        ({"Retry-After": "90"}, 1, True),
    ],
)
def test_outlasts_retries(headers, retries_left, outlasts):
    error = SimpleNamespace(response=SimpleNamespace(headers=headers))
    assert outlasts_retries(error, retries_left) is outlasts


def test_limit_attempts_only_lowers(monkeypatch):
    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "3")
    with limit_attempts(2):
        assert get_max_retries() == 2
    with limit_attempts(5):
        assert get_max_retries() == 3
    assert get_max_retries() == 3


@pytest.mark.parametrize(("resets_in", "delays"), [(90, [60, 30]), (250, [])])
def test_subscription_waits_out_a_plan_limit_within_its_retries(
    monkeypatch, resets_in, delays
):
    """90 seconds fit in the 3 retries of 60 seconds each; 250 seconds do not."""
    import requests

    from gptme.llm import llm_openai_subscription as subscription
    from gptme.message import Message

    waited: list[float] = []

    def post(*_args, **_kwargs):
        response = requests.Response()
        response._content_consumed = True
        left = resets_in - sum(waited)
        if left <= 0:
            response.status_code = 200
            response._content = b'data: {"type": "response.done"}\n'
        else:
            error = {"type": "usage_limit_reached", "resets_in_seconds": left}
            response.status_code = 429
            response._content = json.dumps({"error": error}).encode()
        return response

    def wait(delay, *_args):
        waited.append(delay)
        return False

    auth = SimpleNamespace(access_token="test-token", account_id="test-account")
    monkeypatch.delenv("GPTME_SUBSCRIPTION_STREAM_RETRIES", raising=False)
    monkeypatch.setattr(subscription, "get_auth", lambda *_a, **_k: auth)
    monkeypatch.setattr(subscription._http_session, "post", post)
    monkeypatch.setattr(subscription, "backoff_wait", wait)

    def run():
        list(subscription.stream([Message("user", "hello")], "gpt-5.6-sol"))

    if delays:
        run()
    else:
        with pytest.raises(requests.HTTPError, match="usage_limit_reached"):
            run()
    assert waited == delays
