"""OpenRouter's "Provider returned error" is shown with what the host behind it said."""

import json

import httpx2
import openai
import pytest

from gptme.llm import mark_llm_reply_origin
from gptme.llm.credential_errors import describe_provider_failure
from gptme.llm.recovery import is_transient_provider_error

BEDROCK = '{"message":"A conversation must end with a user message."}'


def _error(
    metadata: object,
    status: int = 400,
    message: str = "Provider returned error",
    base_url: str = "https://openrouter.ai/api/v1",
) -> openai.APIStatusError:
    body = {"error": {"message": message, "code": status, "metadata": metadata}}
    transport = httpx2.MockTransport(lambda _: httpx2.Response(status, json=body))
    client = openai.OpenAI(
        api_key="sk-test",
        base_url=base_url,
        max_retries=0,
        http_client=httpx2.Client(transport=transport),
    )
    with pytest.raises(openai.APIStatusError) as exc:
        client.chat.completions.create(model="m", messages=[])
    return exc.value


def _shown(error: BaseException) -> str:
    mark_llm_reply_origin(error)  # what ``reply()`` does with every failure
    mark_llm_reply_origin(error)  # a wrapper may do it again
    return describe_provider_failure(error)


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (BEDROCK, "A conversation must end with a user message."),
        ({"message": "too many images"}, "too many images"),
        ("m is temporarily rate-limited upstream", "m is temporarily rate-limited"),
        ('{"code": 17}', '{"code": 17}'),
    ],
)
def test_the_hosts_reason_is_shown_once(raw: object, reason: str) -> None:
    shown = _shown(_error({"raw": raw, "provider_name": "Amazon Bedrock"}))
    assert shown.startswith("Error code: 400 - Provider returned error (")
    assert shown.count(f"Amazon Bedrock: {reason}") == 1


def test_an_error_inside_a_stream() -> None:
    """Sent with HTTP 200, so the SDK's error has no status."""
    error = openai.APIError(
        "Provider returned error",
        request=httpx2.Request("POST", "https://openrouter.ai/api/v1"),
        body={
            "message": "Provider returned error",
            "metadata": {"raw": "overheated", "provider_name": "Together"},
        },
    )
    assert _shown(error) == "Provider returned error (Together: overheated)"


@pytest.mark.parametrize(
    "metadata",
    [None, "text", {}, {"raw": ""}, {"raw": "<html>502</html>"}, {"raw": None}],
)
def test_nothing_to_add(metadata: object) -> None:
    assert _shown(_error(metadata)) == "Error code: 400 - Provider returned error"


def test_a_long_reason_is_cut() -> None:
    shown = _shown(_error({"raw": "x" * 5000}))
    assert len(shown) < 500


@pytest.mark.parametrize("container", ["list", "dict"])
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_deep_metadata_keeps_the_provider_error(
    container: str, encoded: bool, stream: bool
) -> None:
    raw: object = {"message": "host failed"}
    for _ in range(600):
        raw = [raw] if container == "list" else {"detail": raw}
    metadata = {"raw": json.dumps(raw) if encoded else raw, "provider_name": "Host"}
    if stream:
        error = openai.APIError(
            "Provider returned error",
            request=httpx2.Request("POST", "https://openrouter.ai/api/v1"),
            body={"message": "Provider returned error", "metadata": metadata},
        )
    else:
        error = _error(metadata, status=500)
    shown = _shown(error)
    assert "Provider returned error" in shown
    assert len(shown) < 500
    # A bare APIError in a stream has no retryable HTTP status.
    assert is_transient_provider_error(error) is (not stream)


@pytest.mark.parametrize("container", ["list", "dict"])
def test_deep_body_keeps_the_bare_status_error(container: str) -> None:
    body: object = {"message": "host failed"}
    for _ in range(600):
        body = [body] if container == "list" else {"detail": body}
    error = openai.APIStatusError(
        "Error code: 500",
        response=httpx2.Response(
            500, request=httpx2.Request("POST", "https://openrouter.ai/api/v1")
        ),
        body=body,
    )
    assert _shown(error) == "Error code: 500"
    assert is_transient_provider_error(error)


def test_local_metadata_does_not_disable_out_of_memory_advice() -> None:
    error = _error(
        {"raw": "llama runner process has terminated: signal: killed"},
        status=500,
        base_url="http://127.0.0.1:11434/v1",
    )
    assert "not enough memory for this model" in _shown(error)
    assert not is_transient_provider_error(error)


@pytest.mark.parametrize("serialized", [False, True])
def test_metadata_without_a_top_level_message_is_shown(serialized: bool) -> None:
    body = {"error": {"metadata": {"raw": "host failed", "provider_name": "Host"}}}
    error = openai.APIStatusError(
        f"Error code: 400 - {body}" if serialized else "Error code: 400",
        response=httpx2.Response(
            400, request=httpx2.Request("POST", "https://openrouter.ai/api/v1")
        ),
        body=body,
    )
    assert _shown(error) in {
        "Error code: 400 - Host: host failed",
        "Error code: 400 (Host: host failed)",
    }


@pytest.mark.parametrize(
    "raw",
    [
        "<html>502 Bad Gateway</html>",
        '"<html>502 Bad Gateway</html>"',
        '{"message": "<html>502 Bad Gateway</html>"}',
    ],
)
def test_html_is_ignored_even_inside_json(raw: str) -> None:
    assert _shown(_error({"raw": raw})) == "Error code: 400 - Provider returned error"


@pytest.mark.parametrize(
    "proxy_url",
    [
        "https://proxy.example/v1",
        "https://proxy.example/v1/",
        "https://proxy.example/v1/messages",
        "http://127.0.0.1:9991/gateway/messages/",
    ],
)
def test_a_proxied_host_out_of_memory_is_retried(
    monkeypatch: pytest.MonkeyPatch, proxy_url: str
) -> None:
    from gptme.config import Config, UserConfig, set_config
    from gptme.llm import llm_openai
    from gptme.llm.recovery import is_deterministic_request_error

    monkeypatch.setenv("LLM_PROXY_URL", proxy_url)
    monkeypatch.setenv("LLM_PROXY_API_KEY", "sk-test")
    monkeypatch.setattr(llm_openai, "clients", {})
    config = Config(user=UserConfig())
    set_config(config)
    llm_openai.init("openrouter", config)
    # Use init's actual /messages normalization, then let the SDK build the
    # request and error just as it does for a failed proxied completion.
    raw = "llama runner process has terminated: signal: killed"
    error = _error(
        {"raw": raw, "provider_name": "Host"},
        status=500,
        base_url=str(llm_openai.clients["openrouter"].base_url),
    )
    assert raw in _shown(error)
    assert "not enough memory for this model" not in describe_provider_failure(error)
    assert not is_deterministic_request_error(error)
    assert is_transient_provider_error(error)

    # A separate local endpoint must retain its advice even on the same origin.
    local = _error(
        {"raw": raw},
        status=500,
        base_url=str(httpx2.URL(proxy_url).copy_with(path="/local")),
    )
    assert "not enough memory for this model" in _shown(local)
    assert not is_transient_provider_error(local)


@pytest.mark.parametrize("serialized", [False, True])
def test_upstream_diagnostics_redact_the_sent_key(serialized: bool) -> None:
    from types import SimpleNamespace

    from gptme.llm.sent_keys import capture_sent_keys, record_sent_key

    key = "sk-synthetic-upstream-key-for-test"
    with capture_sent_keys():
        record_sent_key(SimpleNamespace(api_key=key))
        error = _error({"raw": f"Invalid API key {key}"}, status=400)
        if serialized:
            error.message = f"Error code: 400 - {error.body}"
            error.args = (error.message,)
        shown = _shown(error)
        assert key not in shown
        assert "Invalid API key [REDACTED]" in shown
        if not serialized:
            assert key not in str(error)


def test_a_key_cut_at_the_limit_is_redacted_wherever_the_cut_falls() -> None:
    """The text is cut at 400 characters; one length alone can miss the match."""
    from types import SimpleNamespace

    from gptme.llm.sent_keys import capture_sent_keys, record_sent_key

    key = "sk-synthetic-upstream-key-for-test"
    with capture_sent_keys():
        record_sent_key(SimpleNamespace(api_key=key))
        for visible in range(1, len(key) - 1):  # a longer tail is not cut at all
            filler = "x" * (399 - visible)
            error = _error({"raw": f"{filler}{key}"}, status=400)
            # An SDK that puts the whole body into its message.
            error.message = f"Error code: 400 - {error.body}"
            error.args = (error.message,)
            shown = _shown(error)
            assert f"{key[:visible]}…" not in shown, visible
            assert "[REDACTED]…" in shown, visible


def test_a_repeated_diagnostic_is_not_added_again() -> None:
    from types import SimpleNamespace

    from gptme.llm.recovery import restore_provider_reason
    from gptme.llm.sent_keys import capture_sent_keys, record_sent_key

    key = "sk-synthetic-upstream-key-for-test"
    with capture_sent_keys():
        record_sent_key(SimpleNamespace(api_key=key))
        error = _error({"raw": f"Invalid API key {key}"}, status=400)
        text = "Provider returned error (Invalid API key [REDACTED])"
        error.args = (text,)
        error.message = text
        restore_provider_reason(error)
        assert str(error) == text


def test_control_characters_from_the_host_are_not_shown() -> None:
    from gptme.llm.recovery import _reason_in_body

    assert _reason_in_body("bad \x1b[31mred\x07 end") == "bad [31mred end"
    shown = _shown(_error({"raw": "oops \x1b]0;title\x07 done", "provider_name": "H"}))
    assert "\x1b" not in shown
    assert "\x07" not in shown
    assert "H: oops" in shown


@pytest.mark.parametrize(
    "base_url",
    ["https://openrouter.ai/api/v1", "https://auth.gptme.ai/functions/v1/messages"],
)
def test_a_remote_host_out_of_memory_is_retried(base_url: str) -> None:
    """It is not the user's own model server, so not for them to fix."""
    raw = "llama runner process has terminated: signal: killed"
    error = _error({"raw": raw, "provider_name": "Host"}, status=500, base_url=base_url)
    assert raw in _shown(error)
    assert is_transient_provider_error(error)


def test_the_host_name_is_cleaned_and_cut_like_its_reason() -> None:
    name = "H\x1b]0;title\x07" + "x" * 1000
    shown = _shown(_error({"raw": "oops", "provider_name": name}))
    assert "\x1b" not in shown
    assert "\x07" not in shown
    assert len(shown) < 1000


def test_the_hosts_words_do_not_decide_a_retry() -> None:
    """A stream error without a code: only OpenRouter's own words count."""
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1")

    def stream_error(raw: str) -> openai.APIError:
        return openai.APIError(
            "Provider returned error",
            request=request,
            body={
                "message": "Provider returned error",
                "metadata": {"raw": raw, "provider_name": "Host"},
            },
        )

    refused = stream_error("Internal validation failed: tool schema rejected")
    assert "Internal validation" in _shown(refused)
    assert not is_transient_provider_error(refused)

    # Words in the error's own message still count, as before.
    overloaded = openai.APIError(
        "Provider returned error: overloaded",
        request=request,
        body={"message": "Provider returned error: overloaded"},
    )
    _shown(overloaded)
    assert is_transient_provider_error(overloaded)
