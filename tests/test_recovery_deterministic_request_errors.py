"""Malformed-URL / illegal-header failures are not transient: do not replay them."""

import anthropic
import httpx
import httpx2
import openai
import pytest

from gptme.llm import mark_llm_reply_origin, recovery


def _connection_error(cause: Exception) -> openai.APIConnectionError:
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "https://offline.invalid/v1")
    )
    error.__cause__ = cause
    mark_llm_reply_origin(error)
    return error


@pytest.mark.parametrize(
    "cause",
    [
        httpx.UnsupportedProtocol("Request URL is missing an 'http://' or 'https://'"),
        httpx.LocalProtocolError("Illegal header value b'Bearer sk-x\n'"),
        httpx.InvalidURL("Invalid port"),
        httpx2.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] self-signed"),
        httpx2.ProxyError("407 Proxy Authentication Required"),
    ],
)
def test_deterministic_request_errors_are_not_transient(cause: Exception) -> None:
    assert not recovery.is_transient_provider_error(_connection_error(cause))


@pytest.mark.parametrize(
    "cause",
    [
        httpx.ConnectError("refused"),
        httpx.ConnectTimeout("slow"),
        httpx.RemoteProtocolError("peer closed"),
        httpx2.ProxyError("502 Bad Gateway"),
    ],
)
def test_real_network_failures_stay_transient(cause: Exception) -> None:
    assert recovery.is_transient_provider_error(_connection_error(cause))


def test_connection_state_local_protocol_error_stays_transient() -> None:
    """h11 raises LocalProtocolError for connection-state violations too (a
    keep-alive connection reused in a bad state). That is not a malformed
    request, and a fresh attempt on a new connection can succeed."""
    cause = httpx2.LocalProtocolError("Can't send data when our state is ERROR")
    assert recovery.is_transient_provider_error(_connection_error(cause))


def test_openai_sdk_bad_base_url_offline() -> None:
    """A base URL without a scheme fails before any socket is opened."""
    client = openai.OpenAI(api_key="sk-x", base_url="abc", max_retries=0)
    with pytest.raises(openai.APIConnectionError) as exc:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
    mark_llm_reply_origin(exc.value)
    assert not recovery.is_transient_provider_error(exc.value)


def test_anthropic_sdk_bad_base_url_offline() -> None:
    client = anthropic.Anthropic(api_key="sk-x", base_url="abc", max_retries=0)
    with pytest.raises(anthropic.APIConnectionError) as exc:
        client.messages.create(
            model="m", max_tokens=5, messages=[{"role": "user", "content": "hi"}]
        )
    mark_llm_reply_origin(exc.value)
    assert not recovery.is_transient_provider_error(exc.value)


def _sdk_case(sdk: str):
    """Each provider's own SDK error; both SDKs send requests over httpx2."""
    if sdk == "openai":
        from gptme.llm import llm_openai

        return llm_openai._handle_openai_transient_error, openai, httpx2, llm_openai
    from gptme.llm import llm_anthropic

    return (
        llm_anthropic._handle_anthropic_transient_error,
        anthropic,
        httpx2,
        llm_anthropic,
    )


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_provider_retry_layers_reraise_deterministic_errors(
    sdk: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Callers without chat recovery (server, subagents) retry in the provider
    layer, so it must not back off on a malformed request either."""
    handler, sdk_mod, transport, mod = _sdk_case(sdk)
    waits: list[object] = []
    # The provider handlers check this knob before the deterministic-error branch;
    # drop it so the outcome does not depend on the ambient test environment.
    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
    monkeypatch.setattr(mod, "backoff_wait", lambda *a, **k: waits.append(a))

    wrapped = sdk_mod.APIConnectionError(
        request=transport.Request("POST", "https://offline.invalid/v1")
    )
    wrapped.__cause__ = transport.UnsupportedProtocol("missing protocol")
    with pytest.raises(sdk_mod.APIConnectionError):
        handler(wrapped, attempt=0, max_retries=3, base_delay=0)

    raw = transport.LocalProtocolError("Illegal header value")
    with pytest.raises(transport.LocalProtocolError):
        handler(raw, attempt=0, max_retries=3, base_delay=0)
    assert waits == []


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_provider_retry_layers_still_retry_connect_errors(
    sdk: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    handler, sdk_mod, transport, mod = _sdk_case(sdk)
    waits: list[object] = []
    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)

    def record_wait(*args: object, **kwargs: object) -> bool:
        waits.append(args)
        return False

    monkeypatch.setattr(mod, "backoff_wait", record_wait)
    wrapped = sdk_mod.APIConnectionError(
        request=transport.Request("POST", "https://offline.invalid/v1")
    )
    wrapped.__cause__ = transport.ConnectError("refused")
    handler(wrapped, attempt=0, max_retries=3, base_delay=0)
    assert len(waits) == 1


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_provider_retry_layers_still_retry_connection_state_errors(
    sdk: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A LocalProtocolError from a reused connection in a bad state is not a
    malformed request: the provider layer must still back off and retry it."""
    handler, sdk_mod, transport, mod = _sdk_case(sdk)
    waits: list[object] = []
    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)

    def record_wait(*args: object, **kwargs: object) -> bool:
        waits.append(args)
        return False

    monkeypatch.setattr(mod, "backoff_wait", record_wait)
    wrapped = sdk_mod.APIConnectionError(
        request=transport.Request("POST", "https://offline.invalid/v1")
    )
    wrapped.__cause__ = transport.LocalProtocolError(
        "Can't send data when our state is ERROR"
    )
    handler(wrapped, attempt=0, max_retries=3, base_delay=0)
    assert len(waits) == 1
