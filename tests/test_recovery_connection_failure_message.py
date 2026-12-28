"""A failed connection names the server and the reason, not just "Connection error."."""

import logging
import socket

import httpx2
import openai
import pytest

from gptme.cli.fatal_error import _format_fatal_error
from gptme.config import Config, ProviderConfig, UserConfig
from gptme.llm import mark_llm_reply_origin, recovery
from gptme.llm.models.types import ProviderPlugin


@pytest.fixture(autouse=True)
def _no_proxy_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


def _sdk_error(base_url: str, *, trust_env: bool = False) -> openai.APIConnectionError:
    client = openai.OpenAI(
        api_key="sk-x",
        base_url=base_url,
        max_retries=0,
        http_client=httpx2.Client(trust_env=trust_env),
    )
    with pytest.raises(openai.APIConnectionError) as exc:
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
    mark_llm_reply_origin(exc.value)
    return exc.value


@pytest.fixture
def closed_port():
    """A loopback port that is bound but not listening, so connecting is refused."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        yield sock.getsockname()[1]


def test_refused_local_server_is_named(closed_port: int) -> None:
    error = _sdk_error(f"http://127.0.0.1:{closed_port}/v1")
    assert str(error) == "Connection error."  # what the user used to see
    message = _format_fatal_error(error)
    assert f"http://127.0.0.1:{closed_port} (" in message
    assert "refused" in message.lower()
    assert message.endswith("Is the local server running?")


@pytest.mark.parametrize("address", [None, "http://127.0.0.1:11434/v1"])
def test_nothing_at_the_default_local_address(
    monkeypatch: pytest.MonkeyPatch, address: str | None
) -> None:
    """Without OPENAI_BASE_URL, local/ looks for Ollama: the setting may be what's missing."""
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    if address:
        monkeypatch.setenv("OPENAI_BASE_URL", address)
    monkeypatch.setattr("gptme.config.get_config", lambda: Config(user=UserConfig()))
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "http://127.0.0.1:11434/v1/chat/completions")
    )
    error.__cause__ = httpx2.ConnectError("[Errno 111] Connection refused")
    mark_llm_reply_origin(error)
    message = _format_fatal_error(error)
    assert message.startswith("Could not connect to http://127.0.0.1:11434 (")
    # A server the user named may be starting; one that nobody named is not waited for.
    assert recovery.is_transient_provider_error(error) is bool(address)
    assert ("set OPENAI_BASE_URL" in message) is not bool(address)


@pytest.mark.parametrize("source", ["plugin", "user provider"])
def test_a_provider_that_names_the_default_address_is_retried(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Its address comes from the provider, so OPENAI_BASE_URL is not what's missing."""
    address = "http://127.0.0.1:11434/v1"
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    user = UserConfig()
    plugins: tuple[ProviderPlugin, ...] = ()
    if source == "plugin":
        plugins = (ProviderPlugin(name="mine", api_key_env=None, base_url=address),)
    else:
        user = UserConfig(providers=[ProviderConfig(name="mine", base_url=address)])
    monkeypatch.setattr("gptme.config.get_config", lambda: Config(user=user))
    monkeypatch.setattr(
        "gptme.llm.provider_plugins.discover_provider_plugins", lambda: plugins
    )
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", f"{address}/chat/completions")
    )
    error.__cause__ = httpx2.ConnectError("[Errno 111] Connection refused")
    mark_llm_reply_origin(error)
    assert recovery.is_transient_provider_error(error)
    message = _format_fatal_error(error)
    assert message.endswith("Is the local server running?")


def test_url_credentials_are_not_printed(closed_port: int) -> None:
    error = _sdk_error(f"http://user:hunter2@127.0.0.1:{closed_port}/tok3n/v1")
    message = _format_fatal_error(error)
    assert f"http://127.0.0.1:{closed_port} " in message
    assert "hunter2" not in message
    assert "tok3n" not in message


def test_remote_host_gets_no_local_server_hint() -> None:
    error = openai.APIConnectionError(
        request=httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
    )
    error.__cause__ = httpx2.ConnectError("[Errno -2] Name or service not known")
    assert (
        recovery.describe_connection_failure(error)
        == "Could not connect to https://api.example.com (Name or service not known)"
    )


def test_unreachable_proxy_is_named(
    closed_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The proxy is what refused, so the API host alone would mislead."""
    monkeypatch.setenv("https_proxy", f"http://user:hunter2@127.0.0.1:{closed_port}")
    message = _format_fatal_error(
        _sdk_error("https://api.example.com/v1", trust_env=True)
    )
    assert message.startswith(
        "Could not connect to https://api.example.com "
        f"through the proxy http://127.0.0.1:{closed_port} ("
    )
    assert "hunter2" not in message
    assert "local server" not in message


def test_bypassed_proxy_is_not_blamed(
    closed_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("http_proxy", "http://proxy.example.com:3128")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    message = _format_fatal_error(
        _sdk_error(f"http://127.0.0.1:{closed_port}/v1", trust_env=True)
    )
    assert "proxy" not in message
    assert message.endswith("Is the local server running?")


def test_other_errors_keep_their_own_message() -> None:
    request = httpx2.Request("POST", "http://127.0.0.1:1/v1")
    timeout = openai.APITimeoutError(request=request)
    timeout.__cause__ = httpx2.ReadTimeout("slow")
    dropped = openai.APIConnectionError(request=request)
    dropped.__cause__ = httpx2.RemoteProtocolError("peer closed")
    for error in (timeout, dropped, RuntimeError("boom")):
        assert recovery.describe_connection_failure(error) is None
        assert _format_fatal_error(error) == str(error)


def test_first_retry_notice_says_why(
    closed_port: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The reason is there from the first retry, not only after the last one."""
    monkeypatch.setenv("GPTME_TEST_MAX_RETRIES", "2")
    monkeypatch.setattr(recovery, "backoff_wait", lambda *a, **kw: False)

    def generate() -> None:
        raise _sdk_error(f"http://127.0.0.1:{closed_port}/v1")

    with caplog.at_level(logging.WARNING), pytest.raises(openai.APIConnectionError):
        recovery.recover_generation(generate)
    notices = [
        r.getMessage() for r in caplog.records if "attempt 1/2" in r.getMessage()
    ]
    assert len(notices) == 1
    assert f"Could not connect to http://127.0.0.1:{closed_port}" in notices[0]


def _failed(cause: Exception, url: str = "https://api.example.com/v1") -> Exception:
    error = openai.APIConnectionError(request=httpx2.Request("POST", url))
    error.__cause__ = cause
    return error


def test_proxy_that_wants_a_login_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ProxyError is not a ConnectError: it used to print no reason at all."""
    monkeypatch.setenv("https_proxy", "http://proxy.example.com:3128")
    message = recovery.describe_connection_failure(
        _failed(httpx2.ProxyError("407 Proxy Authentication Required"))
    )
    assert message == (
        "Could not connect to https://api.example.com "
        "through the proxy http://proxy.example.com:3128 "
        "(407 Proxy Authentication Required). The proxy wants a login: "
        "put it in the proxy URL, as in http://user:password@host:port"
    )


@pytest.mark.parametrize(
    ("verify_error", "hint"),
    [
        ("self-signed certificate", "SSL_CERT_FILE"),
        ("self signed certificate in certificate chain", "SSL_CERT_FILE"),
        ("unable to get local issuer certificate", "SSL_CERT_FILE"),
        ("certificate is not yet valid", "date and time"),
        ("certificate has expired", "date and time"),
    ],
)
def test_certificate_failure_says_what_to_do(verify_error: str, hint: str) -> None:
    """The server answered, so "Is the local server running?" would mislead."""
    cause = httpx2.ConnectError(
        f"[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: {verify_error}"
    )
    message = recovery.describe_connection_failure(
        _failed(cause, "https://127.0.0.1:8443/v1")
    )
    assert message is not None
    assert hint in message
    assert "local server" not in message
