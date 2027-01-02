"""A failed HTTP connection names its causes, not the group that held them."""

import contextlib
import logging
import ssl
import traceback
from builtins import ExceptionGroup
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest

from gptme.config import Config, MCPConfig, MCPServerConfig, UserConfig
from gptme.mcp import client as client_module
from gptme.mcp.failure import _describe_http_error, log_server_failure
from gptme.mcp.oauth import MCPOAuthError, OAuthHandler

URL = "https://mcp.example.com/sse?key=hunter2"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GPTME_MCP_OAUTH", "0")
    server = MCPServerConfig(name="srv", url=URL, transport="sse")
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    client = client_module.MCPClient(config=config, cwd=tmp_path)
    yield client
    client.close()


def _answer_with(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    """Run the SDK's real SSE transport against ``handler``."""
    factory = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        client_module,
        "sse_client",
        partial(client_module.sse_client, httpx_client_factory=factory),
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (500, "the server answered 500 Internal Server Error"),
        (401, "MCP HTTP authentication failed (401)"),
    ],
)
def test_sse_error_status_is_named_without_the_url(
    client: client_module.MCPClient,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    expected: str,
) -> None:
    _answer_with(monkeypatch, lambda request: httpx.Response(status))
    with pytest.raises(RuntimeError) as raised:
        client.connect("srv")
    assert expected in str(raised.value)
    assert "TaskGroup" not in str(raised.value)
    assert "hunter2" not in str(raised.value)


def test_sse_untrusted_certificate_is_named(
    client: client_module.MCPClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no trust") from ssl.SSLCertVerificationError("bad")

    _answer_with(monkeypatch, refuse)
    with pytest.raises(
        RuntimeError, match="TLS verification failed: the server certificate"
    ):
        client.connect("srv")


def _transport_failing_with(
    monkeypatch: pytest.MonkeyPatch, error: Exception, cleanup: Exception | None = None
) -> None:
    @contextlib.asynccontextmanager
    async def transport(*args: Any, **kwargs: Any):
        try:
            yield None, None
        finally:
            if cleanup:
                raise cleanup

    class Session:
        def __init__(self, *args: Any, **kwargs: Any) -> None: ...

        async def __aenter__(self):
            raise error

        async def __aexit__(self, *args: object) -> None: ...

    monkeypatch.setattr(client_module, "sse_client", transport)
    monkeypatch.setattr(client_module, "ClientSession", Session)


def test_failing_cleanup_does_not_replace_the_connection_error(
    client: client_module.MCPClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _transport_failing_with(
        monkeypatch, ValueError("the real reason"), cleanup=OSError("cleanup broke")
    )
    with pytest.raises(ValueError, match="the real reason"):
        client.connect("srv")
    assert client.stack is None


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("cleanup", [None, OSError("cleanup broke")])
@pytest.mark.parametrize(
    ("network", "expected"),
    [
        (
            httpx.ConnectError("network refused"),
            "ConnectError: could not connect to the server",
        ),
        (
            httpx.LocalProtocolError("Illegal header value b'Bearer private-token '"),
            "LocalProtocolError: invalid HTTP request; check configured headers",
        ),
    ],
)
def test_sign_in_and_network_errors_are_both_named(
    client: client_module.MCPClient,
    monkeypatch: pytest.MonkeyPatch,
    nested: bool,
    cleanup: Exception | None,
    network: Exception,
    expected: str,
) -> None:
    sign_in = MCPOAuthError("consent was denied")
    if nested:
        network = ExceptionGroup("inner", [network])
    _transport_failing_with(
        monkeypatch, ExceptionGroup("outer", [network, sign_in]), cleanup
    )
    handler = SimpleNamespace(provider=httpx.Auth(), last_error=sign_in)
    monkeypatch.setattr(
        client_module,
        "build_oauth_provider",
        lambda *args, **kwargs: cast("OAuthHandler", handler),
    )
    monkeypatch.setattr(client_module, "close_oauth_provider", lambda handler: None)
    with pytest.raises(RuntimeError) as raised:
        client.connect("srv")
    assert str(raised.value) == (
        "srv: MCP OAuth failed: consent was denied\n"
        f"The connection also failed: {expected}"
    )


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("network refused", request=request)


def _redirect(request: httpx.Request) -> httpx.Response:
    return httpx.Response(302, headers={"location": "https://other.example/hunter2"})


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (_refuse, "ConnectError: could not connect to the server"),
        (lambda request: httpx.Response(500), "answered 500 Internal Server Error"),
        (_redirect, "answered 302 with a redirect to another origin or method"),
    ],
)
def test_streamable_http_failure_is_named(
    client: client_module.MCPClient,
    monkeypatch: pytest.MonkeyPatch,
    answer: Any,
    expected: str,
) -> None:
    """The SDK only cancels here, so the cause comes from gptme's own client."""
    client.config.mcp.servers[0].transport = "streamable-http"
    monkeypatch.setattr(
        client_module,
        "_StreamableHTTPClient",
        partial(
            client_module._StreamableHTTPClient, transport=httpx.MockTransport(answer)
        ),
    )
    monkeypatch.setattr(client_module, "_diagnose_https_tls_failure", lambda url: None)
    monkeypatch.setattr(client_module, "_diagnose_http_auth_failure", lambda *a: None)
    with pytest.raises(RuntimeError) as raised:
        client.connect("srv")
    assert expected in str(raised.value)
    assert "cancelled while connecting" not in str(raised.value)
    assert "hunter2" not in str(raised.value)


@pytest.mark.parametrize(
    ("status", "challenge", "expected"),
    [
        (401, "Bearer", "ran the MCP OAuth authorization-code flow"),
        (403, 'Bearer error="insufficient_scope"', "ran the MCP OAuth"),
        (403, "", "The server refused access."),
    ],
)
def test_a_plain_403_does_not_claim_a_sign_in(
    status: int, challenge: str, expected: str
) -> None:
    request = httpx.Request("GET", URL)
    response = httpx.Response(
        status, headers={"WWW-Authenticate": challenge}, request=request
    )
    error = httpx.HTTPStatusError("", request=request, response=response)
    assert expected in _describe_http_error(error, oauth_attempted=True)


def test_a_url_in_the_error_text_is_left_out() -> None:
    error = ValueError(f"Endpoint origin does not match: {URL}")
    assert _describe_http_error(error, oauth_attempted=False) == "ValueError"


@pytest.mark.slow
@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("suffix", [" ", "\n"])
@pytest.mark.parametrize(
    "secret", ["test-token-must-stay-private", "CERTIFICATE_VERIFY_FAILED"]
)
def test_invalid_configured_header_is_not_in_the_connection_message(
    client: client_module.MCPClient,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
    suffix: str,
    secret: str,
    caplog: pytest.LogCaptureFixture,
    cleanup_fails: bool,
) -> None:
    """Use real HTTPX/h11 validation, not a fabricated protocol exception."""
    import socket

    caplog.set_level(logging.DEBUG, logger="gptme.mcp.client")
    if cleanup_fails:
        close_stack = client._close_stack
        failed_once = False

        async def close_then_fail() -> None:
            nonlocal failed_once
            had_stack = client.stack is not None
            try:
                await close_stack()
            finally:
                if had_stack and not failed_once:
                    failed_once = True
                    raise OSError("test-cleanup-detail")

        monkeypatch.setattr(client, "_close_stack", close_then_fail)

    # Keep the loopback fixture independent of the developer's proxy settings.
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server = client.config.mcp.servers[0]
        server.transport = transport
        server.url = f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"
        server.headers = {"Authorization": f"Bearer {secret}{suffix}"}
        monkeypatch.setattr(
            client_module, "_diagnose_https_tls_failure", lambda url: None
        )
        monkeypatch.setattr(
            client_module, "_diagnose_http_auth_failure", lambda *a: None
        )
        with pytest.raises(RuntimeError) as raised:
            client.connect("srv")
    message = str(raised.value)
    assert secret not in message
    assert "LocalProtocolError" in message
    assert "check configured headers" in message
    assert secret not in "".join(traceback.format_exception(raised.value))
    try:
        raise raised.value
    except RuntimeError as error:
        log_server_failure(
            logging.getLogger("test.mcp.connection"),
            server,
            error,
            connected=False,
            from_config_files=False,
            config=client.config,
        )
    record = next(r for r in caplog.records if r.name == "test.mcp.connection")
    assert record.exc_info is not None
    assert secret not in logging.Formatter().format(record)
    cleanup_records = [
        r for r in caplog.records if "stack cleanup failed" in r.getMessage()
    ]
    if cleanup_fails:
        assert cleanup_records
    for cleanup_record in cleanup_records:
        assert secret not in logging.Formatter().format(cleanup_record)
        assert cleanup_record.exc_info is None
        assert "test-cleanup-detail" not in cleanup_record.getMessage()


@pytest.mark.parametrize(
    "error",
    [
        httpx.ConnectError("test-token-must-stay-private"),
        httpx.ReadTimeout("test-token-must-stay-private"),
        httpx.RemoteProtocolError("test-token-must-stay-private"),
        ValueError("test-token-must-stay-private"),
        ssl.SSLCertVerificationError("test-token-must-stay-private"),
        httpx.HTTPStatusError(
            "test-token-must-stay-private",
            request=httpx.Request("GET", URL),
            response=httpx.Response(
                500, extensions={"reason_phrase": b"test-token-must-stay-private"}
            ),
        ),
    ],
)
def test_diagnostics_do_not_repeat_untrusted_error_text(error: Exception) -> None:
    assert "test-token-must-stay-private" not in _describe_http_error(
        error, oauth_attempted=False
    )
