"""The SDK transports send MCP requests to exactly the configured URL.

Other tests (for example the OAuth challenge tests) assert the request URL as
part of a larger scenario. This one checks only that boundary, so an MCP SDK
upgrade that changes how the transport builds the URL fails here, under a
name that says so, instead of inside an unrelated OAuth test.

Credentials must stay in headers: a URL ends up in logs and error messages.
The exact-URL comparison also catches a token moved into the query string.
"""

import asyncio
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.shared.auth import OAuthToken

from gptme.config import Config, MCPConfig, MCPServerConfig, UserConfig
from gptme.mcp import client as client_module
from gptme.mcp.oauth import (
    FileTokenStorage,
    OAuthHandler,
    StaticOAuthClient,
    build_oauth_provider,
    token_storage_path,
)

URLS = [
    "https://mcp.example.com/mcp",
    "https://mcp.example.com/mcp/",
    "https://mcp.example.com/v1/mcp?tenant=acme&region=eu",
    "https://mcp.example.com:8443/mcp?key=a%2Fb%20c",
]
SECRET = "s3cret-token"


def _connect_and_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: MCPServerConfig
) -> list[httpx.Request]:
    """Connect through the real SDK transport; answer every request with 404."""
    # A failed connect probes the URL for TLS and 401 causes over the real
    # network. Those probes are not the transport under test.
    monkeypatch.setattr(client_module, "_diagnose_https_tls_failure", lambda url: None)
    monkeypatch.setattr(
        client_module, "_diagnose_http_auth_failure", lambda *args: None
    )
    requests: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(404)

    mock = httpx.MockTransport(answer)
    monkeypatch.setattr(
        client_module,
        "_StreamableHTTPClient",
        partial(client_module._StreamableHTTPClient, transport=mock),
    )
    monkeypatch.setattr(
        client_module,
        "sse_client",
        partial(
            client_module.sse_client,
            httpx_client_factory=partial(httpx.AsyncClient, transport=mock),
        ),
    )
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    client = client_module.MCPClient(config=config, cwd=tmp_path)
    try:
        # How the 404 is reported differs per transport and is not under test.
        with pytest.raises(Exception):  # noqa: B017, PT011
            client.connect(server.name)
    finally:
        client.close()
    return requests


def _assert_exact_url(
    requests: list[httpx.Request], url: str, transport: str
) -> httpx.Request:
    assert requests, "the transport sent no request"
    first = requests[0]
    assert first.method == ("GET" if transport == "sse" else "POST")
    # Compare the full string: path, trailing slash, port, query order and
    # percent-encoding must all reach the server as configured.
    assert [str(r.url) for r in requests] == [url] * len(requests)
    return first


@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
@pytest.mark.parametrize("url", URLS)
@pytest.mark.parametrize("auth", ["none", "header"])
def test_transport_requests_the_configured_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
    url: str,
    auth: str,
) -> None:
    # A configured Authorization header also skips OAuth; "none" turns it off.
    monkeypatch.setenv("GPTME_MCP_OAUTH", "0")
    headers = {"Authorization": f"Bearer {SECRET}"} if auth == "header" else {}
    server = MCPServerConfig(name="srv", url=url, transport=transport, headers=headers)
    first = _assert_exact_url(
        _connect_and_record(tmp_path, monkeypatch, server), url, transport
    )
    if auth == "header":
        assert first.headers["Authorization"] == f"Bearer {SECRET}"


@pytest.mark.slow  # build_oauth_provider opens a real loopback listener
@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
@pytest.mark.parametrize("url", URLS)
def test_oauth_transport_requests_the_configured_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
    url: str,
    unused_tcp_port: int,
) -> None:
    """The SDK's OAuth provider adds the saved token as a header, not to the URL."""
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    storage = FileTokenStorage(token_storage_path("srv", url, config_dir=tmp_path))

    async def seed() -> None:
        await storage.set_client_info(
            StaticOAuthClient("abc", unused_tcp_port).client_info()
        )
        await storage.set_tokens(
            OAuthToken(access_token=SECRET, refresh_token="r1", token_type="Bearer")
        )

    asyncio.run(seed())
    handlers: list[OAuthHandler] = []

    def build(name: str, endpoint: str, **kwargs: Any) -> OAuthHandler:
        handler = build_oauth_provider(
            name, endpoint, config_dir=tmp_path, can_prompt=False, **kwargs
        )
        assert handler is not None
        handlers.append(handler)
        return handler

    monkeypatch.setattr(client_module, "build_oauth_provider", build)
    server = MCPServerConfig(name="srv", url=url, transport=transport)
    first = _assert_exact_url(
        _connect_and_record(tmp_path, monkeypatch, server), url, transport
    )
    assert len(handlers) == 1
    assert first.headers["Authorization"] == f"Bearer {SECRET}"
