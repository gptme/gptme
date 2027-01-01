"""Token-file errors survive the SDK transport and reach connect's caller."""

import asyncio
import errno
from builtins import ExceptionGroup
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
    StaticClientTokenStorage,
    StaticOAuthClient,
    build_oauth_provider,
    token_storage_path,
)


@pytest.mark.slow  # build_oauth_provider opens a real loopback listener
@pytest.mark.parametrize("transport", ["streamable-http", "sse"])
@pytest.mark.parametrize(
    "reader", ["get_tokens", "get_client_info", "saved_token_endpoint"]
)
@pytest.mark.parametrize("static", [False, True])
def test_connect_reports_unreadable_sign_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: str,
    reader: str,
    static: bool,
    unused_tcp_port: int,
) -> None:
    """Use connect, the real auth provider and SDK transport, not cancellation mocks."""
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    url = "https://mcp.example.com/mcp"
    server = MCPServerConfig(name="srv", url=url, transport=transport)
    if static:
        server.oauth_client_id = "abc"
        server.oauth_redirect_port = unused_tcp_port
    path = token_storage_path("srv", url, config_dir=tmp_path)
    if static:
        path = path.with_name(f"{path.stem}-static{path.suffix}")
    storage = FileTokenStorage(path)

    async def seed() -> None:
        await storage.set_client_info(
            StaticOAuthClient("abc", unused_tcp_port).client_info()
        )
        storage.issuing_endpoint = "https://login.example.com/token"
        await storage.set_tokens(
            OAuthToken(access_token="a1", refresh_token="r1", token_type="Bearer")
        )

    asyncio.run(seed())
    before = path.read_bytes()
    handlers: list[OAuthHandler] = []

    def build(name: str, endpoint: str, **kwargs: Any) -> OAuthHandler:
        handler = build_oauth_provider(
            name, endpoint, config_dir=tmp_path, can_prompt=False, **kwargs
        )
        assert handler is not None
        handlers.append(handler)
        return handler

    monkeypatch.setattr(client_module, "build_oauth_provider", build)
    # Patch only the disk operation inside the chosen real storage reader.
    # Other reads (including build_oauth_provider's registered_port) still work.
    storage_type = StaticClientTokenStorage if static else FileTokenStorage
    original_reader = getattr(storage_type, reader)
    original_read = Path.read_text
    failing = False
    reads = 0

    def read_text(p: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal reads
        if p == path and failing:
            reads += 1
            raise OSError(errno.EIO, "Input/output error", str(p))
        return original_read(p, *args, **kwargs)

    if reader == "saved_token_endpoint":

        def read_endpoint(self: FileTokenStorage) -> str | None:
            nonlocal failing
            failing = True
            try:
                return original_reader(self)
            finally:
                failing = False

        monkeypatch.setattr(storage_type, reader, read_endpoint)
    else:

        async def read_part(self: FileTokenStorage) -> Any:
            nonlocal failing
            failing = True
            try:
                return await original_reader(self)
            finally:
                failing = False

        monkeypatch.setattr(storage_type, reader, read_part)
    monkeypatch.setattr(Path, "read_text", read_text)

    requests: list[httpx.Request] = []

    def challenge(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        # A cached access token can be tried before its refresh endpoint is
        # needed. The 401 then reloads the sign-in and reads that endpoint.
        assert reader == "saved_token_endpoint" and len(requests) == 1
        assert str(request.url) == url
        return httpx.Response(401, headers={"WWW-Authenticate": "Bearer"})

    mock_transport = httpx.MockTransport(challenge)
    monkeypatch.setattr(
        client_module,
        "_StreamableHTTPClient",
        partial(client_module._StreamableHTTPClient, transport=mock_transport),
    )
    monkeypatch.setattr(
        client_module,
        "sse_client",
        partial(
            client_module.sse_client,
            httpx_client_factory=partial(httpx.AsyncClient, transport=mock_transport),
        ),
    )
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    client = client_module.MCPClient(config=config, cwd=tmp_path)
    try:
        with pytest.raises(
            RuntimeError, match="MCP OAuth could not use its token file"
        ) as raised:
            client.connect("srv")
        message = str(raised.value)
        assert "could not be read" in message
        assert "cache was left unchanged" in message
        assert "no new sign-in was started" in message
        assert "try again" in message
        assert reads == 3
        assert len(requests) == (1 if reader == "saved_token_endpoint" else 0)
        assert len(handlers) == 1
        assert isinstance(handlers[0].last_error, OSError)
        assert handlers[0].receiver._closed
        assert path.read_bytes() == before
    finally:
        client.close()


@pytest.mark.slow
def test_sse_network_failure_is_not_rewritten_as_a_stale_oauth_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an OAuth error in the actual exception tree explains this failure."""
    monkeypatch.delenv("GPTME_MCP_OAUTH", raising=False)
    server = MCPServerConfig(
        name="srv", url="https://mcp.example.com/mcp", transport="sse"
    )
    stale = OSError(errno.EIO, "a previous request's disk error")

    def build(name: str, endpoint: str, **kwargs: Any) -> OAuthHandler:
        handler = build_oauth_provider(
            name, endpoint, config_dir=tmp_path, can_prompt=False, **kwargs
        )
        assert handler is not None
        handler.errors.append(stale)
        return handler

    def network_failure(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network refused", request=request)

    monkeypatch.setattr(client_module, "build_oauth_provider", build)
    monkeypatch.setattr(
        client_module,
        "sse_client",
        partial(
            client_module.sse_client,
            httpx_client_factory=partial(
                httpx.AsyncClient, transport=httpx.MockTransport(network_failure)
            ),
        ),
    )
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    client = client_module.MCPClient(config=config, cwd=tmp_path)
    try:
        with pytest.raises(
            RuntimeError, match="ConnectError: could not connect to the server"
        ) as raised:
            client.connect("srv")
        assert "previous request" not in str(raised.value)
        context = raised.value.__context__
        assert isinstance(context, ExceptionGroup)
        assert context.subgroup(httpx.ConnectError) is not None
        assert raised.value.__cause__ is None
        assert raised.value.__suppress_context__
    finally:
        client.close()
