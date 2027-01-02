"""The real request's failure must survive diagnostic probes and sibling POSTs."""

import asyncio
import json
from collections.abc import Generator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import httpx
import pytest

from gptme.config import Config, MCPConfig, MCPServerConfig, UserConfig
from gptme.mcp import client as client_module

if TYPE_CHECKING:
    from gptme.mcp.oauth import OAuthHandler


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
@pytest.mark.parametrize(
    ("status", "challenge"), [(403, False), (500, False), (503, False), (403, True)]
)
def test_authenticated_request_failure_wins_over_unauthenticated_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    challenge: bool,
    transport: str,
) -> None:
    """Use SDK handshakes and a challenge/retry through HTTPX's auth handling."""
    requests: list[bool] = []

    class CachedBearer(httpx.Auth):
        def auth_flow(
            self, request: httpx.Request
        ) -> Generator[httpx.Request, httpx.Response, None]:
            if challenge:
                response = yield request
                assert response.status_code == 401
            request.headers["Authorization"] = "Bearer test-cached-token"
            yield request

    def answer(request: httpx.Request) -> httpx.Response:
        authenticated = "Authorization" in request.headers
        requests.append(authenticated)
        return httpx.Response(status if authenticated else 401)

    handler = SimpleNamespace(provider=CachedBearer(), last_error=None)
    monkeypatch.setattr(
        client_module,
        "build_oauth_provider",
        lambda *args, **kwargs: cast("OAuthHandler", handler),
    )
    monkeypatch.setattr(client_module, "close_oauth_provider", lambda handler: None)
    monkeypatch.setattr(
        client_module,
        "_StreamableHTTPClient",
        partial(
            client_module._StreamableHTTPClient, transport=httpx.MockTransport(answer)
        ),
    )
    monkeypatch.setattr(
        client_module,
        "sse_client",
        partial(
            client_module.sse_client,
            httpx_client_factory=partial(
                httpx.AsyncClient, transport=httpx.MockTransport(answer)
            ),
        ),
    )
    monkeypatch.setattr(
        client_module.httpx,
        "Client",
        partial(httpx.Client, transport=httpx.MockTransport(answer)),
    )
    monkeypatch.setattr(client_module, "_diagnose_https_tls_failure", lambda url: None)
    server = MCPServerConfig(
        name="srv", url="https://mcp.example.com/mcp", transport=transport
    )
    config = Config(user=UserConfig(mcp=MCPConfig(enabled=True, servers=[server])))
    client = client_module.MCPClient(config=config, cwd=tmp_path)
    try:
        with pytest.raises(RuntimeError) as raised:
            client.connect("srv")
        if status == 403:
            assert "The server refused access." in str(raised.value)
            assert "ran the MCP OAuth" not in str(raised.value)
        else:
            assert f"the server answered {status}" in str(raised.value)
        assert "authentication failed (401)" not in str(raised.value)
        assert "test-cached-token" not in str(raised.value)
        assert requests == ([False, True] if challenge else [True])
        assert "without asking for a sign-in" not in str(raised.value)
    finally:
        client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["status", "connection"])
@pytest.mark.parametrize("sibling_status", [202, 503])
async def test_sibling_post_does_not_replace_the_failure(
    failure: str, sibling_status: int
) -> None:
    failed = asyncio.Event()
    recorded = asyncio.Event()

    async def answer(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["method"] == "notifications/initialized":
            await recorded.wait()
            return httpx.Response(sibling_status)
        failed.set()
        if failure == "connection":
            raise httpx.ConnectError("connection lost", request=request)
        return httpx.Response(500)

    async with client_module._StreamableHTTPClient(
        transport=httpx.MockTransport(answer)
    ) as client:

        async def list_tools() -> None:
            try:
                await client.post(
                    "https://mcp.example.com/mcp",
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                )
            except httpx.ConnectError:
                pass
            recorded.set()

        async def initialized() -> None:
            await failed.wait()
            await client.post(
                "https://mcp.example.com/mcp",
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            )

        await asyncio.wait_for(asyncio.gather(list_tools(), initialized()), timeout=2)
        error = client.post_error
        if failure == "connection":
            assert isinstance(error, httpx.ConnectError)
        else:
            assert isinstance(error, httpx.HTTPStatusError)
            assert error.response.status_code == 500
