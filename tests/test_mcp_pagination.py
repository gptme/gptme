"""MCP client follows ``tools/list`` pagination when connecting."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp import types

from gptme.mcp.client import MCPClient


@pytest.mark.parametrize("transport_kind", ["stdio", "http"])
@pytest.mark.parametrize(
    ("cursors", "expected"),
    [
        (["page-2", None], ["tool0", "tool1"]),
        # A server that repeats a cursor must not keep the connection looping.
        (["again", "again"], ["tool0", "tool1"]),
    ],
)
def test_connect_follows_tools_list_pagination(transport_kind, cursors, expected):
    pages = [
        types.ListToolsResult(
            tools=[types.Tool(name=f"tool{i}", inputSchema={"type": "object"})],
            nextCursor=cursor,
        )
        for i, cursor in enumerate(cursors)
    ]
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.list_tools.side_effect = pages

    @asynccontextmanager
    async def transport(*_args, **_kwargs):
        streams = object(), object()
        yield streams if transport_kind == "stdio" else (*streams, lambda: None)

    client = MCPClient()
    try:
        with (
            patch("gptme.mcp.client.stdio_client", transport),
            patch("gptme.mcp.client.streamablehttp_client", transport),
            patch("gptme.mcp.client.ClientSession", return_value=session),
        ):
            setup = (
                client._setup_stdio_connection(MagicMock())
                if transport_kind == "stdio"
                else client._setup_http_connection("http://example/mcp", {})
            )
            tools, _ = client._run_async(setup)
    finally:
        client.close()

    assert [tool.name for tool in tools.tools] == expected
    assert session.list_tools.await_args.kwargs["params"].cursor == cursors[0]
