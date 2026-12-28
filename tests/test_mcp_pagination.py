"""MCP client follows ``tools/list`` pagination when connecting."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp import types

from gptme.mcp.client import MCPClient, _list_all_tools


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


def _page(name, cursor):
    return types.ListToolsResult(
        tools=[types.Tool(name=name, inputSchema={"type": "object"})],
        nextCursor=cursor,
    )


@pytest.mark.parametrize("cursor", ["again", ""])
def test_server_ignoring_cursor_does_not_duplicate_tools(cursor):
    session = AsyncMock()
    session.list_tools.return_value = _page("tool0", cursor)

    result = asyncio.run(_list_all_tools(session))

    assert [tool.name for tool in result.tools] == ["tool0"]


def test_tool_listing_has_an_overall_deadline(monkeypatch):
    monkeypatch.setattr("gptme.mcp.client._TOOL_LIST_TIMEOUT_S", 0.2)
    count = 0

    async def list_tools(**_kwargs):
        nonlocal count
        count += 1
        await asyncio.sleep(0.05)
        return _page(f"tool{count}", f"page-{count}")

    session = AsyncMock()
    session.list_tools.side_effect = list_tools

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(_list_all_tools(session))
    assert count < 10


@pytest.mark.parametrize(
    ("cursors", "expected"),
    [
        (["page-2", None], ["file:///a", "file:///b"]),
        (["again", "again"], ["file:///a", "file:///b"]),
    ],
)
def test_list_resources_follows_pagination(cursors, expected):
    pages = [
        types.ListResourcesResult(
            resources=[
                types.Resource(
                    name=f"res{i}",
                    uri=types.AnyUrl(f"file:///{chr(ord('a') + i)}"),
                )
            ],
            nextCursor=cursor,
        )
        for i, cursor in enumerate(cursors)
    ]
    session = AsyncMock()
    session.list_resources.side_effect = pages

    client = MCPClient()
    client.session = session
    try:
        result = client.list_resources()
    finally:
        client.close()

    assert [str(r.uri) for r in result.resources] == expected
    assert result.nextCursor is None
    assert session.list_resources.await_args.kwargs["params"].cursor == cursors[0]


@pytest.mark.parametrize(
    ("cursors", "expected"),
    [
        (["page-2", None], ["db://table/{a}", "db://table/{b}"]),
        (["again", "again"], ["db://table/{a}", "db://table/{b}"]),
    ],
)
def test_list_resource_templates_follows_pagination(cursors, expected):
    pages = [
        types.ListResourceTemplatesResult(
            resourceTemplates=[
                types.ResourceTemplate(
                    name=f"tpl{i}",
                    uriTemplate=f"db://table/{{{chr(ord('a') + i)}}}",
                )
            ],
            nextCursor=cursor,
        )
        for i, cursor in enumerate(cursors)
    ]
    session = AsyncMock()
    session.list_resource_templates.side_effect = pages

    client = MCPClient()
    client.session = session
    try:
        result = client.list_resource_templates()
    finally:
        client.close()

    assert [t.uriTemplate for t in result.resourceTemplates] == expected
    assert result.nextCursor is None
    assert (
        session.list_resource_templates.await_args.kwargs["params"].cursor == cursors[0]
    )


@pytest.mark.parametrize(
    ("cursors", "expected"),
    [
        (["page-2", None], ["prompt0", "prompt1"]),
        (["again", "again"], ["prompt0", "prompt1"]),
    ],
)
def test_list_prompts_follows_pagination(cursors, expected):
    pages = [
        types.ListPromptsResult(
            prompts=[types.Prompt(name=f"prompt{i}")],
            nextCursor=cursor,
        )
        for i, cursor in enumerate(cursors)
    ]
    session = AsyncMock()
    session.list_prompts.side_effect = pages

    client = MCPClient()
    client.session = session
    try:
        result = client.list_prompts()
    finally:
        client.close()

    assert [p.name for p in result.prompts] == expected
    assert result.nextCursor is None
    assert session.list_prompts.await_args.kwargs["params"].cursor == cursors[0]


def test_list_resources_deduplicates_when_server_ignores_cursor():
    page = types.ListResourcesResult(
        resources=[types.Resource(name="res0", uri=types.AnyUrl("file:///a"))],
        nextCursor="again",
    )
    session = AsyncMock()
    session.list_resources.return_value = page

    client = MCPClient()
    client.session = session
    try:
        result = client.list_resources()
    finally:
        client.close()

    assert [str(r.uri) for r in result.resources] == ["file:///a"]
    assert result.nextCursor is None
