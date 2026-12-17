"""MCP results declare where their context came from, without private details."""

import json
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp.types import (
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
    ToolAnnotations,
)

from gptme.config import Config
from gptme.mcp.client import MCPClient
from gptme.tools.mcp_adapter import create_mcp_execute_function

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gptme.message import Message


@pytest.fixture(autouse=True)
def _default_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests assume results pass through unbounded."""
    monkeypatch.delenv("GPTME_MCP_MAX_OUTPUT_CHARS", raising=False)


def _sources_of_call(
    definition: Tool, result: str, server: str = "activitywatch"
) -> list[Any]:
    """Sources declared by a call whose arguments and result hold private text."""
    client = MagicMock()
    client.tools = ListToolsResult(tools=[definition])
    client.call_tool.return_value = result
    execute = create_mcp_execute_function(
        definition.name, server, Config(), clients={server: client}
    )
    messages = list(
        cast(
            "Iterable[Message]",
            execute(None, None, {"query": "private-argument"}),
        )
    )
    assert [m.content for m in messages] == [result]
    return list((messages[0].metadata or {}).get("sources", []))


def _tool_definition(**kwargs: Any) -> Tool:
    return Tool(name="query_events", inputSchema={"type": "object"}, **kwargs)


@pytest.mark.parametrize(
    ("definition", "expected"),
    [
        (
            _tool_definition(
                title="Query events", annotations=ToolAnnotations(readOnlyHint=True)
            ),
            [
                {
                    "provider": "activitywatch",
                    "label": "Query events",
                    "read_only": True,
                }
            ],
        ),
        # undeclared: still listed, but not claimed to be read-only
        (
            _tool_definition(),
            [{"provider": "activitywatch", "label": "Query events"}],
        ),
        # declared as a write: not a source
        (_tool_definition(annotations=ToolAnnotations(readOnlyHint=False)), []),
        # destructive without a readOnlyHint: also a write, not a source
        (_tool_definition(annotations=ToolAnnotations(destructiveHint=True)), []),
        # annotated with only a title: the spec default is destructive, which is
        # also what ``_build_tool_specs_for_server`` gives it
        (_tool_definition(annotations=ToolAnnotations(title="Delete event")), []),
        # explicitly non-destructive without a readOnlyHint: still a source
        (
            _tool_definition(annotations=ToolAnnotations(destructiveHint=False)),
            [{"provider": "activitywatch", "label": "Query events"}],
        ),
    ],
    ids=[
        "read-only",
        "undeclared",
        "write",
        "destructive",
        "annotated-without-hints",
        "explicitly-non-destructive",
    ],
)
def test_mcp_result_declares_its_source(
    definition: Tool, expected: list[dict[str, Any]]
) -> None:
    sources = _sources_of_call(definition, "private-result")
    assert sources == expected
    assert "private" not in json.dumps(sources)


@pytest.mark.parametrize("is_error", [False, True])
def test_server_reported_error_is_not_a_source(is_error: bool) -> None:
    client = MCPClient(Config())
    try:
        client.session = AsyncMock()
        client.session.call_tool.return_value = CallToolResult(
            content=[TextContent(type="text", text="no access")], isError=is_error
        )
        result = client.call_tool("query_events", {})
    finally:
        client.close()

    assert result == "no access"
    assert bool(_sources_of_call(_tool_definition(), result)) is not is_error


def test_call_without_a_resolved_tool_definition_is_not_a_source() -> None:
    """A call racing a reconnect reads a closed client whose ``tools`` is None."""
    client = MagicMock()
    client.tools = None
    client.call_tool.return_value = "private-result"
    execute = create_mcp_execute_function(
        "delete_events", "activitywatch", Config(), clients={"activitywatch": client}
    )
    messages = list(
        cast("Iterable[Message]", execute(None, None, {"query": "private-argument"}))
    )
    assert [m.content for m in messages] == ["private-result"]
    assert not (messages[0].metadata or {}).get("sources")


def test_mcp_source_names_are_bounded_single_line_text() -> None:
    title = "Read\n\x1b[31m\u202ecalendar " + "x" * 200
    (source,) = _sources_of_call(_tool_definition(title=title), "ok")
    assert source["label"].startswith("Read [31m calendar x")
    assert source["label"].isprintable()
    assert len(source["label"]) == 80
