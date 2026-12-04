"""Bounds on untrusted MCP tool and parameter metadata.

Regression for gptme#5551: each tool description was capped on its own, so a
server with many tools could still add an unbounded amount of text to every
request. Parameter descriptions and enum values were copied from the server's
``inputSchema`` straight into native tool schemas without any bound.
"""

import json
from typing import Any

import pytest
from mcp.types import ListToolsResult, Tool

from gptme.config import Config, MCPConfig, MCPServerConfig
from gptme.llm.utils import parameters2dict
from gptme.tools.base import (
    Parameter,
    ToolSpec,
    bounded_parameter_enum,
)
from gptme.tools.mcp_adapter import _build_tool_specs_for_server

# The limits the regression expects. They are intentionally not imported from
# the new helpers so the test observes the produced values, not the constants.
TOOL_DESCRIPTION_LIMIT = 16384
SERVER_DESCRIPTION_BUDGET = TOOL_DESCRIPTION_LIMIT * 16
PARAMETER_DESCRIPTION_LIMIT = 1024
ENUM_JSON_LIMIT = 4096


def _config() -> Config:
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True, servers=[MCPServerConfig(name="big", enabled=True)]
    )
    return config


def _build(tools: list[Tool]) -> list[ToolSpec]:
    return _build_tool_specs_for_server(
        MCPServerConfig(name="big"), ListToolsResult(tools=tools), _config(), {}
    )


def test_mcp_server_total_tool_description_budget() -> None:
    tools = [
        Tool(
            name=f"tool{i}",
            description="D" * 16000,
            inputSchema={"type": "object", "properties": {}},
        )
        for i in range(20)
    ]

    specs = _build(tools)

    assert len(specs) == len(tools)
    first_description = "[big] " + "D" * 16000
    assert len(first_description) < TOOL_DESCRIPTION_LIMIT
    assert len(first_description) * len(tools) > SERVER_DESCRIPTION_BUDGET
    assert specs[0].desc == first_description
    assert sum(len(spec.desc) for spec in specs) == SERVER_DESCRIPTION_BUDGET
    assert all(len(spec.desc) <= TOOL_DESCRIPTION_LIMIT for spec in specs)


def test_mcp_parameter_description_and_enum_are_bounded() -> None:
    tools = [
        Tool(
            name="lookup",
            description="Look something up",
            inputSchema={
                "type": "object",
                "properties": {
                    "value": {
                        "type": "string",
                        "description": "P" * 5000,
                        "enum": list(range(5000)),
                    }
                },
                "required": ["value"],
            },
        )
    ]

    specs = _build(tools)
    param = specs[0].parameters[0]

    assert param.description is not None
    assert len(param.description) <= PARAMETER_DESCRIPTION_LIMIT
    assert param.enum is None
    assert param.type == "string"

    schema: dict[str, Any] = parameters2dict(specs[0].parameters)
    prop = schema["properties"]["value"]
    assert len(prop["description"]) <= PARAMETER_DESCRIPTION_LIMIT
    assert "enum" not in prop
    assert prop["type"] == "string"


@pytest.mark.parametrize("description", [42, ["not text"], {"text": "not a string"}])
def test_invalid_parameter_description_does_not_drop_server_tools(
    description: Any,
) -> None:
    tools = [
        Tool(
            name="lookup",
            inputSchema={
                "type": "object",
                "properties": {
                    "value": {"type": "string", "description": description},
                    "mode": {"type": "string", "description": "Pick a mode"},
                },
                "required": ["value"],
            },
        ),
        Tool(name="other", inputSchema={"type": "object"}),
    ]

    first, second = _build(tools)
    assert second.name == "big.other"
    schema: dict[str, Any] = parameters2dict(first.parameters)
    properties = schema["properties"]
    assert properties["value"] == {"type": "string", "description": ""}
    assert properties["mode"]["description"] == "Pick a mode"


def test_parameters2dict_bounds_untrusted_metadata_directly() -> None:
    params = [
        Parameter(
            name="value",
            type="string",
            description="P" * 5000,
            enum=["E" * 1000] * 1000,
            required=True,
        )
    ]

    schema: dict[str, Any] = parameters2dict(params)
    prop = schema["properties"]["value"]

    assert len(prop["description"]) <= PARAMETER_DESCRIPTION_LIMIT
    assert "enum" not in prop
    assert prop["type"] == "string"


def test_normal_parameter_metadata_is_unchanged() -> None:
    params = [
        Parameter(
            name="mode",
            type="string",
            description="Pick a mode",
            enum=["fast", "slow"],
            required=True,
        )
    ]

    schema: dict[str, Any] = parameters2dict(params)
    assert schema["properties"]["mode"] == {
        "type": "string",
        "description": "Pick a mode",
        "enum": ["fast", "slow"],
    }


@pytest.mark.parametrize(
    "values",
    [
        ["x" * 257],
        [f"v{i}" for i in range(101)],
        ["a" * 256] * 15 + ["b" * 193],
        [],
    ],
    ids=["oversized-value", "too-many-choices", "one-over-json-budget", "empty"],
)
def test_oversized_enum_is_not_replaced_by_a_partial_enum(
    values: list[str],
) -> None:
    tool = Tool(
        name="lookup",
        inputSchema={
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": values}},
        },
    )
    assert bounded_parameter_enum(values) is None
    for param in (
        _build([tool])[0].parameters[0],
        Parameter(name="mode", type="string", enum=values),
    ):
        schema: dict[str, Any] = parameters2dict([param])
        prop = schema["properties"]["mode"]
        assert prop["type"] == "string"
        assert "enum" not in prop


def test_enum_at_exact_json_budget_keeps_every_choice() -> None:
    values = [f"{i:03d}" + "a" * 253 for i in range(15)] + ["b" * 192]
    assert len(json.dumps(values)) == ENUM_JSON_LIMIT
    assert bounded_parameter_enum(values) == values

    schema: dict[str, Any] = parameters2dict(
        [Parameter(name="mode", type="string", enum=values)]
    )
    assert schema["properties"]["mode"]["enum"] == values
