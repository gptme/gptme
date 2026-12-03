"""Bounds on untrusted MCP tool and parameter metadata.

Regression for gptme#5551: each tool description was capped on its own, so a
server with many tools could still add an unbounded amount of text to every
request. Parameter descriptions and enum values were copied from the server's
``inputSchema`` straight into native tool schemas without any bound.
"""

import json
from typing import Any

from mcp.types import ListToolsResult, Tool

from gptme.config import Config, MCPConfig, MCPServerConfig
from gptme.llm.utils import parameters2dict
from gptme.tools.base import MAX_TOOL_DESCRIPTION_LENGTH, Parameter, ToolSpec
from gptme.tools.mcp_adapter import _build_tool_specs_for_server

# The limits the regression expects. They are intentionally not imported from
# the new helpers so the test observes the produced values, not the constants.
SERVER_DESCRIPTION_BUDGET = MAX_TOOL_DESCRIPTION_LENGTH * 16
PARAMETER_DESCRIPTION_LIMIT = MAX_TOOL_DESCRIPTION_LENGTH
ENUM_VALUE_LIMIT = 100
ENUM_JSON_LIMIT = 4096
ENUM_STRING_LIMIT = 256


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
            description="D" * 5000,
            inputSchema={"type": "object", "properties": {}},
        )
        for i in range(20)
    ]

    specs = _build(tools)

    total = sum(len(spec.desc) for spec in specs)
    assert total > 0
    assert total <= SERVER_DESCRIPTION_BUDGET
    assert all(len(spec.desc) <= MAX_TOOL_DESCRIPTION_LENGTH for spec in specs)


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
    assert param.enum is not None
    assert len(param.enum) <= ENUM_VALUE_LIMIT

    schema: dict[str, Any] = parameters2dict(specs[0].parameters)
    prop = schema["properties"]["value"]
    assert len(prop["description"]) <= PARAMETER_DESCRIPTION_LIMIT
    assert len(prop["enum"]) <= ENUM_VALUE_LIMIT
    assert len(json.dumps(prop["enum"])) <= ENUM_JSON_LIMIT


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
    assert len(prop["enum"]) <= ENUM_VALUE_LIMIT
    assert len(json.dumps(prop["enum"])) <= ENUM_JSON_LIMIT
    assert all(len(value) <= ENUM_STRING_LIMIT for value in prop["enum"])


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
