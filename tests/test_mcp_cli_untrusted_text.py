"""Text from an MCP server or registry cannot send control codes to the terminal."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.config import MCPServerConfig
from gptme.mcp.registry import MCPServerInfo

# Set the clipboard, clear the screen, and go back over the line.
EVIL = "x\x1b]52;c;ZXZpbA==\x07\x1b[2J\r\x9b2Jy"


def _output(*args: str) -> str:
    result = CliRunner().invoke(main, ["mcp", *args])
    assert "\\x1b]52;c;ZXZpbA==\\x07" in result.output
    assert not set("\x1b\x07\r\x9b") & set(result.output)
    return result.output


@pytest.fixture
def client(mocker) -> Mock:
    config = Mock(user=None, project=None, chat=None)
    config.mcp.enabled = True
    config.mcp.servers = [MCPServerConfig(name="s", command="server")]
    mocker.patch("gptme.cli.cmd_mcp.Config.from_workspace", return_value=config)
    mocker.patch("gptme.cli.cmd_mcp.get_imported_servers", return_value=[])
    client = Mock(failed_server_output="", failed_server_log=None)
    mocker.patch("gptme.cli.cmd_mcp.MCPClient", return_value=client)
    return client


@pytest.mark.parametrize("command", [["list"], ["test", "s"]])
def test_tool_name(client: Mock, command: list[str]):
    tool = SimpleNamespace(name=EVIL, description="d", inputSchema={})
    client.connect.return_value = (SimpleNamespace(tools=[tool]), Mock())
    _output(*command)


@pytest.mark.parametrize("command", [["list"], ["info", "s"], ["test", "s"]])
def test_connection_error(client: Mock, command: list[str]):
    client.connect.side_effect = RuntimeError(f"refused\n{EVIL}")
    assert "refused\n" in _output(*command)


@pytest.fixture
def registry(mocker) -> Mock:
    registry = Mock()
    mocker.patch("gptme.mcp.registry.MCPRegistry", return_value=registry)
    mocker.patch("gptme.cli.cmd_mcp.MCPRegistry", return_value=registry, create=True)
    return registry


@pytest.mark.parametrize("field", ["name", "description", "repository"])
def test_registry_entry(client: Mock, registry: Mock, field: str):
    entry = MCPServerInfo(name="n", description="d")
    setattr(entry, field, EVIL)
    registry.search_all.return_value = [entry]
    registry.get_server_details.return_value = entry
    _output("search", "n")
    _output("info", "unknown")


def test_registry_error(client: Mock, registry: Mock):
    registry.search_all.side_effect = RuntimeError(EVIL)
    registry.get_server_details.side_effect = RuntimeError(EVIL)
    _output("search", "n")
    _output("info", "unknown")
