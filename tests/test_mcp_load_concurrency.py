"""Concurrency of dynamic MCP server loads (gptme/gptme#5985)."""

import threading
from unittest.mock import MagicMock, patch

import pytest

from gptme.config import Config, MCPConfig, MCPServerConfig
from gptme.tools.mcp_adapter import (
    _dynamic_server_tool_names,
    _dynamic_servers,
    load_mcp_server,
)


@pytest.fixture(autouse=True)
def clear_mcp_state():
    from gptme.tools import clear_tools

    _dynamic_servers.clear()
    _dynamic_server_tool_names.clear()
    clear_tools()
    yield
    _dynamic_servers.clear()
    _dynamic_server_tool_names.clear()
    clear_tools()


def _config() -> Config:
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[MCPServerConfig(name="test-server", enabled=True, command="cmd")],
    )
    return config


def _tools() -> MagicMock:
    tool = MagicMock()
    tool.name = "test_tool"
    tool.description = "A test tool"
    tool.inputSchema = {"type": "object", "properties": {}}
    tool.annotations = None
    tools = MagicMock()
    tools.tools = [tool]
    return tools


def test_concurrent_load_of_same_name_starts_one_client():
    """Overlapping loads must not leave an overwritten client open."""
    connected = (_tools(), MagicMock())
    first_connecting = threading.Event()
    release_first = threading.Event()
    created: list[MagicMock] = []

    def make_client(*args, **kwargs):
        client = MagicMock()
        client.connect.return_value = connected
        if not created:

            def slow_connect(name):
                first_connecting.set()
                assert release_first.wait(5)
                return connected

            client.connect.side_effect = slow_connect
        created.append(client)
        return client

    results: list[str] = []
    with (
        patch("gptme.tools.mcp_adapter.get_config", return_value=_config()),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.client.MCPClient", side_effect=make_client),
    ):
        first = threading.Thread(
            target=lambda: results.append(load_mcp_server("test-server"))
        )
        second = threading.Thread(
            target=lambda: results.append(load_mcp_server("test-server"))
        )
        first.start()
        assert first_connecting.wait(5)
        second.start()
        second.join(0.2)  # unserialized, the second load connects and publishes here
        release_first.set()
        first.join(5)
        second.join(5)

    assert not first.is_alive() and not second.is_alive()
    assert len(created) == 1, "second load started a client that was never needed"
    assert _dynamic_servers["test-server"] is created[0]
    created[0].close.assert_not_called()
    assert sorted(r.split(" ")[0] for r in results) == ["Server", "Successfully"]
    assert "already loaded" in next(r for r in results if r.startswith("Server"))
