"""Tests for the MCP-related gptme-util CLI commands."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import click
import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.mcp.client import MCPClient


@pytest.fixture
def mock_config(mocker):
    """Mock configuration with MCP settings."""
    config = Mock()
    config.user = None
    config.project = None
    config.chat = None
    config.mcp.enabled = True
    config.mcp.servers = []
    mocker.patch("gptme.cli.cmd_mcp.Config.from_workspace", return_value=config)
    return config


@pytest.fixture
def mock_mcp_client(mocker):
    """Mock MCPClient for connection testing."""
    client_mock = Mock()
    client_mock.failed_server_output = ""  # the real client's default
    mocker.patch("gptme.cli.cmd_mcp.MCPClient", return_value=client_mock)
    return client_mock


@pytest.fixture
def mock_registry(mocker):
    """Mock MCPRegistry for search and info commands."""
    registry_mock = Mock()
    mocker.patch("gptme.mcp.registry.MCPRegistry", return_value=registry_mock)
    return registry_mock


class TestMCPList:
    """Tests for 'mcp list' command."""

    def test_mcp_disabled(self, mock_config):
        """Test when MCP is disabled."""
        mock_config.mcp.enabled = False
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "MCP is disabled" in result.output

    def test_no_servers_configured(self, mock_config):
        """Test when no servers are configured."""
        mock_config.mcp.servers = []
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "No MCP servers configured" in result.output

    def test_list_disabled_server(self, mock_config):
        """Test listing a disabled server."""
        server = Mock()
        server.name = "test-server"
        server.enabled = False
        server.is_http = False
        mock_config.mcp.servers = [server]

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "test-server" in result.output
        assert "Disabled" in result.output

    def test_list_connected_server(self, mock_config, mock_mcp_client):
        """Test listing a server with successful connection."""
        server = Mock()
        server.name = "test-server"
        server.enabled = True
        server.is_http = False
        mock_config.mcp.servers = [server]

        # Mock successful connection
        tools_mock = Mock()
        tool1 = Mock()
        tool1.name = "tool1"
        tool2 = Mock()
        tool2.name = "tool2"
        tools_mock.tools = [tool1, tool2]
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "test-server" in result.output
        assert "Connected" in result.output
        assert "2 tools available" in result.output
        assert "tool1" in result.output

    def test_list_connection_failure(self, mock_config, mock_mcp_client):
        """Test listing a server with connection failure."""
        server = Mock()
        server.name = "test-server"
        server.enabled = True
        server.is_http = False
        mock_config.mcp.servers = [server]

        # Mock connection failure
        mock_mcp_client.connect.side_effect = Exception("Connection refused")

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "test-server" in result.output
        assert "Connection failed" in result.output
        assert "Connection refused" in result.output

    def test_list_http_server(self, mock_config, mock_mcp_client):
        """Test listing an HTTP server."""
        server = Mock()
        server.name = "http-server"
        server.enabled = True
        server.is_http = True
        mock_config.mcp.servers = [server]

        tools_mock = Mock()
        tools_mock.tools = []
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "http-server" in result.output
        assert "HTTP" in result.output

    def test_list_multiple_servers(self, mock_config, mock_mcp_client):
        """Test listing multiple servers with mixed states."""
        server1 = Mock()
        server1.name = "enabled-server"
        server1.enabled = True
        server1.is_http = False

        server2 = Mock()
        server2.name = "disabled-server"
        server2.enabled = False
        server2.is_http = False

        mock_config.mcp.servers = [server1, server2]

        tools_mock = Mock()
        tools_mock.tools = []
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "2 MCP server(s)" in result.output
        assert "enabled-server" in result.output
        assert "disabled-server" in result.output

    def test_list_many_tools(self, mock_config, mock_mcp_client):
        """Test listing server with many tools (shows truncation)."""
        server = Mock()
        server.name = "test-server"
        server.enabled = True
        server.is_http = False
        mock_config.mcp.servers = [server]

        # Create 5 tools
        tools_mock = Mock()
        # Create tools with .name attribute
        tools = []
        for i in range(5):
            tool = Mock()
            tool.name = f"tool{i}"
            tools.append(tool)
        tools_mock.tools = tools
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "5 tools available" in result.output
        assert "+2 more" in result.output  # Shows first 3, then "+2 more"

    def test_list_json_empty(self, mock_config, mock_mcp_client):
        """JSON listing with no servers is empty arrays, not a status string."""
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list", "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data == {"enabled": True, "servers": [], "imported": []}
        mock_mcp_client.connect.assert_not_called()

    def test_list_json_configured_and_imported(
        self, mock_config, mock_mcp_client, mocker
    ):
        """JSON listing includes both origins and does not connect."""
        from gptme.config import MCPServerConfig
        from gptme.mcp.imports import ImportedServer

        server = Mock()
        server.name = "local-fs"
        server.enabled = True
        server.is_http = False
        mock_config.mcp.servers = [server]

        imported = ImportedServer(
            config=MCPServerConfig(
                name="roam",
                enabled=False,
                command="npx",
                args=["-y", "mcp-roam"],
                env={"ROAM_TOKEN": "supersecret-token-value"},
                url="https://user:hunter2@example.com/mcp",
            ),
            client="claude-code",
            source="Claude Code (user, ~/.claude.json)",
        )
        mocker.patch("gptme.cli.cmd_mcp.get_imported_servers", return_value=[imported])

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list", "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["enabled"] is True
        assert data["servers"] == [
            {
                "name": "local-fs",
                "type": "stdio",
                "enabled": True,
                "origin": "configured",
                "sources": [],
            }
        ]
        assert data["imported"] == [
            {
                "name": "roam",
                "type": "http",
                "origin": "imported",
                "client": "claude-code",
                "source": "Claude Code (user, ~/.claude.json)",
            }
        ]
        blob = result.output
        assert "supersecret-token-value" not in blob
        assert "hunter2" not in blob
        assert "npx" not in blob
        assert "mcp-roam" not in blob
        assert "example.com" not in blob
        mock_mcp_client.connect.assert_not_called()

    def test_list_json_when_mcp_disabled(self, mock_config, mock_mcp_client, mocker):
        """Disabled MCP still lists imported servers in JSON."""
        from gptme.config import MCPServerConfig
        from gptme.mcp.imports import ImportedServer

        mock_config.mcp.enabled = False
        mocker.patch(
            "gptme.cli.cmd_mcp.get_imported_servers",
            return_value=[
                ImportedServer(
                    config=MCPServerConfig(name="roam", command="roam-mcp"),
                    client="codex",
                    source="Codex (~/.codex/config.toml)",
                )
            ],
        )
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list", "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["enabled"] is False
        assert data["imported"][0]["name"] == "roam"
        assert data["imported"][0]["client"] == "codex"
        mock_mcp_client.connect.assert_not_called()

    def test_list_text_when_mcp_disabled_with_imports(
        self, mock_config, mock_mcp_client, mocker
    ):
        """The non-JSON listing still shows imported servers when MCP is off."""
        from gptme.config import MCPServerConfig
        from gptme.mcp.imports import ImportedServer

        mock_config.mcp.enabled = False
        mocker.patch(
            "gptme.cli.cmd_mcp.get_imported_servers",
            return_value=[
                ImportedServer(
                    config=MCPServerConfig(name="roam", command="roam-mcp"),
                    client="codex",
                    source="Codex (~/.codex/config.toml)",
                )
            ],
        )
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "MCP is disabled" in result.output
        assert "1 server(s) available from other MCP clients" in result.output
        assert "roam" in result.output
        mock_mcp_client.connect.assert_not_called()

    def test_list_text_no_configured_with_imports(
        self, mock_config, mock_mcp_client, mocker
    ):
        """The non-JSON listing shows imported servers with none configured."""
        from gptme.config import MCPServerConfig
        from gptme.mcp.imports import ImportedServer

        mock_config.mcp.servers = []
        mocker.patch(
            "gptme.cli.cmd_mcp.get_imported_servers",
            return_value=[
                ImportedServer(
                    config=MCPServerConfig(name="roam", command="roam-mcp"),
                    client="codex",
                    source="Codex (~/.codex/config.toml)",
                )
            ],
        )
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "list"])
        assert result.exit_code == 0
        assert "No MCP servers configured" in result.output
        assert "1 server(s) available from other MCP clients" in result.output
        mock_mcp_client.connect.assert_not_called()


class TestMCPTest:
    """Tests for 'mcp test' command."""

    def test_mcp_disabled(self, mock_config):
        """Test when MCP is disabled."""
        mock_config.mcp.enabled = False
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "test", "test-server"])
        assert result.exit_code == 1
        assert "MCP is disabled" in result.output

    def test_server_not_found(self, mock_config):
        """Test when server is not in config."""
        mock_config.mcp.servers = []
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "test", "nonexistent"])
        assert result.exit_code == 1
        assert "not found in config" in result.output

    def test_server_disabled(self, mock_config):
        """Test when server is disabled."""
        server = Mock()
        server.name = "test-server"
        server.enabled = False
        mock_config.mcp.servers = [server]

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "test", "test-server"])
        assert result.exit_code == 1
        assert "is disabled" in result.output

    def test_successful_connection(self, mock_config, mock_mcp_client):
        """Test successful connection to server."""
        server = Mock()
        server.name = "test-server"
        server.enabled = True
        server.is_http = False
        mock_config.mcp.servers = [server]

        # Mock successful connection with tools
        tools_mock = Mock()
        tool1 = Mock()
        tool1.name = "tool1"
        tool1.description = "First tool"
        tool2 = Mock()
        tool2.name = "tool2"
        tool2.description = None  # No description
        tools_mock.tools = [tool1, tool2]
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "test", "test-server"])
        assert result.exit_code == 0
        assert "Testing test-server" in result.output
        assert "Connected successfully" in result.output
        assert "tool1: First tool" in result.output
        assert "tool2: No description" in result.output

    def test_connection_failure(self, mock_config, mock_mcp_client):
        """Test connection failure."""
        server = Mock()
        server.name = "test-server"
        server.enabled = True
        server.is_http = False
        mock_config.mcp.servers = [server]

        mock_mcp_client.connect.side_effect = Exception("Connection timeout")

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "test", "test-server"])
        assert result.exit_code == 1
        assert "Connection failed" in result.output
        assert "Connection timeout" in result.output

    def test_http_server_type(self, mock_config, mock_mcp_client):
        """Test that HTTP server type is shown."""
        server = Mock()
        server.name = "http-server"
        server.enabled = True
        server.is_http = True
        mock_config.mcp.servers = [server]

        tools_mock = Mock()
        tools_mock.tools = []
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "test", "http-server"])
        assert result.exit_code == 0
        assert "HTTP" in result.output


class TestMCPInfo:
    """Tests for 'mcp info' command."""

    def test_local_configured_server(self, mock_config, mock_mcp_client):
        """Test info for locally configured server."""
        server = Mock()
        server.name = "test-server"
        server.enabled = True
        server.is_http = False
        server.command = "python"
        server.args = ["server.py", "--port", "8080"]
        server.env = {"KEY": "value"}
        mock_config.mcp.servers = [server]

        # Mock successful connection
        tools_mock = Mock()
        tools_mock.tools = [Mock(), Mock()]
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "test-server"])
        assert result.exit_code == 0
        assert "MCP Server: test-server" in result.output
        assert "Type: stdio" in result.output
        assert "Enabled: ✅" in result.output
        assert "Command: python" in result.output
        assert "Args: server.py --port 8080" in result.output
        assert "Environment: 1 variables" in result.output
        assert "Connected" in result.output

    def test_local_sse_server_shows_transport(self, mock_config, mock_mcp_client):
        """SSE servers are labelled so `mcp info` shows the transport in use."""
        from gptme.config import MCPServerConfig

        for transport, url, expected in [
            ("", "http://localhost:8080/sse", "Type: HTTP (SSE)"),
            ("sse", "http://localhost:8080/events", "Type: HTTP (SSE)"),
            ("", "http://localhost:8080/mcp", "Type: HTTP\n"),
        ]:
            server = MCPServerConfig(name="s", url=url, transport=transport)
            mock_config.mcp.servers = [server]
            tools_mock = Mock()
            tools_mock.tools = []
            mock_mcp_client.connect.return_value = (tools_mock, Mock())

            result = CliRunner().invoke(main, ["mcp", "info", "s"])

            assert result.exit_code == 0, result.output
            assert expected in result.output, result.output

    def test_local_malformed_url_does_not_crash(self, mock_config, mock_mcp_client):
        """A malformed URL must not crash `mcp info` when choosing the type label."""
        from gptme.config import MCPServerConfig

        server = MCPServerConfig(name="s", url="https://[2001:db8::1/mcp")
        mock_config.mcp.servers = [server]
        tools_mock = Mock()
        tools_mock.tools = []
        mock_mcp_client.connect.return_value = (tools_mock, Mock())

        result = CliRunner().invoke(main, ["mcp", "info", "s"])

        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "Type: HTTP\n" in result.output, result.output

    def test_local_http_server(self, mock_config, mock_mcp_client):
        """Test info for locally configured HTTP server."""
        server = Mock()
        server.name = "http-server"
        server.enabled = True
        server.is_http = True
        server.is_sse = False  # real MCPServerConfig returns a plain bool
        server.url = "http://localhost:8080"
        server.headers = {"Authorization": "Bearer token"}
        mock_config.mcp.servers = [server]

        tools_mock = Mock()
        tools_mock.tools = []
        session_mock = Mock()
        mock_mcp_client.connect.return_value = (tools_mock, session_mock)

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "http-server"])
        assert result.exit_code == 0
        assert "Type: HTTP\n" in result.output, result.output
        assert "URL: http://localhost:8080" in result.output
        assert "Headers: 1 configured" in result.output
        server.env = {}

    def test_http_server_url_is_redacted(self, mock_config, mock_mcp_client):
        """Info must not echo URL credentials or query values to the terminal."""
        server = Mock()
        server.name = "http-server"
        server.enabled = False
        server.is_http = True
        server.is_sse = False
        server.url = "https://user:secret@example.com/mcp?token=hunter2"
        server.headers = {}
        mock_config.mcp.servers = [server]

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "http-server"])
        assert result.exit_code == 0
        assert "URL: https://example.com/mcp?token=" in result.output
        assert "secret" not in result.output
        assert "hunter2" not in result.output

    def test_local_disabled_server(self, mock_config):
        """Test info for disabled local server."""
        server = Mock()
        server.name = "test-server"
        server.enabled = False
        server.is_http = False
        server.command = "python"
        server.args = []
        server.env = {}
        mock_config.mcp.servers = [server]

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "test-server"])
        assert result.exit_code == 0
        assert "Enabled: ❌" in result.output
        # Should not test connection for disabled server
        assert "Testing connection" not in result.output

    def test_local_connection_failure(self, mock_config, mock_mcp_client):
        """Test info when local server connection fails."""
        server = Mock()
        server.name = "test-server"
        server.enabled = True
        server.is_http = False
        server.command = "python"
        server.args = []
        server.env = {}
        mock_config.mcp.servers = [server]

        mock_mcp_client.connect.side_effect = Exception("Connection failed")

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "test-server"])
        assert result.exit_code == 0
        assert "Connection failed" in result.output

    def test_registry_search_success(self, mock_config, mock_registry, mocker):
        """Test info searches registry when not found locally."""
        mock_config.mcp.servers = []

        # Mock registry search
        registry_server = {"name": "registry-server", "description": "From registry"}
        mock_registry.get_server_details.return_value = registry_server

        # Mock format function
        mocker.patch(
            "gptme.mcp.registry.format_server_details",
            return_value="Formatted server details",
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "registry-server"])
        assert result.exit_code == 0
        assert "not configured locally" in result.output
        assert "Searching registries" in result.output
        assert "Formatted server details" in result.output

    def test_registry_search_not_found(self, mock_config, mock_registry):
        """Test info when server not found in registry either."""
        mock_config.mcp.servers = []
        mock_registry.get_server_details.return_value = None

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "nonexistent"])
        assert result.exit_code == 1
        assert "not found in registries either" in result.output
        assert "Try searching" in result.output

    def test_registry_search_error(self, mock_config, mock_registry):
        """Test info when registry search fails."""
        mock_config.mcp.servers = []
        mock_registry.get_server_details.side_effect = Exception("Network error")

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "info", "test"])
        assert result.exit_code == 1
        assert "Registry search failed" in result.output


class TestMCPSearch:
    """Tests for 'mcp search' command."""

    def test_search_all_registries(self, mock_registry, mocker):
        """Test search across all registries."""
        results = [
            {"name": "server1", "description": "First"},
            {"name": "server2", "description": "Second"},
        ]
        mock_registry.search_all.return_value = results

        mocker.patch(
            "gptme.mcp.registry.format_server_list",
            return_value="Formatted results",
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "search", "test"])
        assert result.exit_code == 0
        assert "Searching all registries" in result.output
        assert "Formatted results" in result.output
        mock_registry.search_all.assert_called_once_with("test", 10)

    def test_search_official_registry(self, mock_registry, mocker):
        """Test search in official registry only."""
        results = [{"name": "official-server"}]
        mock_registry.search_official_registry.return_value = results

        mocker.patch(
            "gptme.mcp.registry.format_server_list",
            return_value="Official results",
        )

        runner = CliRunner()
        result = runner.invoke(
            main, ["mcp", "search", "--registry", "official", "test"]
        )
        assert result.exit_code == 0
        assert "Searching official registry" in result.output
        mock_registry.search_official_registry.assert_called_once_with("test", 10)

    def test_search_mcp_so_registry(self, mock_registry, mocker):
        """Test search in mcp.so registry."""
        results = [{"name": "mcp-server"}]
        mock_registry.search_mcp_so.return_value = results

        mocker.patch(
            "gptme.mcp.registry.format_server_list",
            return_value="MCP.so results",
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "search", "-r", "mcp.so", "test"])
        assert result.exit_code == 0
        assert "Searching mcp.so registry" in result.output
        mock_registry.search_mcp_so.assert_called_once_with("test", 10)

    def test_search_with_limit(self, mock_registry, mocker):
        """Test search with custom limit."""
        results: list[dict] = []
        mock_registry.search_all.return_value = results

        mocker.patch("gptme.mcp.registry.format_server_list", return_value="")

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "search", "-n", "5", "test"])
        assert result.exit_code == 0
        mock_registry.search_all.assert_called_once_with("test", 5)

    def test_search_no_results(self, mock_registry):
        """Test search with no results."""
        mock_registry.search_all.return_value = []

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "search", "nonexistent"])
        assert result.exit_code == 0
        assert "No servers found" in result.output

    def test_search_empty_query(self, mock_registry, mocker):
        """Test search with empty query (lists all)."""
        results = [{"name": "server1"}, {"name": "server2"}]
        mock_registry.search_all.return_value = results

        mocker.patch(
            "gptme.mcp.registry.format_server_list",
            return_value="All servers",
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "search"])
        assert result.exit_code == 0
        assert "All servers" in result.output

    def test_search_error(self, mock_registry):
        """Test search when registry fails."""
        mock_registry.search_all.side_effect = Exception("Network timeout")

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "search", "test"])
        assert result.exit_code == 1
        assert "Search failed" in result.output
        assert "Network timeout" in result.output


class TestMCPServe:
    """Tests for 'mcp serve' command."""

    def test_serve_help(self):
        """Test that mcp serve --help shows expected options."""
        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "serve", "--help"])
        assert result.exit_code == 0
        assert "--tools" in result.output
        assert "--workspace" in result.output
        assert "--log-level" in result.output

    def test_serve_launches_server(self, mocker):
        """Test that mcp serve creates and starts a GptmeMCPServer."""
        mock_server = Mock()
        mock_create = mocker.patch(
            "gptme.mcp.server.GptmeMCPServer", return_value=mock_server
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "serve"])
        assert result.exit_code == 0
        mock_create.assert_called_once()
        mock_server.serve_stdio.assert_called_once()

    def test_serve_with_tools(self, mocker):
        """Test that --tools are parsed and passed to the server."""
        mock_server = Mock()
        mock_create = mocker.patch(
            "gptme.mcp.server.GptmeMCPServer", return_value=mock_server
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "serve", "--tools", "shell,ipython"])
        assert result.exit_code == 0
        mock_create.assert_called_once_with(
            tool_names=["shell", "ipython"], workspace=None
        )

    def test_serve_with_agent_profile(self, mocker):
        """Test that --profile agent exposes the coding-agent tool set."""
        mock_server = Mock()
        mock_create = mocker.patch(
            "gptme.mcp.server.GptmeMCPServer", return_value=mock_server
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "serve", "--profile", "agent"])
        assert result.exit_code == 0
        mock_create.assert_called_once_with(
            tool_names=["ask_model", "search_chats"], workspace=None
        )

    def test_serve_with_workspace(self, mocker, tmp_path):
        """Test that --workspace is passed to the server."""
        mock_server = Mock()
        mock_create = mocker.patch(
            "gptme.mcp.server.GptmeMCPServer", return_value=mock_server
        )

        runner = CliRunner()
        result = runner.invoke(main, ["mcp", "serve", "--workspace", str(tmp_path)])
        assert result.exit_code == 0
        mock_create.assert_called_once_with(tool_names=None, workspace=str(tmp_path))


@pytest.mark.parametrize(
    "command", [["list"], ["test", "project-time"], ["info", "project-time"]]
)
@pytest.mark.parametrize("approve", [True, False, None])
def test_mcp_commands_load_workspace_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: list[str],
    approve: bool | None,
) -> None:
    """Load real user/project TOML, mocking only the external connection."""
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    user_config = user_dir / "config.toml"
    user_config.write_text("[mcp]\nenabled = false\n", encoding="utf-8")
    monkeypatch.setattr("gptme.config.user.config_path", str(user_config))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "gptme.toml").write_text(
        "[mcp]\nenabled = true\n\n[[mcp.servers]]\n"
        'name = "project-time"\ncommand = "project-server"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(workspace)
    connected = []
    events: list[str] = []
    real_confirm = click.confirm

    def track_confirm(*args, **kwargs):
        events.append("confirm")
        return real_confirm(*args, **kwargs)

    monkeypatch.setattr("gptme.cli.cmd_mcp.click.confirm", track_confirm)

    def connect(client: MCPClient, server_name: str) -> tuple[SimpleNamespace, None]:
        assert client.config.project is not None
        assert client.config.mcp.enabled
        events.append("connect")
        connected.append(server_name)
        return SimpleNamespace(tools=[]), None

    monkeypatch.setattr(MCPClient, "connect", connect)
    # No registry lookup is needed for a locally configured project server.
    monkeypatch.setattr(
        "gptme.mcp.registry.MCPRegistry.get_server_details",
        lambda *_: pytest.fail("project server was mistaken for a registry server"),
    )
    answer = "" if approve is None else ("y\n" if approve else "n\n")
    result = CliRunner().invoke(main, ["mcp", *command], input=answer)
    assert result.exit_code == (1 if command[0] == "test" and not approve else 0), (
        result.output
    )
    assert "project-time" in result.output
    assert "project-server" in result.output
    assert "Connect to project MCP server" in result.output
    if approve:
        assert "Connected" in result.output
        assert connected == ["project-time"]
        # The prompt must precede the connection, not just appear somewhere.
        assert events == ["confirm", "connect"]
    else:
        assert "not approved" in result.output
        assert connected == []
        assert events == ["confirm"]


def test_mcp_info_names_the_layer_that_supplied_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project entry replaces a same-named user entry whole; info says so."""
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    user_config = user_dir / "config.toml"
    user_config.write_text(
        '[mcp]\nenabled = true\n\n[[mcp.servers]]\nname = "shared"\n'
        'command = "user-server"\nargs = ["--user-flag"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("gptme.config.user.config_path", str(user_config))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "gptme.toml").write_text(
        '[[mcp.servers]]\nname = "shared"\ncommand = "project-server"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(
        MCPClient, "connect", lambda *_: pytest.fail("declined connection ran")
    )

    result = CliRunner().invoke(main, ["mcp", "info", "shared"], input="n\n")

    assert result.exit_code == 0, result.output
    assert "Command: project-server" in result.output
    # The user entry's args are not merged into the winning project entry.
    assert "--user-flag" not in result.output
    assert "Source: project config (gptme.toml)" in result.output
    assert "Overrides: user config (" in result.output
    assert "config.toml), replaced whole (fields not merged)" in result.output


def test_mcp_info_single_layer_has_no_overrides_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_config = tmp_path / "config.toml"
    user_config.write_text(
        '[mcp]\nenabled = true\n\n[[mcp.servers]]\nname = "solo"\n'
        'command = "user-server"\nenabled = false\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("gptme.config.user.config_path", str(user_config))
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(main, ["mcp", "info", "solo"])

    assert result.exit_code == 0, result.output
    assert "Source: user config (" in result.output
    assert "Overrides:" not in result.output


def test_display_target_redacts_url_credentials() -> None:
    """Confirmation targets must not echo credentials embedded in a URL."""
    from gptme.cli.cmd_mcp import _display_target
    from gptme.config import MCPServerConfig

    with_creds = MCPServerConfig(
        name="project-http", url="https://user:secret@example.com:8443/mcp"
    )
    assert _display_target(with_creds) == "https://example.com:8443/mcp"

    plain = MCPServerConfig(name="project-http", url="https://example.com/mcp")
    assert _display_target(plain) == "https://example.com/mcp"


def test_display_target_survives_malformed_url() -> None:
    """An unparseable URL (unmatched IPv6 bracket) must not abort diagnostics."""
    from gptme.cli.cmd_mcp import _display_target
    from gptme.config import MCPServerConfig

    server = MCPServerConfig(name="project-http", url="https://[2001:db8::1/mcp")
    assert _display_target(server) == "<unparseable URL>"


def test_display_target_redacts_all_query_parameter_values() -> None:
    """Any query value can be a credential, so every value is masked."""
    from gptme.cli.cmd_mcp import _display_target
    from gptme.config import MCPServerConfig

    server = MCPServerConfig(
        name="project-http",
        url="https://example.com/mcp?api_key=secret&transport=sse",
    )
    # Even the non-credential-looking value is masked: names are kept, values
    # are not trusted, so an unconventional credential name (e.g. ``?sig=``)
    # cannot slip through.
    assert _display_target(server) == (
        "https://example.com/mcp?api_key=***&transport=***"
    )

    # Userinfo and query values can appear together; both are masked.
    both = MCPServerConfig(
        name="project-http",
        url="https://user:secret@example.com/mcp?token=topsecret",
    )
    assert _display_target(both) == "https://example.com/mcp?token=***"


def test_display_target_redacts_fragment_parameter_value() -> None:
    """A credential in the fragment must be masked as well."""
    from gptme.cli.cmd_mcp import _display_target
    from gptme.config import MCPServerConfig

    server = MCPServerConfig(
        name="project-http",
        url="https://example.com/mcp#access_token=secret",
    )
    assert _display_target(server) == "https://example.com/mcp#access_token=***"


def test_display_target_preserves_ipv6_brackets() -> None:
    """An IPv6 host must stay bracketed or the rebuilt URL is ambiguous/wrong."""
    from gptme.cli.cmd_mcp import _display_target
    from gptme.config import MCPServerConfig

    server = MCPServerConfig(
        name="project-http",
        url="https://user:secret@[2001:db8::1]:8443/mcp",
    )
    assert _display_target(server) == "https://[2001:db8::1]:8443/mcp"


def test_display_target_handles_invalid_port() -> None:
    """A non-numeric port must not raise and must stay in the displayed target.

    The user is approving the exact URL the client will use, so the malformed
    port text must not silently disappear from the confirmation prompt.
    """
    from gptme.cli.cmd_mcp import _display_target
    from gptme.config import MCPServerConfig

    server = MCPServerConfig(
        name="project-http",
        url="https://user:secret@example.com:abc/mcp",
    )
    assert _display_target(server) == "https://example.com:abc/mcp"


def test_display_target_shows_stdio_command() -> None:
    """Stdio targets are shown verbatim so the approved command is visible."""
    from gptme.cli.cmd_mcp import _display_target
    from gptme.config import MCPServerConfig

    server = MCPServerConfig(name="project-stdio", command="python", args=["-m", "srv"])
    assert _display_target(server) == "python -m srv"


def test_redact_url_is_shared_with_display_target() -> None:
    """The conversational tool and the CLI use the same redaction policy."""
    from gptme.mcp.display import redact_url

    url = "https://user:pw@example.com/mcp?token=abc#frag=xyz"
    assert redact_url(url) == "https://example.com/mcp?token=***#frag=***"
    # a part without "=" may be the credential itself
    assert (
        redact_url("https://example.com/mcp?sekrit#sekrit")
        == "https://example.com/mcp?***#***"
    )
    assert (
        redact_url("https://example.com/mcp?a=1&sekrit")
        == "https://example.com/mcp?a=***&***"
    )
    assert redact_url(None) == ""
    assert redact_url("https://[::1/mcp") == "<unparseable URL>"
