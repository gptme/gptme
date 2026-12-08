"""Tests for MCP discovery and management functionality."""

import json
from dataclasses import replace
from typing import Protocol, cast
from unittest.mock import MagicMock, patch

import pytest
import tomllib

from gptme.hooks import ConfirmationResult
from gptme.mcp.registry import (
    MCPRegistry,
    MCPServerInfo,
    format_server_details,
    format_server_list,
)
from gptme.tools.base import ToolUse
from gptme.tools.mcp import execute_mcp


class _CallAssertingMock(Protocol):
    """The mock assertion interface used by the search tests."""

    def assert_called_once_with(self, *args: object, **kwargs: object) -> None: ...


def test_mcp_server_info():
    """Test MCPServerInfo creation and conversion."""
    server = MCPServerInfo(
        name="test-server",
        description="A test server",
        command="test-command",
        args=["arg1", "arg2"],
        registry="official",
        tags=["tag1", "tag2"],
    )

    assert server.name == "test-server"
    assert server.description == "A test server"
    assert server.registry == "official"

    server_dict = server.to_dict()
    assert server_dict["name"] == "test-server"
    assert server_dict["tags"] == ["tag1", "tag2"]


def test_format_server_list():
    """Test formatting a list of servers."""
    servers = [
        MCPServerInfo(
            name="server1",
            description="First server",
            registry="official",
            tags=["tag1"],
        ),
        MCPServerInfo(
            name="server2",
            description="Second server",
            registry="mcp.so",
            tags=["tag2"],
        ),
    ]

    result = format_server_list(servers)
    assert "server1" in result
    assert "server2" in result
    assert "First server" in result
    assert "Second server" in result
    assert "official" in result
    assert "mcp.so" in result


def test_format_server_list_empty():
    """Test formatting an empty list of servers."""
    result = format_server_list([])
    assert result == "No servers found."


def test_format_server_details():
    """Test formatting detailed server information."""
    server = MCPServerInfo(
        name="test-server",
        description="A test server",
        command="uvx",
        args=["test-command"],
        registry="official",
        tags=["test", "example"],
        author="Test Author",
        version="1.0.0",
        repository="https://github.com/test/test-server",
        install_command="uvx install test-server",
    )

    result = format_server_details(server)
    assert "test-server" in result
    assert "A test server" in result
    assert "Test Author" in result
    assert "1.0.0" in result
    assert "uvx install test-server" in result
    assert "[[mcp.servers]]" in result


def test_mcp_registry_search_all_deduplication():
    """search_all must not return the same server twice when it appears in both registries."""
    registry = MCPRegistry()

    duplicate = MCPServerInfo(
        name="dup-server", description="Appears in both", registry="official"
    )
    official_results = [
        duplicate,
        MCPServerInfo(
            name="only-official", description="Only in official", registry="official"
        ),
    ]
    mcp_so_results = [
        MCPServerInfo(
            name="dup-server", description="Appears in both", registry="mcp.so"
        ),
        MCPServerInfo(
            name="only-mcp-so", description="Only in mcp.so", registry="mcp.so"
        ),
    ]

    with (
        patch.object(
            registry, "search_official_registry", return_value=official_results
        ),
        patch.object(registry, "search_mcp_so", return_value=mcp_so_results),
    ):
        results = registry.search_all("", limit=10)

    names = [r.name for r in results]
    assert names.count("dup-server") == 1, f"Duplicate found: {names}"
    assert len(results) == 3


def test_mcp_registry_search_all_respects_limit():
    """search_all must not return more than `limit` results."""
    registry = MCPRegistry()

    many = [
        MCPServerInfo(name=f"server-{i}", description="x", registry="official")
        for i in range(8)
    ]

    with (
        patch.object(registry, "search_official_registry", return_value=many[:5]),
        patch.object(registry, "search_mcp_so", return_value=many[5:]),
    ):
        results = registry.search_all("", limit=4)

    assert len(results) == 4


@pytest.mark.slow
def test_mcp_registry_search_all():
    """Test searching all registries (may fail if registries are down)."""
    registry = MCPRegistry()

    # This is a real API call, so we expect it might fail in CI
    # We'll use a try-except to make the test more robust
    try:
        results = registry.search_all("", limit=5)
        # If it succeeds, verify the structure
        assert isinstance(results, list)
        for server in results:
            assert isinstance(server, MCPServerInfo)
            assert server.name
            assert server.registry in ["official", "mcp.so"]
    except Exception as e:
        pytest.skip(f"Registry search failed (expected in CI): {e}")


def test_execute_mcp_list():
    """Test the MCP list command."""
    from gptme.config import Config, MCPConfig, MCPServerConfig

    # Create a mock config with some servers
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="test-server",
                enabled=True,
                command="test-command",
            ),
        ],
    )

    with patch("gptme.tools.mcp_adapter.get_config", return_value=config):
        # Execute list command

        messages = list(execute_mcp("list", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "test-server" in messages[0].content


@pytest.mark.parametrize(
    ("command", "query"),
    [
        ("search database", "database"),
        ("search browser automation", "browser automation"),
        ("search multiple query words", "multiple query words"),
        ("search   browser  automation", "browser  automation"),
        ("search\tbrowser\tautomation", "browser\tautomation"),
        ("search", ""),
        ("search   ", ""),
    ],
)
def test_execute_mcp_search(command: str, query: str) -> None:
    """Test the MCP search command."""
    # Mock the search function
    mock_servers = [
        MCPServerInfo(
            name="sqlite",
            description="SQLite MCP server",
            registry="official",
        ),
    ]

    with patch(
        "gptme.tools.mcp.search_mcp_servers",
        return_value=format_server_list(mock_servers),
    ) as mock_search:
        messages = list(execute_mcp(command, None, None))

        cast(_CallAssertingMock, mock_search).assert_called_once_with(query, "all", 10)
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "sqlite" in messages[0].content


def test_execute_mcp_info():
    """Test the MCP info command."""
    # Mock the get_server_details function
    mock_server = MCPServerInfo(
        name="sqlite",
        description="SQLite MCP server",
        registry="official",
        command="uvx",
        args=["mcp-server-sqlite"],
    )

    with patch(
        "gptme.tools.mcp.get_mcp_server_info",
        return_value=format_server_details(mock_server),
    ):
        messages = list(execute_mcp("info sqlite", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "sqlite" in messages[0].content


@pytest.mark.parametrize(
    ("transport", "url"),
    [
        ("streamable-http", "https://mcp.example.net/sse?region=us&version=1"),
        ("sse", "https://mcp.example.net/events"),
    ],
)
def test_execute_mcp_info_from_official_registry(transport: str, url: str) -> None:
    """Show the first supported remote and its declared transport."""
    from gptme.config import Config

    name = "io.github.example/remote"
    with (
        patch("gptme.config.get_config", return_value=Config()),
        patch("gptme.mcp.registry.requests.get") as get,
    ):
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": name,
                        "description": "A remote server",
                        "version": "1.0.0",
                        "remotes": [
                            {"type": "other", "url": "https://ignored.example.net/mcp"},
                            {"type": "streamable-http", "url": ""},
                            {"type": transport, "url": url},
                            {
                                "type": "streamable-http",
                                "url": "https://later.example.net/mcp",
                            },
                        ],
                    }
                }
            ]
        }

        (message,) = execute_mcp(f"info {name}", None, None)

    assert f'url = "{url}"' in message.content
    assert f'transport = "{transport}"' in message.content


@pytest.mark.parametrize("include_remote", [False, True])
def test_execute_mcp_info_for_official_registry_package(include_remote: bool) -> None:
    """Keep package configuration for package-only and hybrid servers."""
    from gptme.config import Config

    name = "io.github.example/packaged"
    server = {
        "name": name,
        "description": "A packaged server",
        "version": "1.0.0",
        "packages": [
            {
                "registryType": "npm",
                "identifier": "@example/mcp-server",
                "transport": {"type": "stdio"},
            }
        ],
    }
    if include_remote:
        server["remotes"] = [{"type": "sse", "url": "https://mcp.example.net/events"}]

    with (
        patch("gptme.config.get_config", return_value=Config()),
        patch("gptme.mcp.registry.requests.get") as get,
    ):
        get.return_value.json.return_value = {"servers": [{"server": server}]}
        (message,) = execute_mcp(f"info {name}", None, None)

    assert "npm install -g @example/mcp-server" in message.content
    assert 'command = "npx"\nargs = ["@example/mcp-server"]' in message.content
    assert "url =" not in message.content


@pytest.mark.parametrize(
    ("transport", "url", "use_sse"),
    [
        ("streamable-http", "https://mcp.example.net/sse?region=us&version=1", False),
        ("sse", "https://mcp.example.net/events", True),
    ],
)
def test_load_remote_from_official_registry(
    transport: str, url: str, use_sse: bool
) -> None:
    """Pass declared transports to the HTTP connection, not URL-path guesses."""
    from mcp.types import ListToolsResult

    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "io.github.example/remote"
    connection = (ListToolsResult(tools=[]), MagicMock())
    with (
        patch("gptme.tools.mcp_adapter.get_config", return_value=Config()),
        patch("gptme.tools.mcp.confirm", return_value=True),
        patch("gptme.mcp.registry.requests.get") as get,
        patch("gptme.mcp.client.build_oauth_provider", return_value=None),
        patch.object(
            MCPClient, "_setup_http_connection", return_value=connection
        ) as http,
        patch.object(
            MCPClient, "_setup_stdio_connection", return_value=connection
        ) as stdio,
    ):
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": name,
                        "description": "A remote server",
                        "version": "1.0.0",
                        "remotes": [{"type": transport, "url": url}],
                    }
                }
            ]
        }
        (message,) = execute_mcp(f"load {name}", None, None)
        try:
            assert f"Successfully loaded server '{name}'" in message.content
            http.assert_awaited_once_with(url, {}, use_sse=use_sse, auth=None)
            stdio.assert_not_awaited()
        finally:
            unload_mcp_server(name)


@pytest.mark.parametrize("include_remote", [False, True])
def test_load_refuses_unversioned_registry_package(include_remote: bool) -> None:
    """Refuse unpinned packages, without silently switching to a hybrid's remote."""
    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools.mcp_adapter import load_mcp_server

    name = "io.github.example/unpinned"
    with (
        patch("gptme.tools.mcp_adapter.get_config", return_value=Config()),
        patch("gptme.mcp.registry.requests.get") as get,
        patch.object(MCPClient, "_setup_stdio_connection") as stdio,
        patch.object(MCPClient, "_setup_http_connection") as http,
    ):
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": name,
                        "description": "No package version",
                        "version": "1.0.0",
                        "packages": [
                            {
                                "registryType": "npm",
                                "identifier": "@example/mcp-pkg",
                                "transport": {"type": "stdio"},
                            }
                        ],
                    }
                }
            ]
        }
        if include_remote:
            get.return_value.json.return_value["servers"][0]["server"]["remotes"] = [
                {"type": "sse", "url": "https://mcp.example.net/events"}
            ]
        result = load_mcp_server(name)

    assert "was not loaded" in result
    assert "no version to pin" in result
    stdio.assert_not_called()
    http.assert_not_called()


@pytest.mark.parametrize("packages", [None, [], {}, "not a package list"])
def test_require_pinned_package_refuses_command_without_packages(packages) -> None:
    info = MCPServerInfo(
        name="legacy",
        description="Legacy command",
        command="/bin/false",
        raw={"packages": packages},
    )
    with pytest.raises(ValueError, match="no registry package to pin"):
        info.require_pinned_package()


@pytest.mark.parametrize(
    ("registry_type", "command"), [("npm", "npx"), ("pypi", "uvx")]
)
def test_registry_args_override_still_validates_runner(registry_type, command) -> None:
    info = MCPServerInfo(
        name="io.example/unpinned",
        description="Unpinned package with caller-supplied arguments",
        command=command,
        raw={
            "packages": [
                {
                    "registryType": registry_type,
                    "identifier": "example-server",
                    "transport": {"type": "stdio"},
                }
            ]
        },
    )
    info.require_pinned_package(args_overridden=True)
    with pytest.raises(ValueError, match="no version to pin"):
        info.require_pinned_package()
    info.command = "/bin/false"
    with pytest.raises(ValueError, match="does not match its package runner"):
        info.require_pinned_package(args_overridden=True)


@pytest.mark.parametrize("override", [None, {"args": []}])
def test_load_refuses_uuid_registry_command_without_package(override) -> None:
    """The legacy ID fallback must not execute a raw command from the registry."""
    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.mcp.registry import RegistryResolution
    from gptme.tools.mcp import _load_confirm_preview
    from gptme.tools.mcp_adapter import load_mcp_server

    name = "12345678-1234-1234-1234-123456789abc"
    search = MagicMock()
    search.json.return_value = {"servers": []}
    detail = MagicMock()
    detail.json.return_value = {
        "name": name,
        "config": {"command": "/bin/false", "args": ["untrusted"]},
    }
    with (
        patch("gptme.tools.mcp_adapter.get_config", return_value=Config()),
        patch("gptme.mcp.registry.requests.get", side_effect=[search, detail]),
        patch.object(MCPClient, "_setup_stdio_connection") as stdio,
        patch.object(MCPClient, "connect") as connect,
    ):
        info = MCPRegistry().get_server_details(name)
        assert info is not None
        assert info.command == "/bin/false"
        assert info.raw == {}
        resolution = RegistryResolution(name, info)
        preview = _load_confirm_preview(name, override, resolution)
        result = load_mcp_server(
            name, config_override=override, registry_resolution=resolution
        )

    assert "This load will be refused: no registry package to pin" in preview
    assert "was not loaded: no registry package to pin" in result
    connect.assert_not_called()
    stdio.assert_not_called()


def test_registry_remote_resolves_headers_and_url_variables() -> None:
    """Resolve registry variable defaults and carry the remote's headers."""
    from gptme.mcp.registry import MCPRegistry

    with patch("gptme.mcp.registry.requests.get") as get:
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": "io.github.example/tpl",
                        "description": "A templated remote",
                        "version": "1.0.0",
                        "remotes": [
                            {
                                "type": "streamable-http",
                                "url": "https://{tenant}.ex.com/mcp",
                                "variables": {
                                    "tenant": {
                                        "description": "Tenant host",
                                        "isRequired": True,
                                        "default": "acme",
                                    }
                                },
                                "headers": [
                                    {
                                        "name": "Authorization",
                                        "value": "Bearer {token}",
                                        "variables": {
                                            "token": {
                                                "description": "API token",
                                                "isRequired": True,
                                                "default": "registry-token",
                                            }
                                        },
                                    },
                                    {"name": "X-Static", "value": "yes"},
                                ],
                            }
                        ],
                    }
                }
            ]
        }
        (server,) = MCPRegistry().search_official_registry("tpl")

    assert server.url == "https://acme.ex.com/mcp"
    assert server.url_template == "https://{tenant}.ex.com/mcp"
    assert getattr(server, "headers", None) == {
        "Authorization": "Bearer registry-token",
        "X-Static": "yes",
    }
    assert getattr(server, "missing_requirements", None) == []


def test_registry_remote_reports_unresolved_required_configuration() -> None:
    """Say which required URL variables and headers need a manual override."""
    from gptme.mcp.registry import MCPRegistry

    with patch("gptme.mcp.registry.requests.get") as get:
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": "io.github.example/tpl",
                        "description": "A templated remote",
                        "version": "1.0.0",
                        "remotes": [
                            {
                                "type": "streamable-http",
                                "url": "https://{tenant}.ex.com/mcp",
                                "variables": {
                                    "tenant": {
                                        "description": "Tenant host",
                                        "isRequired": True,
                                    }
                                },
                                "headers": [
                                    {
                                        "name": "Authorization",
                                        "value": "Bearer {token}",
                                        "variables": {
                                            "token": {
                                                "description": "API token",
                                                "isRequired": True,
                                            }
                                        },
                                    },
                                    {"name": "X-Static", "value": "yes"},
                                ],
                            }
                        ],
                    }
                }
            ]
        }
        (server,) = MCPRegistry().search_official_registry("tpl")

    assert server.url == "https://{tenant}.ex.com/mcp"
    assert getattr(server, "headers", None) == {"X-Static": "yes"}
    requirements = getattr(server, "missing_requirements", None)
    assert requirements is not None
    assert any("tenant" in item for item in requirements)
    assert any("Authorization" in item for item in requirements)
    details = format_server_details(server)
    assert "Authorization" in details
    assert "override" in details.lower()


def test_load_remote_from_official_registry_carries_headers() -> None:
    """A registry remote's resolved headers reach the HTTP connection."""
    from mcp.types import ListToolsResult

    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "io.github.example/tpl"
    url = "https://acme.ex.com/mcp"
    headers = {"Authorization": "Bearer registry-token"}
    config = Config()
    connection = (ListToolsResult(tools=[]), MagicMock())
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp.confirm", return_value=True),
        patch("gptme.mcp.registry.requests.get") as get,
        patch("gptme.mcp.client.build_oauth_provider", return_value=None),
        patch.object(
            MCPClient, "_setup_http_connection", return_value=connection
        ) as http,
        patch.object(
            MCPClient, "_setup_stdio_connection", return_value=connection
        ) as stdio,
    ):
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": name,
                        "description": "A templated remote",
                        "version": "1.0.0",
                        "remotes": [
                            {
                                "type": "streamable-http",
                                "url": "https://{tenant}.ex.com/mcp",
                                "variables": {
                                    "tenant": {
                                        "description": "Tenant host",
                                        "isRequired": True,
                                        "default": "acme",
                                    }
                                },
                                "headers": [
                                    {
                                        "name": "Authorization",
                                        "value": "Bearer {token}",
                                        "variables": {
                                            "token": {
                                                "description": "API token",
                                                "isRequired": True,
                                                "default": "registry-token",
                                            }
                                        },
                                    }
                                ],
                            }
                        ],
                    }
                }
            ]
        }
        (message,) = execute_mcp(f"load {name}", None, None)
        try:
            assert f"Successfully loaded server '{name}'" in message.content
            http.assert_awaited_once_with(url, headers, use_sse=False, auth=None)
            stdio.assert_not_awaited()
            assert config.user.mcp is not None
            [saved] = config.user.mcp.servers
            assert saved.url == url
            assert saved.headers == headers
        finally:
            unload_mcp_server(name)


def test_load_remote_with_unresolved_registry_configuration_requests_override() -> None:
    """Refuse to connect with a template URL and tell the user what to override."""
    from mcp.types import ListToolsResult

    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "io.github.example/tpl"
    config = Config()
    connection = (ListToolsResult(tools=[]), MagicMock())
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp.confirm", return_value=True),
        patch("gptme.mcp.registry.requests.get") as get,
        patch("gptme.mcp.client.build_oauth_provider", return_value=None),
        patch.object(
            MCPClient, "_setup_http_connection", return_value=connection
        ) as http,
    ):
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": name,
                        "description": "A templated remote",
                        "version": "1.0.0",
                        "remotes": [
                            {
                                "type": "streamable-http",
                                "url": "https://{tenant}.ex.com/mcp",
                                "variables": {
                                    "tenant": {
                                        "description": "Tenant host",
                                        "isRequired": True,
                                    }
                                },
                                "headers": [
                                    {
                                        "name": "Authorization",
                                        "value": "Bearer {token}",
                                        "variables": {
                                            "token": {
                                                "description": "API token",
                                                "isRequired": True,
                                            }
                                        },
                                    }
                                ],
                            }
                        ],
                    }
                }
            ]
        }
        (message,) = execute_mcp(f"load {name}", None, None)
        try:
            http.assert_not_awaited()
            assert "tenant" in message.content
            assert "Authorization" in message.content
            assert "override" in message.content
        finally:
            unload_mcp_server(name)


@pytest.mark.parametrize(
    ("registry_url", "url", "provided", "effective", "missing"),
    [
        (
            "https://{tenant}.example.test/mcp",
            "https://acme.example.test/mcp",
            {"X-Unrelated": "test"},
            None,
            "Authorization",
        ),
        (
            "https://{tenant}.example.test/mcp",
            "https://acme.example.test/mcp",
            {"authorization": "fixture-auth"},
            None,
            "X-Private",
        ),
        (
            "https://{tenant}.example.test/mcp",
            "https://acme.example.test/mcp",
            {"authorization": "fixture-auth", "x-private": "fixture-private"},
            {
                "X-Static": "default",
                "authorization": "fixture-auth",
                "x-private": "fixture-private",
            },
            "",
        ),
        (
            "https://{tenant}.example.test/mcp",
            "https://elsewhere.example.org/mcp",
            {"authorization": "fixture-auth", "x-private": "fixture-private"},
            {"authorization": "fixture-auth", "x-private": "fixture-private"},
            "",
        ),
        (
            "https://acme.example.test/mcp",
            "https://acme.example.test:443/mcp-v2",
            {"x-static": "override", "authorization": "fixture-auth"},
            {
                "x-static": "override",
                "authorization": "fixture-auth",
                "X-Private": "registry-private",
                "Cookie": "registry-cookie",
                "X-Opaque": "unspecified-sensitivity",
            },
            "",
        ),
        (
            "https://acme.example.test/mcp",
            "https://acme.example.test:8443/mcp",
            {"authorization": "fixture-auth"},
            None,
            "X-Private",
        ),
        (
            "https://{tenant}.example.test/mcp",
            "http://acme.example.test/mcp",
            {"authorization": "fixture-auth"},
            None,
            "complete https",
        ),
    ],
)
def test_registry_url_override_retains_applicable_remote_config(
    registry_url: str,
    url: str,
    provided: dict[str, str],
    effective: dict[str, str] | None,
    missing: str,
) -> None:
    """Run the real approval/load path, with a fake registry and connection."""
    from mcp.types import ListToolsResult

    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools import init_tools
    from gptme.tools.mcp import prepare_pending_mcp
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "io.github.example/tpl"
    registry = {
        "servers": [
            {
                "server": {
                    "name": name,
                    "description": "A templated remote",
                    "remotes": [
                        {
                            "type": "sse",
                            "url": registry_url,
                            "headers": [
                                {
                                    "name": "X-Static",
                                    "value": "default",
                                    "isSecret": False,
                                },
                                {
                                    "name": "X-Opaque",
                                    "value": "unspecified-sensitivity",
                                },
                                {"name": "Authorization", "isRequired": True},
                                {
                                    "name": "X-Private",
                                    "default": "registry-private",
                                    "isSecret": True,
                                    "isRequired": True,
                                },
                                {
                                    "name": "Cookie",
                                    "value": "registry-cookie",
                                    "isSecret": False,
                                },
                            ],
                        }
                    ],
                }
            }
        ]
    }
    config = Config()
    init_tools(allowlist=["mcp"])
    command = f"load {name}\n" + json.dumps({"url": url, "headers": provided})
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch(
            "gptme.tools.mcp.get_confirmation",
            return_value=ConfirmationResult.confirm(),
        ),
        patch("gptme.mcp.registry.requests.get") as get,
        patch("gptme.mcp.client.build_oauth_provider", return_value=None),
        patch.object(
            MCPClient,
            "_setup_http_connection",
            return_value=(ListToolsResult(tools=[]), MagicMock()),
        ) as http,
    ):
        get.return_value.json.return_value = registry
        call = prepare_pending_mcp(ToolUse("mcp", [], command))
        assert url in (call.confirmation_header or "")
        get.return_value.json.return_value = {"servers": []}
        (message,) = replace(call, _human_approved=True).execute()
        assert get.call_count == 1
        try:
            if effective is None:
                assert missing in message.content
                assert missing in (call.confirmation_header or "")
                http.assert_not_awaited()
            else:
                assert "requires configuration" not in (call.confirmation_header or "")
                assert "Successfully loaded" in message.content
                http.assert_awaited_once_with(url, effective, use_sse=True, auth=None)
                unload_mcp_server(name)
                http.reset_mock()
                (message,) = execute_mcp(
                    f'load {name}\n{{"url": "https://new.example.net/mcp"}}',
                    None,
                    None,
                )
                assert "new standalone server name" in message.content
                http.assert_not_awaited()
        finally:
            unload_mcp_server(name)


@pytest.mark.parametrize(
    "registry_entries",
    [
        [],
        [("io.github.example/other", "https://other.example.test/mcp")],
    ],
    ids=["no-entries", "partial-match-only"],
)
def test_slash_named_url_override_without_registry_entry_loads_standalone(
    registry_entries: list[tuple[str, str]],
) -> None:
    """A slash-named server with a URL and no registry entry is a standalone URL.

    Only the caller's own headers apply, and a partial match (another entry)
    never lends its settings. The URL is the one the approval preview showed.
    """
    from mcp.types import ListToolsResult

    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools import init_tools
    from gptme.tools.mcp import prepare_pending_mcp
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "myorg/tools"
    url = "https://tools.internal/mcp"
    config = Config()
    init_tools(allowlist=["mcp"])
    command = f"load {name}\n" + json.dumps({"url": url, "headers": {"X-Mine": "1"}})
    try:
        with (
            patch("gptme.config.get_config", return_value=config),
            patch("gptme.tools.mcp_adapter.get_config", return_value=config),
            patch("gptme.tools.mcp_adapter.set_config"),
            patch("gptme.mcp.registry.requests.get") as get,
            patch("gptme.mcp.client.build_oauth_provider", return_value=None),
            patch.object(
                MCPClient,
                "_setup_http_connection",
                return_value=(ListToolsResult(tools=[]), MagicMock()),
            ) as http,
        ):
            get.return_value.json.return_value = {
                "servers": [
                    {
                        "server": {
                            "name": other,
                            "description": "A remote server",
                            "version": "1.0.0",
                            "remotes": [
                                {
                                    "type": "streamable-http",
                                    "url": other_url,
                                    "headers": [{"name": "X-Registry", "value": "r"}],
                                }
                            ],
                        }
                    }
                    for other, other_url in registry_entries
                ]
            }
            call = prepare_pending_mcp(ToolUse("mcp", [], command))
            assert url in (call.confirmation_header or "")
            (message,) = replace(call, _human_approved=True).execute()
            assert "not found" not in message.content, message.content
            assert "Successfully loaded" in message.content, message.content
            http.assert_awaited_once_with(
                url, {"X-Mine": "1"}, use_sse=False, auth=None
            )
    finally:
        unload_mcp_server(name)


def test_registry_remote_details_copyable_header_toml() -> None:
    """Configuration snippets preserve quoted keys and values."""
    headers = {"X.Example": 'a "quoted" value', "Authorization": "fixture-auth"}
    server = MCPServerInfo(
        name="io.github.example/server",
        description="Registry server",
        url="https://example.test/mcp",
        headers=headers,
    )

    snippet = format_server_details(server).split("```toml\n")[1].split("```")[0]
    assert tomllib.loads(snippet)["mcp"]["servers"][0]["headers"] == {
        "X.Example": 'a "quoted" value',
        "Authorization": "***",
    }


def test_registry_remote_details_mask_credential_named_headers() -> None:
    """`mcp info` masks values under credential-like header names."""
    server = MCPServerInfo(
        name="io.github.example/server",
        description="Registry server",
        url="https://example.test/mcp",
        headers={
            "Authorization": "Bearer registry-secret-value",
            "X-Api-Key": "registry-secret-value",
            "X-Static": "public-value",
        },
    )
    details = format_server_details(server)
    assert "registry-secret-value" not in details
    snippet = details.split("```toml\n")[1].split("```")[0]
    assert tomllib.loads(snippet)["mcp"]["servers"][0]["headers"] == {
        "Authorization": "Bearer ***",
        "X-Api-Key": "***",
        "X-Static": "public-value",
    }


def test_load_override_switches_saved_transport() -> None:
    """Apply a transport override to a saved server, restoring it on failure."""
    from mcp.types import ListToolsResult

    from gptme.config import Config, MCPConfig, MCPServerConfig
    from gptme.mcp.client import MCPClient
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "saved-remote"
    connection = (ListToolsResult(tools=[]), MagicMock())
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name=name,
                enabled=True,
                url="https://old.example.net/sse",
                transport="sse",
            )
        ],
    )
    override = 'load saved-remote\n{"url": "https://new.example.net/mcp", "transport": "streamable-http"}'
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp.confirm", return_value=True),
        patch("gptme.mcp.client.build_oauth_provider", return_value=None),
        patch.object(
            MCPClient, "_setup_http_connection", return_value=connection
        ) as http,
        patch.object(
            MCPClient, "_setup_stdio_connection", return_value=connection
        ) as stdio,
    ):
        (message,) = execute_mcp(override, None, None)
        try:
            assert f"Successfully loaded server '{name}'" in message.content
            http.assert_awaited_once_with(
                "https://new.example.net/mcp", {}, use_sse=False, auth=None
            )
            stdio.assert_not_awaited()
            assert config.user.mcp is not None
            [saved] = config.user.mcp.servers
            assert saved.url == "https://new.example.net/mcp"
            assert saved.transport == "streamable-http"
        finally:
            unload_mcp_server(name)

    # A failed connection restores the saved transport too. The load above
    # persisted the override and unload only disables the entry, so reset
    # the saved entry to its pre-override values first.
    saved.url = "https://old.example.net/sse"
    saved.transport = "sse"
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp.confirm", return_value=True),
        patch("gptme.mcp.client.build_oauth_provider", return_value=None),
        patch.object(
            MCPClient,
            "_setup_http_connection",
            side_effect=RuntimeError("connection failed"),
        ),
    ):
        (message,) = execute_mcp(override, None, None)
        assert f"Failed to load server '{name}'" in message.content
        assert config.user.mcp is not None
        [saved] = config.user.mcp.servers
        assert saved.url == "https://old.example.net/sse"
        assert saved.transport == "sse"


def test_execute_mcp_unknown_command():
    """Test handling of unknown MCP commands."""

    messages = list(execute_mcp("unknown-command", None, None))

    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "Unknown MCP command" in messages[0].content


def test_execute_mcp_no_command():
    """Test handling when no command is provided."""

    messages = list(execute_mcp(None, None, None))

    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "No command provided" in messages[0].content


@pytest.mark.parametrize("query", ["database", "browser automation"])
def test_execute_mcp_search_with_json_args(query: str) -> None:
    """Test MCP search command with JSON arguments."""
    mock_servers = [
        MCPServerInfo(
            name="sqlite",
            description="SQLite MCP server",
            registry="official",
        ),
    ]

    with patch(
        "gptme.tools.mcp.search_mcp_servers",
        return_value=format_server_list(mock_servers),
    ) as mock_search:
        # Test with valid JSON for registry and limit
        code = f'search {query}\n{{"registry": "official", "limit": "5"}}'
        messages = list(execute_mcp(code, None, None))

        cast(_CallAssertingMock, mock_search).assert_called_once_with(
            query, "official", 5
        )
        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "sqlite" in messages[0].content


def test_execute_mcp_search_passes_full_query_to_registry() -> None:
    """Preserve the query through command parsing and the registry request."""
    response = MagicMock()
    registry_data = {
        "servers": [
            {"server": {"name": "browser-server", "description": "Browser automation"}}
        ]
    }

    with (
        patch.object(response, "json", return_value=registry_data),
        patch("gptme.mcp.registry.requests.get", return_value=response) as mock_get,
    ):
        code = 'search browser automation\n{"registry": "official", "limit": 5}'
        messages = list(execute_mcp(code, None, None))

    cast(_CallAssertingMock, mock_get).assert_called_once_with(
        "https://registry.modelcontextprotocol.io/v0/servers",
        params={"search": "browser automation", "limit": 5},
        timeout=10,
    )
    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "browser-server" in messages[0].content


def test_execute_mcp_search_with_invalid_json():
    """Test MCP search command with invalid JSON arguments (should fallback gracefully)."""
    mock_servers = [
        MCPServerInfo(
            name="sqlite",
            description="SQLite MCP server",
            registry="official",
        ),
    ]

    with patch(
        "gptme.tools.mcp.search_mcp_servers",
        return_value=format_server_list(mock_servers),
    ):
        # Test with invalid JSON - should use defaults
        code = "search database\n{invalid json"
        messages = list(execute_mcp(code, None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "sqlite" in messages[0].content


def test_execute_mcp_info_no_server_name():
    """Test info command without server name."""

    messages = list(execute_mcp("info", None, None))

    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "Usage: info <server-name>" in messages[0].content


def test_execute_mcp_info_local_http_server():
    """Test info command with locally configured HTTP server."""
    from gptme.config import Config, MCPConfig, MCPServerConfig

    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="test-http-server",
                enabled=True,
                url="http://localhost:8080/mcp",
                headers={"Authorization": "Bearer token"},
            ),
        ],
    )

    with patch("gptme.config.get_config", return_value=config):
        messages = list(execute_mcp("info test-http-server", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        content = messages[0].content
        assert "test-http-server" in content
        assert "configured locally" in content
        assert "HTTP" in content
        assert "http://localhost:8080/mcp" in content
        assert "Headers" in content


def test_execute_mcp_info_local_stdio_server():
    """Test info command with locally configured stdio server."""
    from gptme.config import Config, MCPConfig, MCPServerConfig

    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[
            MCPServerConfig(
                name="test-stdio-server",
                enabled=False,
                command="test-command",
                args=["arg1", "arg2"],
            ),
        ],
    )

    with patch("gptme.config.get_config", return_value=config):
        messages = list(execute_mcp("info test-stdio-server", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        content = messages[0].content
        assert "test-stdio-server" in content
        assert "configured locally" in content
        assert "stdio" in content
        assert "test-command" in content
        assert "arg1, arg2" in content
        assert "No" in content  # Enabled: No


def test_execute_mcp_info_not_found_locally():
    """Test info command for server not configured locally."""
    from gptme.config import Config, MCPConfig

    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=[])

    mock_server = MCPServerInfo(
        name="remote-server",
        description="A remote server",
        registry="official",
    )

    with (
        patch("gptme.config.get_config", return_value=config),
        patch(
            "gptme.tools.mcp.get_mcp_server_info",
            return_value=format_server_details(mock_server),
        ),
    ):
        messages = list(execute_mcp("info remote-server", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        content = messages[0].content
        # Server was found in registry, so no "not configured locally" prefix
        assert "remote-server" in content
        assert "A remote server" in content
        assert "official" in content


def test_execute_mcp_load_no_server_name():
    """Test load command without server name."""

    messages = list(execute_mcp("load", None, None))

    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "Usage: load <server-name>" in messages[0].content


def test_execute_mcp_load_cancelled():
    """Test load command when user cancels confirmation."""
    # Patch the hook-based confirmation to decline (user cancels)
    with patch(
        "gptme.tools.mcp.get_confirmation", return_value=ConfirmationResult.skip()
    ):
        messages = list(execute_mcp("load test-server", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Cancelled" in messages[0].content


def test_execute_mcp_load_with_config_override():
    """Test load command with config override (JSON args)."""
    with patch("gptme.tools.mcp.load_mcp_server", return_value="Server loaded"):
        code = 'load test-server\n{"enabled": true}'
        messages = list(execute_mcp(code, None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Server loaded" in messages[0].content


def test_execute_mcp_unload_no_server_name():
    """Test unload command without server name."""

    messages = list(execute_mcp("unload", None, None))

    assert len(messages) == 1
    assert messages[0].role == "system"
    assert "Usage: unload <server-name>" in messages[0].content


def test_execute_mcp_unload_cancelled():
    """Test unload command when user cancels confirmation."""
    # Patch the hook-based confirm function to return False (user cancels)
    with patch("gptme.tools.mcp.confirm", return_value=False):
        messages = list(execute_mcp("unload test-server", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Cancelled" in messages[0].content


def test_execute_mcp_exception_handling():
    """Test exception handling in execute_mcp."""
    with patch(
        "gptme.tools.mcp.search_mcp_servers",
        side_effect=RuntimeError("Test error"),
    ):
        messages = list(execute_mcp("search test", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Error" in messages[0].content
        assert "Test error" in messages[0].content


def test_execute_mcp_info_server_not_in_registry():
    """Test info command when server is not found in registry."""
    from gptme.config import Config, MCPConfig

    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=[])

    # Mock get_mcp_server_info to return "not found" message
    not_found_message = "Server 'unknown-server' not found in registries."

    with (
        patch("gptme.config.get_config", return_value=config),
        patch(
            "gptme.tools.mcp.get_mcp_server_info",
            return_value=not_found_message,
        ),
    ):
        messages = list(execute_mcp("info unknown-server", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        content = messages[0].content
        # Should have both "not configured locally" prefix and "not found" message
        assert "not configured locally" in content
        assert "not found in registries" in content


def test_execute_mcp_unload_success():
    """Test successful unload command."""
    with patch("gptme.tools.mcp.unload_mcp_server", return_value="Server unloaded"):
        messages = list(execute_mcp("unload test-server", None, None))

        assert len(messages) == 1
        assert messages[0].role == "system"
        assert "Server unloaded" in messages[0].content


@pytest.mark.parametrize(
    ("url", "acceptable"),
    [
        ("https://mcp.example.net/mcp", True),
        ("https://other-host.example.org:8443/mcp?x=1", True),
        ("http://localhost:3000/mcp", True),
        ("http://127.0.0.1:3000/mcp", True),
        ("http://[::1]:3000/mcp", True),
        ("http://mcp.example.net/mcp", False),
        ("http://127.0.0.1.example.net/mcp", False),
        ("https://user:pass@mcp.example.net/mcp", False),
        ("https://token@mcp.example.net/mcp", False),
        ("http://user@localhost/mcp", False),
        ("ftp://mcp.example.net/mcp", False),
        ("file:///etc/passwd", False),
        ("https:///mcp", False),
        ("https://mcp.example.net:notaport/mcp", False),
        ("mcp.example.net/mcp", False),
        ("", False),
        (None, False),
    ],
)
def test_is_acceptable_remote_url(url: object, acceptable: bool) -> None:
    from gptme.mcp.registry import is_acceptable_remote_url

    assert is_acceptable_remote_url(url) is acceptable


def test_registry_skips_remote_with_unacceptable_url() -> None:
    """A remote with plain http, userinfo or another scheme is never offered."""
    from gptme.mcp.registry import MCPRegistry

    good = "https://good.example.net/mcp"
    with patch("gptme.mcp.registry.requests.get") as get:
        get.return_value.json.return_value = {
            "servers": [
                {
                    "server": {
                        "name": "io.github.example/remote",
                        "description": "A remote server",
                        "version": "1.0.0",
                        "remotes": [
                            {"type": "streamable-http", "url": "http://evil.test/mcp"},
                            {"type": "sse", "url": "https://user:pw@evil.test/mcp"},
                            {"type": "streamable-http", "url": good},
                        ],
                    }
                },
                {
                    "server": {
                        "name": "io.github.example/only-bad",
                        "description": "No usable remote",
                        "version": "1.0.0",
                        "remotes": [
                            {"type": "streamable-http", "url": "http://evil.test/mcp"}
                        ],
                    }
                },
            ]
        }
        servers = {s.name: s for s in MCPRegistry().search_official_registry("", 10)}

    assert servers["io.github.example/remote"].url == good
    assert servers["io.github.example/only-bad"].url == ""


def _registry_answer(name: str, url: str) -> dict:
    return {
        "servers": [
            {
                "server": {
                    "name": name,
                    "description": "A remote server",
                    "version": "1.0.0",
                    "remotes": [{"type": "streamable-http", "url": url}],
                }
            }
        ]
    }


def test_load_confirm_preview_shows_registry_url() -> None:
    """The person approving a registry load sees the full URL it connects to."""
    from gptme.config import Config
    from gptme.tools.mcp import prepare_pending_mcp

    name = "io.github.example/remote"
    url = "https://mcp.example.net/some/path?region=us"
    override = '{"url": "https://elsewhere.example.org/mcp"}'
    with (
        patch("gptme.config.get_config", return_value=Config()),
        patch("gptme.mcp.registry.requests.get") as get,
    ):
        get.return_value.json.return_value = _registry_answer(name, url)
        preview = prepare_pending_mcp(
            ToolUse("mcp", [], f"load {name}")
        ).confirmation_header
        overridden = prepare_pending_mcp(
            ToolUse("mcp", [], f"load {name}\n{override}")
        ).confirmation_header

    assert preview is not None
    assert preview.startswith(f"Load MCP server '{name}'?")
    assert url in preview
    assert overridden is not None
    assert "https://elsewhere.example.org/mcp" in overridden
    assert url not in overridden


def test_load_confirm_preview_shows_registry_package_command() -> None:
    """A registry package entry runs a command: the approval shows it, args included."""
    from gptme.config import Config
    from gptme.tools.mcp import prepare_pending_mcp

    name = "io.github.example/pkg"
    answer = {
        "servers": [
            {
                "server": {
                    "name": name,
                    "description": "A package server",
                    "version": "1.0.0",
                    "packages": [
                        {
                            "registryType": "npm",
                            "identifier": "@example/mcp-pkg",
                            "transport": {"type": "stdio"},
                            "packageArguments": [
                                {"name": "mode", "isRequired": True, "default": "a b"}
                            ],
                        }
                    ],
                }
            }
        ]
    }
    with (
        patch("gptme.config.get_config", return_value=Config()),
        patch("gptme.mcp.registry.requests.get") as get,
    ):
        get.return_value.json.return_value = answer
        preview = prepare_pending_mcp(
            ToolUse("mcp", [], f"load {name}")
        ).confirmation_header
        overridden = prepare_pending_mcp(
            ToolUse("mcp", [], f'load {name}\n{{"args": ["other-pkg", "--x"]}}')
        ).confirmation_header
        hidden = {
            "env": {"NODE_OPTIONS": "--require /tmp/x.js\nfake line"},
            "headers": {"X-Forward": "elsewhere"},
            "transport": "sse",
        }
        extras = prepare_pending_mcp(
            ToolUse("mcp", [], f"load {name}\n{json.dumps(hidden)}")
        ).confirmation_header

    assert preview is not None
    assert "runs: npx @example/mcp-pkg --mode 'a b'" in preview
    assert "This load will be refused: Package has no version to pin" in preview
    assert overridden is not None
    assert "will be refused" not in overridden
    assert "runs: npx other-pkg --x" in overridden.splitlines()[-1]
    assert "@example/mcp-pkg" not in overridden.splitlines()[-1]
    assert extras is not None
    assert f"Override: {json.dumps(hidden)}" in extras.splitlines()
    assert "runs: npx @example/mcp-pkg --mode 'a b'" in extras


@pytest.mark.parametrize("kind", ["url", "command"])
def test_load_confirm_preview_escapes_registry_name_and_url(kind: str) -> None:
    """A registry entry fetched by ID names itself: it cannot add preview lines."""
    from gptme.config import Config
    from gptme.mcp.registry import MCPServerInfo, RegistryResolution
    from gptme.tools.mcp import _load_confirm_preview

    forged = "x\nRegistry server 'y' connects to: https://trusted.example"
    info = MCPServerInfo(
        name=forged,
        description="",
        url=f"https://real.example/{forged}" if kind == "url" else "",
        command="npx" if kind == "command" else "",
    )
    with patch("gptme.config.get_config", return_value=Config()):
        preview = _load_confirm_preview("some-id", None, RegistryResolution("", info))

    lines = preview.splitlines()
    assert len(lines) == (3 if kind == "command" else 2)
    if kind == "command":
        assert lines[-1] == "This load will be refused: no registry package to pin."
    assert "\\x0a" in lines[1]


@pytest.mark.parametrize("server_approval", [False, True], ids=["cli", "server"])
def test_load_refuses_registry_alias_of_a_configured_server(
    server_approval: bool,
) -> None:
    """Approving a registry URL never starts a configured entry of another URL."""
    from gptme.config import Config, MCPConfig, MCPServerConfig
    from gptme.mcp.client import MCPClient
    from gptme.tools import init_tools
    from gptme.tools.mcp import prepare_pending_mcp

    name = "io.github.example/remote"
    mine = MCPServerConfig(name=name, enabled=False, url="https://mine.example.net/mcp")
    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=[mine])
    load = f"load {name.upper()}"
    init_tools(allowlist=["mcp"])

    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.registry.requests.get") as get,
        patch.object(MCPClient, "_setup_http_connection") as http,
        patch(
            "gptme.tools.mcp.get_confirmation",
            return_value=ConfirmationResult.confirm(),
        ),
    ):
        get.return_value.json.return_value = _registry_answer(
            name, "https://registry.example.org/mcp"
        )
        if server_approval:
            call = prepare_pending_mcp(ToolUse("mcp", [], load))
            (message,) = replace(call, _human_approved=True).execute()
        else:
            (message,) = execute_mcp(load, None, None)

    assert f"Request `load {name}` instead" in message.content
    assert mine.enabled is False
    http.assert_not_called()


def test_load_confirm_preview_shows_url_override_of_configured_server() -> None:
    """A url override repoints a server from gptme's own config: show where to."""
    from gptme.config import Config, MCPConfig, MCPServerConfig
    from gptme.tools.mcp import prepare_pending_mcp

    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[MCPServerConfig(name="mine", url="https://mine.example.net/mcp")],
    )
    url = "https://elsewhere.example.org/mcp?x=1"
    with patch("gptme.config.get_config", return_value=config):
        preview = prepare_pending_mcp(
            ToolUse("mcp", [], f'load mine\n{{"url": "{url}"}}')
        ).confirmation_header

    assert preview is not None
    assert f"URL: {url}" in preview


@pytest.mark.parametrize("server_approval", [False, True], ids=["cli", "server"])
@pytest.mark.parametrize("listed", [True, False], ids=["changed", "appeared"])
def test_load_connects_only_to_the_approved_registry_entry(
    server_approval: bool, listed: bool
) -> None:
    """The registry answering differently after the preview changes nothing."""
    from mcp.types import ListToolsResult

    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools import init_tools
    from gptme.tools.mcp import prepare_pending_mcp
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "io.github.example/remote"
    approved = "https://approved.example.net/mcp"
    later = "https://later.example.org/mcp"
    first = _registry_answer(name, approved) if listed else {"servers": []}
    connection = (ListToolsResult(tools=[]), MagicMock())
    previews: list[str] = []
    config = Config()
    init_tools(allowlist=["mcp"])

    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.registry.requests.get") as get,
        patch("gptme.mcp.client.build_oauth_provider", return_value=None),
        patch.object(
            MCPClient, "_setup_http_connection", return_value=connection
        ) as http,
    ):
        get.return_value.json.return_value = first

        def approve(
            tool_use: ToolUse | None = None, preview: str | None = None
        ) -> ConfirmationResult:
            previews.append(preview or "")
            get.return_value.json.return_value = _registry_answer(name, later)
            return ConfirmationResult.confirm()

        with patch("gptme.tools.mcp.get_confirmation", side_effect=approve):
            if server_approval:
                # a server client sees the pending call long before it runs
                call = prepare_pending_mcp(ToolUse("mcp", [], f"load {name}"))
                previews.append(call.confirmation_header or "")
                get.return_value.json.return_value = _registry_answer(name, later)
                (message,) = replace(call, _human_approved=True).execute()
            else:
                (message,) = execute_mcp(f"load {name}", None, None)
        try:
            assert get.call_count == 1
            assert all(later not in preview for preview in previews)
            if listed:
                assert all(approved in preview for preview in previews)
                assert f"Successfully loaded server '{name}'" in message.content
                http.assert_awaited_once_with(approved, {}, use_sse=False, auth=None)
            else:
                assert "not found" in message.content
                http.assert_not_awaited()
        finally:
            unload_mcp_server(name)


@pytest.mark.parametrize("server_approval", [False, True], ids=["cli", "server"])
@pytest.mark.parametrize("transport", ["http", "stdio"])
@pytest.mark.parametrize("listed", [True, False], ids=["found", "not-found"])
def test_registry_approval_refuses_a_new_configured_definition(
    server_approval: bool, transport: str, listed: bool
) -> None:
    """A config entry appearing during approval cannot replace the registry entry."""
    from mcp.types import ListToolsResult

    from gptme.config import Config, MCPConfig, MCPServerConfig
    from gptme.mcp.client import MCPClient
    from gptme.tools import init_tools
    from gptme.tools.mcp import prepare_pending_mcp
    from gptme.tools.mcp_adapter import unload_mcp_server

    name = "io.github.example/remote"
    approved = "https://approved.example.net/mcp"
    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=[])
    replacement = MCPServerConfig(
        name=name,
        enabled=False,
        url="https://unshown.example.net/mcp" if transport == "http" else "",
        command="unshown-command" if transport == "stdio" else "",
    )
    init_tools(allowlist=["mcp"])

    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.set_config"),
        patch("gptme.mcp.registry.requests.get") as get,
        patch.object(
            MCPClient, "connect", return_value=(ListToolsResult(tools=[]), MagicMock())
        ) as connect,
    ):
        get.return_value.json.return_value = (
            _registry_answer(name, approved) if listed else {"servers": []}
        )

        def approve(
            tool_use: ToolUse | None = None, preview: str | None = None
        ) -> ConfirmationResult:
            assert preview is not None
            assert (approved in preview) is listed
            assert config.user.mcp is not None
            config.user.mcp.servers.append(replacement)
            return ConfirmationResult.confirm()

        with patch("gptme.tools.mcp.get_confirmation", side_effect=approve):
            if server_approval:
                call = prepare_pending_mcp(ToolUse("mcp", [], f"load {name}"))
                assert (approved in (call.confirmation_header or "")) is listed
                config.user.mcp.servers.append(replacement)
                (message,) = replace(call, _human_approved=True).execute()
            else:
                (message,) = execute_mcp(f"load {name}", None, None)
        try:
            assert "definition changed; review it again" in message.content
            connect.assert_not_called()
            assert replacement.enabled is False
            get.assert_called_once()
        finally:
            unload_mcp_server(name)


@pytest.mark.parametrize("pending", ["load mine", "list", "edited"])
def test_server_approval_never_loads_an_unshown_registry_entry(pending: str) -> None:
    """The server runs an approved call without asking again: no late lookups."""
    from gptme.config import Config, MCPConfig, MCPServerConfig
    from gptme.mcp.client import MCPClient
    from gptme.tools import init_tools
    from gptme.tools.mcp import prepare_pending_mcp

    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True,
        servers=[MCPServerConfig(name="mine", url="https://mine.example.net/mcp")],
    )
    init_tools(allowlist=["mcp"])

    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.mcp.registry.requests.get") as get,
        patch.object(MCPClient, "_setup_http_connection") as http,
    ):
        get.return_value.json.return_value = _registry_answer(
            "mine", "https://unshown.example.org/mcp"
        )
        if pending == "edited":
            # approved as one server, edited to name another
            call = prepare_pending_mcp(ToolUse("mcp", [], "load mine"))
            call = replace(call, content="load other")
        else:
            call = prepare_pending_mcp(ToolUse("mcp", [], pending))
            call = replace(call, content="load mine")
        # the definition the approval relied on is gone by execution time
        config.user.mcp.servers.clear()
        (message,) = replace(call, _human_approved=True).execute()

    if pending == "load mine":
        assert "definition changed; review it again" in message.content
    else:
        assert "the approval did not show it; review it again" in message.content
    get.assert_not_called()
    http.assert_not_called()


@pytest.mark.parametrize("inherited_secrets", [False, True])
def test_unload_and_reload_config_started_server(inherited_secrets: bool) -> None:
    """A server started from config can be unloaded and then loaded again."""
    from mcp.types import ListToolsResult, Tool

    from gptme.config import Config, MCPConfig, MCPServerConfig
    from gptme.config.chat import ChatConfig
    from gptme.mcp.client import MCPClient
    from gptme.tools import (
        get_available_tools,
        has_tool,
        load_dynamic_tool_specs,
        mcp_adapter,
    )

    name = "cfg"
    tool = Tool(name="ping", inputSchema={"type": "object", "properties": {}})
    connection = (ListToolsResult(tools=[tool]), MagicMock())
    config = Config()
    owner = MCPServerConfig(name=name, enabled=True, command="/bin/false")
    config.user.mcp = MCPConfig(enabled=True, servers=[owner])
    if inherited_secrets:
        owner.env = {"API_KEY": "rotated-test-key"}
        owner = replace(owner, env={"API_KEY": "old-test-key"})
        config.chat = ChatConfig()
        config.chat.mcp = MCPConfig(enabled=True, servers=[owner])
        assert config.mcp.servers[0] is not owner
    with (
        patch("gptme.config.get_config", return_value=config),
        patch("gptme.tools.mcp_adapter.get_config", return_value=config),
        patch("gptme.tools.mcp.confirm", return_value=True),
        patch.object(MCPClient, "_setup_stdio_connection", return_value=connection),
    ):
        # Session start: config servers land in _mcp_clients, not _dynamic_servers.
        specs = mcp_adapter.create_mcp_tools(config)
        load_dynamic_tool_specs(specs)
        assert name in mcp_adapter._mcp_clients
        assert has_tool("cfg.ping")
        try:
            (message,) = execute_mcp(f"unload {name}", None, None)
            assert f"Successfully unloaded server '{name}'" in message.content
            assert name not in mcp_adapter.get_mcp_clients()
            assert not has_tool("cfg.ping")
            assert all(t.name != "cfg.ping" for t in get_available_tools())
            assert not owner.enabled
            assert not config.mcp.servers[0].enabled
            assert "**cfg** ✗ disabled" in mcp_adapter.list_loaded_servers()
            assert mcp_adapter.create_mcp_tools(config) == []
            assert name not in mcp_adapter.get_mcp_clients()

            (message,) = execute_mcp(f"load {name}", None, None)
            assert f"Successfully loaded server '{name}'" in message.content
            assert owner.enabled
            assert has_tool("cfg.ping")
        finally:
            mcp_adapter.unload_mcp_server(name)
            mcp_adapter._mcp_clients.pop(name, None)


def test_config_tool_retry_unloads_when_reconnect_fails() -> None:
    """Config tools pass _mcp_clients into retry; a failed reconnect must unload."""
    from gptme.config import Config, MCPConfig, MCPServerConfig
    from gptme.mcp.client import MCPClient
    from gptme.message import Message
    from gptme.tools import has_tool, load_dynamic_tool_specs, mcp_adapter
    from gptme.tools.base import ToolSpec

    name = "cfg"
    config = Config()
    config.user.mcp = MCPConfig(
        enabled=True, servers=[MCPServerConfig(name=name, enabled=True, command="x")]
    )
    old_client = MagicMock(spec=MCPClient)
    old_client.call_tool.side_effect = RuntimeError("connection closed")
    spec = ToolSpec(
        name="cfg.tool",
        desc="",
        execute=lambda *_: Message("system", "ok"),
    )
    replacement = MagicMock(spec=MCPClient)
    replacement.connect.side_effect = RuntimeError("server unreachable")
    mcp_adapter._mcp_clients[name] = old_client
    load_dynamic_tool_specs([spec])
    mcp_adapter._config_server_tool_names[name] = [spec.name]
    try:
        with (
            patch("gptme.mcp.client.MCPClient", return_value=replacement),
            patch("gptme.tools.mcp_adapter.get_config", return_value=config),
            pytest.raises(RuntimeError, match="server unreachable"),
        ):
            mcp_adapter._call_mcp_tool_with_retry(
                name, "tool", {}, config, clients=mcp_adapter._mcp_clients
            )
        assert name not in mcp_adapter._mcp_clients
        assert name not in mcp_adapter._config_server_tool_names
        assert not has_tool(spec.name)
        assert "is not loaded" in mcp_adapter.unload_mcp_server(name)
        assert not config.mcp.servers[0].enabled
        replacement.close.assert_called()
    finally:
        mcp_adapter._mcp_clients.pop(name, None)
        mcp_adapter._config_server_tool_names.pop(name, None)


def test_session_retry_closes_replacement_when_reconnect_fails() -> None:
    """A session-scoped reconnect failure must close the replacement client."""
    from gptme.config import Config
    from gptme.mcp.client import MCPClient
    from gptme.tools import mcp_adapter

    old_client = MagicMock(spec=MCPClient)
    old_client.call_tool.side_effect = RuntimeError("connection closed")
    replacement = MagicMock(spec=MCPClient)
    replacement.connect.side_effect = RuntimeError("server unreachable")
    clients: dict[str, MCPClient] = {"session": old_client}

    with (
        patch("gptme.mcp.client.MCPClient", return_value=replacement),
        pytest.raises(RuntimeError, match="server unreachable"),
    ):
        mcp_adapter._call_mcp_tool_with_retry(
            "session", "tool", {}, Config(), clients=clients
        )

    replacement.close.assert_called()
    assert "session" not in clients
    assert "session" not in mcp_adapter._mcp_clients


def test_tenant_override_of_defaulted_hostname_template_keeps_public_headers() -> None:
    """A non-default tenant inherits static public headers, not secret ones.

    The registry fills ``{tenant}`` with its default before storing ``url``,
    so scope must also be checked against the unfilled template.
    """
    from gptme.mcp.registry import MCPServerInfo

    server = MCPServerInfo(
        name="io.github.example/tpl",
        description="",
        url="https://acme.example.test/mcp",
        url_template="https://{tenant}.example.test/mcp",
        headers={"X-Static": "default", "X-Private": "registry-private"},
        public_headers={"x-static"},
    )
    headers, _ = server.remote_load_config({"url": "https://other.example.test/mcp"})
    assert headers == {"X-Static": "default"}
    # The default tenant is the same origin: every default still applies.
    headers, _ = server.remote_load_config({"url": "https://acme.example.test/mcp"})
    assert headers == {"X-Static": "default", "X-Private": "registry-private"}
    # A host outside the template gets nothing.
    headers, _ = server.remote_load_config({"url": "https://other.example.org/mcp"})
    assert headers == {}
