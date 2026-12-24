"""Registry servers that gptme has no way to run, such as container images."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from gptme.config import Config
from gptme.mcp.client import MCPClient
from gptme.mcp.registry import MCPRegistry, MCPServerInfo, RegistryResolution
from gptme.tools.mcp_adapter import load_mcp_server


def test_search_says_nothing_about_packages_it_cannot_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A search lists other people's servers; most readers asked about none."""
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {
                "server": {
                    "name": "io.example/container",
                    "packages": [{"registryType": "oci", "identifier": "x/y:1"}],
                }
            }
        ]
    }
    with patch("gptme.mcp.registry.requests.get", return_value=response):
        (server,) = MCPRegistry().search_official_registry("container")
    assert not server.command
    assert [r for r in caplog.records if r.levelno >= logging.INFO] == []


def test_load_says_when_gptme_cannot_run_a_registry_server() -> None:
    info = MCPServerInfo(
        name="io.example/container",
        description="",
        raw={"packages": [{"registryType": "oci", "identifier": "x/y:1"}]},
    )
    with (
        patch("gptme.tools.mcp_adapter.get_config", return_value=Config()),
        patch.object(MCPClient, "connect") as connect,
    ):
        result = load_mcp_server(
            info.name, registry_resolution=RegistryResolution(info.name, info)
        )
    connect.assert_not_called()
    assert "no npm/pypi package or HTTP remote" in result
