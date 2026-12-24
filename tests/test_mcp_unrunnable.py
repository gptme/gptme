"""Registry servers that gptme has no way to run, such as container images."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from gptme.config import Config
from gptme.mcp.client import MCPClient
from gptme.mcp.connectors import ConnectorError, plan_from_registry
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


@pytest.mark.parametrize(
    ("package", "reason"),
    [
        (
            {"registryType": "oci", "identifier": "x/y:1"},
            "no npm/pypi package or HTTP remote",
        ),
        (
            {"registryType": "npm", "identifier": "x", "version": "^1.2"},
            "Package needs an exact version, not a tag or range",
        ),
        (
            {"registryType": "pypi", "identifier": "x", "runtimeHint": "docker"},
            "Unsupported runtimeHint",
        ),
    ],
    ids=["container", "version-range", "other-runtime"],
)
def test_load_and_add_say_why_gptme_cannot_run_a_registry_server(
    package: dict[str, str], reason: str
) -> None:
    info = MCPServerInfo(
        name="io.example/server", description="", raw={"packages": [package]}
    )
    with pytest.raises(ConnectorError, match=reason):
        plan_from_registry(info, "server", lambda prompt: "")
    with (
        patch("gptme.tools.mcp_adapter.get_config", return_value=Config()),
        patch.object(MCPClient, "connect") as connect,
    ):
        result = load_mcp_server(
            info.name, registry_resolution=RegistryResolution(info.name, info)
        )
    connect.assert_not_called()
    assert reason in result


def test_a_container_listed_first_does_not_hide_the_npm_package() -> None:
    stdio = {"transport": {"type": "stdio"}}
    response = MagicMock()
    response.json.return_value = {
        "servers": [
            {
                "server": {
                    "name": "io.example/both",
                    "packages": [
                        {"registryType": "oci", "identifier": "x/y:1", **stdio},
                        {
                            "registryType": "npm",
                            "identifier": "x",
                            "version": "1.0.0",
                            **stdio,
                        },
                    ],
                }
            }
        ]
    }
    with patch("gptme.mcp.registry.requests.get", return_value=response):
        (server,) = MCPRegistry().search_official_registry("both")
    assert "x@1.0.0" in server.args
    server.require_pinned_package()
    plan_from_registry(server, "both", lambda prompt: "")
