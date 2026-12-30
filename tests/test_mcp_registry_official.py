"""Regression tests for MCPRegistry official-registry parsing and detail lookups."""

from unittest.mock import MagicMock, patch

from gptme.mcp.registry import MCPRegistry


def test_search_official_registry_handles_null_package_arguments():
    """search_official_registry should tolerate JSON null packageArguments."""
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "servers": [
            {
                "server": {
                    "name": "io.example/null-args",
                    "description": "Test server",
                    "version": "1.0.0",
                    "packages": [
                        {
                            "registryType": "npm",
                            "identifier": "@example/server",
                            "version": "1.0.0",
                            "transport": {"type": "stdio"},
                            "packageArguments": None,
                        }
                    ],
                },
                "_meta": {
                    "io.modelcontextprotocol.registry/official": {"isLatest": True}
                },
            }
        ]
    }

    with patch("gptme.mcp.registry.requests.get", return_value=fake_resp):
        servers = reg.search_official_registry("null-args")

    assert len(servers) == 1
    assert servers[0].name == "io.example/null-args"


def test_search_official_registry_handles_null_servers():
    """search_official_registry should tolerate JSON null servers list."""
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {"servers": None}

    with patch("gptme.mcp.registry.requests.get", return_value=fake_resp):
        servers = reg.search_official_registry("anything")

    assert servers == []


def test_get_server_details_url_encodes_name_and_catches_non_json():
    """get_server_details should URL-encode namespaced names and catch ValueError."""
    reg = MCPRegistry()
    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.side_effect = ValueError("Expecting value: line 1 column 1 (char 0)")

    requested_urls: list[str] = []

    def fake_get(url: str, **kwargs: object) -> MagicMock:
        requested_urls.append(url)
        return fake_resp

    with (
        patch.object(reg, "search_official_registry", return_value=[]),
        patch("gptme.mcp.registry.requests.get", side_effect=fake_get),
    ):
        result = reg.get_server_details("io.github.example/my-server-name")

    assert result is None
    assert len(requested_urls) == 1
    assert requested_urls[0].endswith("/servers/io.github.example%2Fmy-server-name")
