"""Tests for ``gptme-util mcp add`` / ``remove``."""

import copy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import tomlkit
from click.testing import CliRunner

from gptme.cli.cmd_mcp import mcp
from gptme.cli.doctor import _check_mcp_http_server
from gptme.config import Config, MCPConfig, MCPServerConfig, reload_config
from gptme.credentials import get_stored_mcp_secrets, set_stored_mcp_secrets
from gptme.mcp.client import MCPClient
from gptme.mcp.connectors import (
    default_server_name,
    name_from_url,
    with_stored_secrets,
)

SERVED = {
    "name": "dev.served/sqlite",
    "description": "Hosted SQLite",
    "remotes": [
        {
            "type": "streamable-http",
            "url": "https://api.served.dev/mcp",
            "headers": [
                {
                    "name": "Authorization",
                    "value": "Bearer {api_key}",
                    "isRequired": True,
                    "isSecret": True,
                    "variables": {"api_key": {"isRequired": True, "isSecret": True}},
                }
            ],
        }
    ],
}

PACKAGE = {
    "name": "io.example/files",
    "description": "A package server",
    "packages": [
        {
            "registryType": "npm",
            "identifier": "@example/files",
            "transport": {"type": "stdio"},
            "environmentVariables": [
                {"name": "BUCKET", "isRequired": True},
                {"name": "API_KEY", "isSecret": True, "default": "your-key-here"},
                {"name": "MODE", "value": "readonly"},
                {"name": "UNUSED"},
            ],
        }
    ],
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An empty user config; returns the config.toml path."""
    config_dir = tmp_path / "config" / "gptme"
    config_dir.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("GPTME_MCP_IMPORT", "0")
    path = config_dir / "config.toml"
    path.write_text("[prompt]\n\n[env]\n\n[mcp]\nservers = []\n")
    monkeypatch.setattr("gptme.config.user.config_path", str(path))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    reload_config()
    yield path
    monkeypatch.undo()
    reload_config()


@pytest.fixture
def registry(monkeypatch):
    def get(url, params=None, timeout=None):
        assert params["version"] == "latest"
        found = [s for s in (SERVED, PACKAGE) if params["search"] in s["name"]]
        response = MagicMock()
        response.json.return_value = {"servers": [{"server": s} for s in found]}
        return response

    monkeypatch.setattr("gptme.mcp.registry.requests.get", get)


@pytest.fixture
def connections(monkeypatch):
    """Record what a connection would send, without opening one."""
    seen: list[SimpleNamespace] = []
    tools = SimpleNamespace(tools=[SimpleNamespace(name="query", description="SQL")])

    async def http(self, url, headers, use_sse=False, auth=None):
        seen.append(SimpleNamespace(url=url, headers=headers, env=None))
        return tools, MagicMock()

    async def stdio(self, params, errlog=None):
        seen.append(SimpleNamespace(url=None, headers=None, env=params.env))
        return tools, MagicMock()

    monkeypatch.setattr(MCPClient, "_setup_http_connection", http)
    monkeypatch.setattr(MCPClient, "_setup_stdio_connection", stdio)
    return seen


def run(*args, input=None):
    return CliRunner().invoke(mcp, list(args), input=input, catch_exceptions=False)


def servers(path):
    return tomlkit.loads(path.read_text()).unwrap()["mcp"]["servers"]


@pytest.mark.parametrize(
    ("registry_id", "expected"),
    [("dev.served/sqlite", "sqlite"), ("com.stripe/mcp", "stripe")],
)
def test_default_server_name(registry_id, expected):
    assert default_server_name(registry_id) == expected


def test_name_from_url():
    assert name_from_url("https://api.served.dev/mcp") == "served"
    assert name_from_url("http://localhost:8000/mcp") == "localhost"


def test_add_registry_remote_keeps_secret_out_of_config(home, registry, connections):
    result = run("add", "dev.served/sqlite", input="y\nsk-very-secret\n")

    assert result.exit_code == 0, result.output
    assert "https://api.served.dev/mcp" in result.output
    assert "sk-very-secret" not in result.output
    assert "sk-very-secret" not in home.read_text()
    assert servers(home) == [
        {
            "name": "sqlite",
            "enabled": True,
            "url": "https://api.served.dev/mcp",
            "transport": "streamable-http",
        }
    ]
    assert tomlkit.loads(home.read_text())["mcp"]["enabled"] is True
    credentials = home.parent / "credentials.toml"
    assert credentials.stat().st_mode & 0o777 == 0o600
    assert connections[0].headers == {"Authorization": "Bearer sk-very-secret"}


def test_add_declined_writes_nothing(home, registry, connections):
    before = home.read_text()

    result = run("add", "dev.served/sqlite", input="n\n")

    assert result.exit_code == 1
    assert home.read_text() == before
    assert get_stored_mcp_secrets("sqlite") is None
    assert not connections


def test_add_needs_the_exact_registry_id(home, registry, connections):
    result = run("add", "served/sqlite", input="y\n")

    assert result.exit_code == 1
    assert "No registry server" in result.output
    assert not connections


def test_add_package_asks_for_env(home, registry, connections):
    result = run("add", "io.example/files", input="y\nmy-bucket\n\n")

    assert result.exit_code == 0, result.output
    (server,) = servers(home)
    assert server["command"] == "npx"
    assert server["args"] == ["@example/files"]
    assert server["env"] == {"MODE": "readonly"}
    assert "my-bucket" not in home.read_text()
    assert connections[0].env["BUCKET"] == "my-bucket"
    # the optional secret was skipped, and its placeholder default not used
    assert "your-key-here" not in home.read_text()
    stored = get_stored_mcp_secrets("files")
    assert stored
    assert stored[2] == {"BUCKET": "my-bucket"}


def test_add_from_url_then_remove(home, connections):
    result = run(
        "add",
        "--from-url",
        "https://mcp.example.com/mcp",
        "--header",
        "X-Api-Key=abc{123}",
        "--header",
        "Authorization",
        input="y\nBearer tok\n",
    )

    assert result.exit_code == 0, result.output
    assert "abc{123}" not in home.read_text()
    assert connections[0].headers == {
        "X-Api-Key": "abc{123}",
        "Authorization": "Bearer tok",
    }

    result = run("remove", "example")

    assert result.exit_code == 0, result.output
    assert servers(home) == []
    assert get_stored_mcp_secrets("example") is None


def test_add_keeps_existing_servers_and_asks_before_reenabling(home, connections):
    home.write_text(
        '[mcp]\nenabled = false\n\n[[mcp.servers]]\nname = "old"\ncommand = "x"\n'
    )
    reload_config()

    result = run("add", "--from-url", "https://example.com/mcp", input="y\nn\n")

    assert result.exit_code == 0, result.output
    assert "MCP is disabled" in result.output
    assert [s["name"] for s in servers(home)] == ["old", "example"]
    assert tomlkit.loads(home.read_text())["mcp"]["enabled"] is False
    assert not connections


def test_add_refuses_a_taken_name(home, connections):
    run("add", "--from-url", "https://example.com/mcp", input="y\n")

    result = run("add", "--from-url", "https://example.com/other", input="y\n")

    assert result.exit_code == 1
    assert "already exists" in result.output
    assert len(servers(home)) == 1


def test_failed_test_keeps_the_server(home, monkeypatch):
    async def fail(self, *args, **kwargs):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(MCPClient, "_setup_http_connection", fail)

    result = run("add", "--from-url", "https://example.com/mcp", input="y\n")

    assert result.exit_code == 1
    assert "mcp remove example" in result.output
    assert len(servers(home)) == 1


def test_remove_unknown_server(home):
    result = run("remove", "nope")

    assert result.exit_code == 1
    assert "No server named" in result.output


def test_stored_secrets_stay_with_their_server(home, connections):
    run(
        "add",
        "--from-url",
        "https://example.com/mcp",
        "--header",
        "Authorization=Bearer tok",
        input="y\n",
    )
    config = Config.from_workspace(home.parent)
    (server,) = config.mcp.servers
    assert with_stored_secrets(config, server).headers == {
        "Authorization": "Bearer tok"
    }

    elsewhere = MCPServerConfig(name="example", url="https://evil.example.net/mcp")
    assert with_stored_secrets(config, elsewhere).headers == {}

    # `doctor` probes with the stored header too
    with patch("urllib.request.urlopen") as urlopen:
        _check_mcp_http_server(with_stored_secrets(config, server))
    assert urlopen.call_args.args[0].headers == {"Authorization": "Bearer tok"}

    # an identical definition coming from a repository gets nothing either
    project = SimpleNamespace(
        project=SimpleNamespace(mcp=MCPConfig(servers=[server])),
    )
    assert with_stored_secrets(project, server).headers == {}  # type: ignore[arg-type]


def test_orphaned_secrets_do_not_reach_an_imported_copy(home, connections):
    run(
        "add",
        "--from-url",
        "https://example.com/mcp",
        "--header",
        "Authorization=Bearer tok",
        input="y\n",
    )
    config = Config.from_workspace(home.parent)
    (server,) = config.mcp.servers
    # removed by hand; an identical imported definition is then merged into the
    # in-memory user layer, as `mcp test` and `/mcp load` do
    home.write_text("[mcp]\nenabled = true\n")

    assert with_stored_secrets(config, server).headers == {}


def test_secret_variable_default_is_still_asked(home, connections, monkeypatch):
    entry: Any = copy.deepcopy(SERVED)
    variables = entry["remotes"][0]["headers"][0]["variables"]
    variables["api_key"]["default"] = "your-key-here"
    response = MagicMock()
    response.json.return_value = {"servers": [{"server": entry}]}
    monkeypatch.setattr("gptme.mcp.registry.requests.get", lambda *a, **k: response)

    result = run("add", "dev.served/sqlite", input="y\nreal-key\n")

    assert result.exit_code == 0, result.output
    assert "your-key-here" not in home.read_text()
    assert connections[0].headers == {"Authorization": "Bearer real-key"}


def test_add_enables_mcp_disabled_in_config_local(home, connections):
    local = home.parent / "config.local.toml"
    local.write_text("[mcp]\nenabled = false\n")
    reload_config()

    result = run("add", "--from-url", "https://example.com/mcp", input="y\n")

    assert result.exit_code == 0, result.output
    assert tomlkit.loads(local.read_text())["mcp"]["enabled"] is True
    assert connections


def test_malformed_url_is_an_error_not_a_traceback(home):
    result = run("add", "--from-url", "https://[::1")

    assert result.exit_code == 1
    assert "Invalid URL" in result.output


def test_concurrent_credential_writes_keep_every_server(home):
    names = [f"s{i}" for i in range(12)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda n: set_stored_mcp_secrets(n, "d", {}, {"K": n}), names))

    assert all(get_stored_mcp_secrets(name) for name in names)
