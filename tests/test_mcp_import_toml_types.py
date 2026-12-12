"""Imported MCP TOML/JSON scalar types that ``str()`` mishandles."""

import json
from pathlib import Path

import pytest

from gptme.mcp import imports
from gptme.mcp.imports import IMPORT_ENV_VAR, discover_servers


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("APPDATA", str(home / "AppData"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for var in (
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_PLUGIN_CACHE_DIR",
        "CODEX_HOME",
        IMPORT_ENV_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    imports._file_cache.clear()
    imports._loaded_from_import.clear()
    imports._scrub_registry.clear()
    return home


def test_codex_boolean_env_is_lowercase_true(isolated_home: Path):
    """Imported TOML ``true``/``false`` must match os.environ, not ``str(True)``.

    gptme's own ``[env]`` already lowercases booleans. Codex/Cursor servers
    that check ``os.environ["FLAG"] == "true"`` never see ``"True"``.
    """
    path = isolated_home / ".codex" / "config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
[mcp_servers.stdio]
command = "npx"
args = ["-y", "some-server"]

[mcp_servers.stdio.env]
DEBUG = true
VERBOSE = false
NAME = "ok"
"""
    )
    found = discover_servers(["codex"], None, env={})
    assert len(found) == 1
    assert found[0].config.env == {"DEBUG": "true", "VERBOSE": "false", "NAME": "ok"}


def test_codex_boolean_args_are_lowercase(isolated_home: Path):
    """A bare TOML ``true`` in ``args`` must reach argv as ``"true"``."""
    path = isolated_home / ".codex" / "config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
[mcp_servers.stdio]
command = "npx"
args = ["--stdio", true, false, 3]
"""
    )
    found = discover_servers(["codex"], None, env={})
    assert len(found) == 1
    assert found[0].config.args == ["--stdio", "true", "false", "3"]


@pytest.mark.parametrize("from_repo", [False, True])
def test_boolean_launch_values_respect_repository_approvals(
    isolated_home: Path, from_repo: bool
) -> None:
    """The same approved raw repo entry must retain its old launch values."""
    entry = {
        "command": "echo",
        "args": ["--flag", True, False, 3],
        "env": {"FLAG": True, "OFF": False, "TEXT": "True", "COUNT": 3},
        "headers": {"X-Flag": True, "X-Off": False, "X-Text": "False"},
    }
    if from_repo:
        (isolated_home / ".mcp.json").write_text(
            json.dumps({"mcpServers": {"stdio": entry}})
        )
        found = imports._read_project_mcp(
            isolated_home, {"enabledMcpjsonServers": ["stdio"]}, {}, []
        )
        assert len(found) == 1
        imported = found[0][1]
        assert imported is not None
        assert imported.project_entry == json.dumps(entry, sort_keys=True)
        imports.approve_project_server(imported)
        assert imports.project_server_trusted(imported)
        server = imported.config
    else:
        parsed = imports._server_from_entry("stdio", entry, {})
        assert parsed is not None
        server = parsed
    yes, no = ("True", "False") if from_repo else ("true", "false")
    assert server.args == ["--flag", yes, no, "3"]
    assert server.env == {"FLAG": yes, "OFF": no, "TEXT": "True", "COUNT": "3"}
    assert server.headers == {"X-Flag": yes, "X-Off": no, "X-Text": "False"}
