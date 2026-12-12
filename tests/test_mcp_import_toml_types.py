"""Imported MCP TOML/JSON scalar types that ``str()`` mishandles."""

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
