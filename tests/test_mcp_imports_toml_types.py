"""Types survive the trip from another client's TOML into an imported server."""

from pathlib import Path

import pytest

from gptme.mcp import imports
from gptme.mcp.imports import discover_servers


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # Path.home() ignores HOME on Windows (it reads USERPROFILE)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("APPDATA", str(home / "AppData"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for var in (
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_PLUGIN_CACHE_DIR",
        "CODEX_HOME",
        imports.IMPORT_ENV_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    imports._file_cache.clear()
    yield home
    imports._file_cache.clear()


def test_codex_boolean_env_is_lowercase_true(isolated_home: Path):
    """A TOML boolean is the env spelling "true"/"false", not Python's "True"."""
    path = isolated_home / ".codex" / "config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """
[mcp_servers.stdio]
command = "npx"

[mcp_servers.stdio.env]
DEBUG = true
QUIET = false
TAG = "KeepMe"

[mcp_servers.remote]
url = "https://example.com/mcp"
http_headers = { "X-Flag" = true }
"""
    )
    found = discover_servers(["codex"], None, env={})
    by_name = {s.config.name: s.config for s in found}

    assert by_name["stdio"].env == {"DEBUG": "true", "QUIET": "false", "TAG": "KeepMe"}
    assert by_name["remote"].headers == {"X-Flag": "true"}
