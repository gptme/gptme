"""MCP import discovery uses the bound session workspace (gptme/gptme#5506)."""

import contextvars
import json
from pathlib import Path

import pytest

from gptme.config import Config, MCPConfig
from gptme.mcp import imports
from gptme.mcp.imports import IMPORT_ENV_VAR, get_imported_servers


@pytest.fixture
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("APPDATA", str(home / "AppData"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    for var in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", IMPORT_ENV_VAR):
        monkeypatch.delenv(var, raising=False)
    imports._file_cache.clear()
    return home


def _names(config: Config) -> list[str]:
    return [s.config.name for s in get_imported_servers(config)]


def test_bound_discovery_workspace_overrides_launch_cwd(
    isolated_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An ACP process launched outside the repo discovers the session's servers.

    Binding only changes discovery: the process cwd (and so shell cwd) stays.
    """
    workspace = tmp_path / "repo"
    workspace.mkdir()
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.chdir(launch)
    (isolated_home / ".claude.json").write_text(
        json.dumps(
            {"projects": {str(workspace): {"mcpServers": {"local": {"command": "z"}}}}}
        )
    )
    config = Config()
    config.user.mcp = MCPConfig(enabled=True, servers=[])
    assert _names(config) == []

    def bound() -> list[str]:
        imports.set_discovery_workspace(workspace)
        return _names(config)

    assert contextvars.copy_context().run(bound) == ["local"]
    assert Path.cwd() == launch
    # Unbound again outside that context.
    assert _names(config) == []
