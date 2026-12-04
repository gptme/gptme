"""Project-record precedence when importing Claude Code MCP servers."""

import json
from pathlib import Path

import pytest

from gptme.mcp import imports


def test_claude_code_subdirectory_record_takes_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    repo = tmp_path / "repo"
    sub = repo / "sub"
    sub.mkdir(parents=True)
    (repo / ".git").mkdir()
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "mcpServers": {"off-here": {"command": "user-command"}},
                "projects": {
                    str(repo): {
                        "mcpServers": {"shared": {"command": "root-command"}},
                        "enabledMcpjsonServers": ["root-project"],
                    },
                    str(sub): {
                        "mcpServers": {"shared": {"command": "sub-command"}},
                        "disabledMcpServers": ["off-here"],
                        "enabledMcpjsonServers": ["sub-project"],
                    },
                },
            }
        )
    )
    for directory, name in ((repo, "root-project"), (sub, "sub-project")):
        (directory / ".mcp.json").write_text(
            json.dumps({"mcpServers": {name: {"command": name}}})
        )
    imports._file_cache.clear()
    try:
        found = imports.discover_servers(["claude-code"], sub, env={})
        assert {s.config.name: s.config.command for s in found} == {
            "shared": "sub-command",
            "sub-project": "sub-project",
        }
    finally:
        imports._file_cache.clear()
