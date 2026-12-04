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


@pytest.mark.parametrize("main_file_exists", [False, True])
def test_linked_worktree_uses_its_own_project_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, main_file_exists: bool
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    main = tmp_path / "main"
    linked = tmp_path / "linked"
    git_dir = main / ".git" / "worktrees" / "linked"
    git_dir.mkdir(parents=True)
    (git_dir / "commondir").write_text("../..\n")
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {git_dir}\n")
    (linked / "sub").mkdir()
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "projects": {
                    str(main): {
                        "mcpServers": {"local": {"command": "local-command"}},
                        "enabledMcpjsonServers": ["db"],
                    }
                }
            }
        )
    )
    (linked / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"db": {"command": "linked-db"}}})
    )
    if main_file_exists:
        (main / ".mcp.json").write_text(
            json.dumps({"mcpServers": {"db": {"command": "main-db"}}})
        )
    imports._file_cache.clear()
    try:
        for workspace in (linked, linked / "sub"):
            found = imports.discover_servers(["claude-code"], workspace, env={})
            assert {s.config.name: s.config.command for s in found} == {
                "local": "local-command",
                "db": "linked-db",
            }
            db = next(s for s in found if s.config.name == "db")
            assert db.project_dir == linked
    finally:
        imports._file_cache.clear()
