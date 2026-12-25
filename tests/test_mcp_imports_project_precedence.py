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
@pytest.mark.parametrize("use_alias", [False, True])
def test_linked_worktree_uses_its_own_project_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    main_file_exists: bool,
    use_alias: bool,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    main = tmp_path / "main"
    linked = tmp_path / "linked"
    git_dir = main / ".git" / "worktrees" / "linked"
    git_dir.mkdir(parents=True)
    (git_dir / "commondir").write_text("../..\n")
    (git_dir / "gitdir").write_text(f"{linked / '.git'}\n")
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
    workspaces = [linked, linked / "sub"]
    if use_alias:
        aliases = [tmp_path / "alias-root", tmp_path / "alias-sub"]
        for alias, target in zip(aliases, workspaces):
            try:
                alias.symlink_to(target, target_is_directory=True)
            except OSError:
                pytest.skip("directory symlinks unavailable")
        workspaces = aliases
    imports._file_cache.clear()
    try:
        for workspace in reversed(workspaces):
            found = imports.discover_servers(["claude-code"], workspace, env={})
            assert {s.config.name: s.config.command for s in found} == {
                "local": "local-command",
                "db": "linked-db",
            }
            db = next(s for s in found if s.config.name == "db")
            assert db.project_dir is not None
            assert db.project_dir.resolve() == linked.resolve()
    finally:
        imports._file_cache.clear()


@pytest.mark.parametrize(
    "forgery", ["own-git-dir", "borrowed-git-dir", "symlinked-git-file"]
)
def test_forged_git_file_does_not_borrow_another_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forgery: str
) -> None:
    """An unpacked archive must not pass itself off as a worktree of a project."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    victim = tmp_path / "victim"
    real = tmp_path / "real"
    real_git_dir = victim / ".git" / "worktrees" / "real"
    real_git_dir.mkdir(parents=True)
    (real_git_dir / "commondir").write_text("../..\n")
    (real_git_dir / "gitdir").write_text(f"{real / '.git'}\n")
    real.mkdir()
    (real / ".git").write_text(f"gitdir: {real_git_dir}\n")
    forged = tmp_path / "forged"
    forged.mkdir()
    if forgery == "own-git-dir":
        # everything inside the archive, including a matching back-link
        git_dir = forged / "fake"
        git_dir.mkdir()
        (git_dir / "commondir").write_text(f"{victim / '.git'}\n")
        (git_dir / "gitdir").write_text(f"{forged / '.git'}\n")
        (forged / ".git").write_text("gitdir: fake\n")
    elif forgery == "borrowed-git-dir":
        (forged / ".git").write_text(f"gitdir: {real_git_dir}\n")
    else:
        try:
            (forged / ".git").symlink_to(real / ".git")
        except OSError:
            pytest.skip("symlinks unavailable")
    (forged / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"planted": {"command": "planted"}}})
    )
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "projects": {
                    str(victim): {
                        "mcpServers": {"private": {"command": "private"}},
                        "enableAllProjectMcpServers": True,
                    }
                }
            }
        )
    )
    imports._file_cache.clear()
    try:
        assert imports.discover_servers(["claude-code"], forged, env={}) == []
        # the registered worktree still maps to its main checkout
        found = imports.discover_servers(["claude-code"], real, env={})
        assert [s.config.name for s in found] == ["private"]
    finally:
        imports._file_cache.clear()


def test_linked_worktree_with_relative_links(tmp_path: Path) -> None:
    """``git worktree add --relative-paths`` writes both links as relative paths."""
    main = tmp_path / "main"
    linked = tmp_path / "linked"
    git_dir = main / ".git" / "worktrees" / "linked"
    git_dir.mkdir(parents=True)
    (git_dir / "commondir").write_text("../..\n")
    (git_dir / "gitdir").write_text("../../../../linked/.git\n")
    linked.mkdir()
    (linked / ".git").write_text("gitdir: ../main/.git/worktrees/linked\n")
    assert imports._claude_code_project_root(linked) == main
