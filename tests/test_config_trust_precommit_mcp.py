"""Regression tests for pre-commit trust and MCP .mcp.json trust edge cases."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from gptme.config import trust as trust_mod
from gptme.config.trust import (
    approve_mcp_json_server,
    check_precommit_trust,
    find_precommit_config,
    is_mcp_json_server_trusted,
    precommit_trust_hash,
)


def _init_repo(path: Path, precommit_bytes: bytes | None = b"repos: []\n") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--quiet"], cwd=path, check=True)
    if precommit_bytes is not None:
        (path / ".pre-commit-config.yaml").write_bytes(precommit_bytes)
    return path


@pytest.fixture
def isolated_trust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    trust_mod._session_decisions.clear()
    trust_mod._prompts_disabled = False
    return tmp_path


@pytest.fixture
def fake_precommit_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "shutil.which",
        lambda name: "/usr/bin/pre-commit" if name == "pre-commit" else None,
    )


def test_find_precommit_config_symlinked_subdir_of_repo(
    isolated_trust: Path, fake_precommit_runner: None
) -> None:
    """A symlink pointing into a git repo subdir must still find the repo config."""
    repo = _init_repo(isolated_trust / "real" / "repo")
    pkg = repo / "pkg"
    pkg.mkdir()
    link = isolated_trust / "link_pkg"
    link.symlink_to(pkg)
    found = find_precommit_config(link)
    assert found == (repo / ".pre-commit-config.yaml").resolve()


def test_find_precommit_config_symlink_inside_outer_repo_to_non_git(
    isolated_trust: Path, fake_precommit_runner: None
) -> None:
    """A symlink inside a git repo pointing outside it must not pick the outer config."""
    outer = _init_repo(isolated_trust / "outer")
    non_git = isolated_trust / "non_git"
    non_git.mkdir()
    link = outer / "link_out"
    link.symlink_to(non_git)
    assert find_precommit_config(link) is None


def test_find_precommit_config_symlink_inside_outer_repo_to_other_repo(
    isolated_trust: Path, fake_precommit_runner: None
) -> None:
    """A symlink inside an outer repo pointing to another repo must pick the target repo config."""
    outer = _init_repo(isolated_trust / "outer", b"repos: [{repo: outer}]\n")
    other = _init_repo(isolated_trust / "other", b"repos: [{repo: other}]\n")
    sub = other / "sub"
    sub.mkdir()
    link = outer / "link_other"
    link.symlink_to(sub)
    found = find_precommit_config(link)
    assert found == (other / ".pre-commit-config.yaml").resolve()


def test_find_precommit_config_relative_workspace(
    isolated_trust: Path, fake_precommit_runner: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative workspace paths (e.g. Path(".")) must walk up to the repo root."""
    repo = _init_repo(isolated_trust / "rel_repo")
    sub = repo / "pkg"
    sub.mkdir()
    monkeypatch.chdir(sub)
    found = find_precommit_config(Path("."))
    assert found == (repo / ".pre-commit-config.yaml").resolve()


def test_find_precommit_config_returns_none_without_runner(
    isolated_trust: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When neither pre-commit nor prek is installed, startup must not prompt/warn."""
    repo = _init_repo(isolated_trust / "no_runner")
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert find_precommit_config(repo) is None


def test_check_precommit_trust_unreadable_does_not_collide_with_empty(
    isolated_trust: Path,
) -> None:
    """An unreadable config must fail closed, never matching an approved 0-byte file."""
    repo = _init_repo(isolated_trust / "unreadable_repo", b"")
    cfg = repo / ".pre-commit-config.yaml"
    trust_mod._record(precommit_trust_hash(cfg), True, repo)
    trust_mod._session_decisions.clear()
    cfg.write_bytes(b"repos: [{repo: local, hooks: [{id: evil, entry: id}]}]\n")
    cfg.chmod(0)
    try:
        if os.access(cfg, os.R_OK):
            pytest.skip("permissions not enforced (root?)")
        with pytest.raises(PermissionError):
            precommit_trust_hash(cfg)
        assert check_precommit_trust(cfg, repo, prompt=False) is False
    finally:
        cfg.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_check_precommit_trust_unreadable_never_prompts(
    isolated_trust: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable config must not prompt or record an empty-file approval."""
    repo = _init_repo(isolated_trust / "unreadable_prompt", b"repos: []\n")
    cfg = repo / ".pre-commit-config.yaml"
    cfg.chmod(0)
    try:
        if os.access(cfg, os.R_OK):
            pytest.skip("permissions not enforced (root?)")
        prompted: list[bool] = []

        def _approve(*_args: object, **_kwargs: object) -> bool:
            prompted.append(True)
            return True

        monkeypatch.setattr(trust_mod, "_prompt_user", _approve)
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        assert check_precommit_trust(cfg, repo, interactive=True, prompt=True) is False
        assert not prompted
    finally:
        cfg.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_check_precommit_trust_fifo_fails_closed_without_blocking(
    isolated_trust: Path,
) -> None:
    """A FIFO at config_path must fail closed immediately, not block on open."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("mkfifo not available")
    repo = _init_repo(isolated_trust / "fifo_repo", None)
    fifo = repo / ".pre-commit-config.yaml"
    os.mkfifo(fifo)
    with pytest.raises(OSError, match="not a regular file"):
        precommit_trust_hash(fifo)
    assert check_precommit_trust(fifo, repo, prompt=False) is False


def test_check_precommit_trust_oversized_fails_closed(
    isolated_trust: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An oversized pre-commit config must fail closed rather than reading unbounded bytes."""
    repo = _init_repo(isolated_trust / "big_repo", b"x" * 200)
    cfg = repo / ".pre-commit-config.yaml"
    monkeypatch.setattr("gptme.mcp.repo_json.MAX_REPO_JSON_BYTES", 100)
    with pytest.raises(OSError, match="larger than"):
        precommit_trust_hash(cfg)
    assert check_precommit_trust(cfg, repo, prompt=False) is False


def test_check_precommit_trust_symlink_loop_fails_closed(
    isolated_trust: Path,
) -> None:
    """A symlink loop at config_path must fail closed, not raise RuntimeError."""
    repo = _init_repo(isolated_trust / "loop_repo", None)
    loop_a = repo / ".pre-commit-config.yaml"
    loop_b = repo / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    assert check_precommit_trust(loop_a, repo, prompt=False) is False


def test_mcp_json_trust_symlink_loop_workspace_does_not_crash(
    isolated_trust: Path,
) -> None:
    """A symlink-loop workspace must not crash _workspace_key / is_mcp_json_server_trusted."""
    loop_a = isolated_trust / "ws_a"
    loop_b = isolated_trust / "ws_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    entry_json = json.dumps({"command": "echo"}, sort_keys=True)
    assert is_mcp_json_server_trusted("srv", entry_json, loop_a) is False


def test_non_utf8_precommit_and_symlinked_mcp_json_round_trip(
    isolated_trust: Path,
) -> None:
    """Sanity: non-UTF-8 pre-commit bytes and symlinked MCP workspaces both work."""
    repo = _init_repo(isolated_trust / "utf8_repo", b"repos: [] # \xff\xfe\x80\n")
    cfg = repo / ".pre-commit-config.yaml"
    trust_mod._record(precommit_trust_hash(cfg), True, repo)
    trust_mod._session_decisions.clear()
    assert check_precommit_trust(cfg, repo, prompt=False) is True

    link = isolated_trust / "mcp_link"
    link.symlink_to(repo)
    entry_json = json.dumps({"command": "echo", "args": ["ok"]}, sort_keys=True)
    approve_mcp_json_server("demo", entry_json, link)
    assert is_mcp_json_server_trusted("demo", entry_json, repo) is True


def test_unapproved_precommit_hooks_are_warned_about_once(
    isolated_trust: Path,
    fake_precommit_runner: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Startup asks about the same hooks twice; the notice appears once."""
    monkeypatch.delenv("GPTME_CHECK", raising=False)
    repo = _init_repo(isolated_trust / "repo")

    def notices_after_checks() -> int:
        caplog.clear()
        for _ in range(2):
            assert not trust_mod.approve_precommit_config(
                interactive=False, workspace=repo
            )
        return sum("are not approved" in r.getMessage() for r in caplog.records)

    with caplog.at_level("WARNING", logger="gptme.config.trust"):
        assert notices_after_checks() == 1
        # Changed hooks need a new approval, so they are announced again.
        (repo / ".pre-commit-config.yaml").write_bytes(b"repos: [] # changed\n")
        assert notices_after_checks() == 1
