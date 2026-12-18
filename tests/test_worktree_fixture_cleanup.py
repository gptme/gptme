"""Test worktrees must not escape pytest's temporary directories."""

import subprocess
from pathlib import Path

import pytest

from gptme.util import git_worktree


@pytest.mark.slow
def test_default_worktree_base_is_test_local(tmp_path: Path) -> None:
    """Even tests mocking subagent cleanup must not use the live worktree base."""
    assert git_worktree.DEFAULT_WORKTREE_BASE.is_relative_to(tmp_path.parent)


@pytest.mark.slow
@pytest.mark.parametrize("test_failed", [False, True])
def test_fixture_removes_retained_worktrees(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    test_failed: bool,
) -> None:
    """Teardown removes retained directories and their git registration on failure too."""
    import conftest

    fixture = getattr(conftest, "isolate_worktree_base", None)
    assert fixture is not None, "Missing isolation for default test worktrees"
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--allow-empty",
            "-m",
            "init",
        ],
        check=True,
        capture_output=True,
    )
    with monkeypatch.context() as patch:
        generator = fixture.__wrapped__(patch, tmp_path_factory)
        next(generator)
        base = git_worktree.DEFAULT_WORKTREE_BASE
        worktree = git_worktree.create_worktree(repo, branch_name="retained-test")
        (worktree / "output.txt").write_text("retained test output\n")
        assert worktree.parent == base
        if test_failed:
            with pytest.raises(RuntimeError, match="test failed"):
                generator.throw(RuntimeError("test failed"))
        else:
            with pytest.raises(StopIteration):
                next(generator)
        assert not base.exists()
        registered = subprocess.run(
            ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert f"worktree {worktree}\n" not in registered
        assert f"worktree {repo}\n" in registered


@pytest.mark.slow
@pytest.mark.parametrize("broken_gitdir", [False, True])
def test_fixture_removes_partial_or_orphaned_worktrees(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    broken_gitdir: bool,
) -> None:
    import conftest

    with monkeypatch.context() as patch:
        fixture = conftest.isolate_worktree_base
        generator = fixture._get_wrapped_function()(patch, tmp_path_factory)
        next(generator)
        base = git_worktree.DEFAULT_WORKTREE_BASE
        partial = base / "partial"
        partial.mkdir()
        if broken_gitdir:
            (partial / ".git").write_text(f"gitdir: {base / 'missing-admin-dir'}\n")
        (partial / "output.txt").write_text("failed worktree setup\n")
        with pytest.raises(StopIteration):
            next(generator)
        assert not base.exists()
