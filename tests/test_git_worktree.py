"""Tests for git worktree utilities used by subagent isolation."""

import subprocess
from pathlib import Path

import pytest

from gptme.tools.subagent.types import preserved_notice
from gptme.util.git_worktree import (
    cleanup_worktree,
    commit_leftovers,
    create_worktree,
    get_git_root,
    has_changes,
)


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """Create a temporary git repository for testing."""
    repo = tmp_path / "test-repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    # Use a non-master branch to avoid global git hooks blocking master commits
    subprocess.run(
        ["git", "checkout", "-b", "main"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    # Create initial commit (worktree requires at least one commit)
    (repo / "README.md").write_text("# Test\n")
    subprocess.run(["git", "add", "."], cwd=repo, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "--no-verify", "-m", "init"],
        cwd=repo,
        capture_output=True,
        check=True,
    )
    return repo


def test_get_git_root(git_repo: Path):
    """Test finding git root from a subdirectory."""
    subdir = git_repo / "sub" / "dir"
    subdir.mkdir(parents=True)
    root = get_git_root(subdir)
    assert root == git_repo


def test_get_git_root_not_git(tmp_path: Path):
    """Test get_git_root returns None when not in a git repo."""
    non_repo = tmp_path / "not-a-repo"
    non_repo.mkdir()
    assert get_git_root(non_repo) is None


def test_create_worktree(git_repo: Path, tmp_path: Path):
    """Test creating a git worktree."""
    worktree_base = tmp_path / "worktrees"
    wt = create_worktree(
        git_repo, branch_name="test-branch", worktree_base=worktree_base
    )

    assert wt.exists()
    assert (wt / "README.md").exists()
    assert (wt / "README.md").read_text() == "# Test\n"

    # Verify the worktree is listed by git
    result = subprocess.run(
        ["git", "worktree", "list"],
        check=False,
        cwd=git_repo,
        capture_output=True,
        text=True,
    )
    assert "test-branch" in result.stdout

    # Cleanup
    cleanup_worktree(wt, git_repo)


def test_create_worktree_auto_branch(git_repo: Path, tmp_path: Path):
    """Test creating a worktree with auto-generated branch name."""
    worktree_base = tmp_path / "worktrees"
    wt = create_worktree(git_repo, worktree_base=worktree_base)

    assert wt.exists()
    assert (wt / "README.md").exists()

    # Branch name should start with "subagent-"
    result = subprocess.run(
        ["git", "branch", "--list"],
        check=False,
        cwd=wt,
        capture_output=True,
        text=True,
    )
    assert "subagent-" in result.stdout

    cleanup_worktree(wt, git_repo)


def test_cleanup_worktree(git_repo: Path, tmp_path: Path):
    """Test cleaning up a git worktree removes the directory and the branch."""
    worktree_base = tmp_path / "worktrees"
    wt = create_worktree(
        git_repo, branch_name="cleanup-test", worktree_base=worktree_base
    )
    assert wt.exists()

    # Verify branch exists before cleanup
    result = subprocess.run(
        ["git", "branch", "--list", "cleanup-test"],
        check=False,
        cwd=git_repo,
        capture_output=True,
        text=True,
    )
    assert "cleanup-test" in result.stdout, "Branch should exist before cleanup"

    cleanup_worktree(wt, git_repo)
    assert not wt.exists()

    # Verify worktree is no longer listed
    result = subprocess.run(
        ["git", "worktree", "list"],
        check=False,
        cwd=git_repo,
        capture_output=True,
        text=True,
    )
    assert "cleanup-test" not in result.stdout

    # Verify the branch was deleted (the key fix — git worktree remove alone
    # removes the working tree but leaves the branch behind, causing branch pollution)
    result = subprocess.run(
        ["git", "branch", "--list", "cleanup-test"],
        check=False,
        cwd=git_repo,
        capture_output=True,
        text=True,
    )
    assert "cleanup-test" not in result.stdout, (
        "Branch should be deleted after cleanup_worktree() — "
        "git worktree remove only removes the directory, not the branch"
    )


def test_cleanup_nonexistent_worktree(tmp_path: Path):
    """Test cleanup of already-removed worktree doesn't error."""
    fake_path = tmp_path / "nonexistent"
    # Should not raise
    cleanup_worktree(fake_path)


def test_cleanup_worktree_slash_branch(git_repo: Path, tmp_path: Path) -> None:
    """Cleanup must not delete an unrelated branch matching the directory name."""
    subprocess.run(
        ["git", "branch", "task"], cwd=git_repo, capture_output=True, check=True
    )
    wt = create_worktree(
        git_repo, branch_name="feature/task", worktree_base=tmp_path / "worktrees"
    )

    cleanup_worktree(wt, git_repo)

    assert not wt.exists()
    branches = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "task" in branches, "Unrelated branch must survive cleanup"
    assert "feature/task" not in branches, "Worktree branch should be removed"


def test_cleanup_preserves_full_branch_name(git_repo: Path, tmp_path: Path) -> None:
    """Smart cleanup returns the full name of a preserved worktree branch."""
    wt = create_worktree(
        git_repo, branch_name="feature/task", worktree_base=tmp_path / "worktrees"
    )
    (wt / "README.md").write_text("changed\n")

    preserved = cleanup_worktree(wt, git_repo, keep_branch_if_changed=True)

    assert preserved == "feature/task"
    assert not wt.exists()


def test_cleanup_does_not_delete_switched_branch(
    git_repo: Path, tmp_path: Path
) -> None:
    """Switching HEAD must not transfer branch ownership to gptme."""
    subprocess.run(
        ["git", "branch", "user-saved"], cwd=git_repo, capture_output=True, check=True
    )
    wt = create_worktree(
        git_repo, branch_name="subagent-owned", worktree_base=tmp_path / "worktrees"
    )
    subprocess.run(
        ["git", "checkout", "user-saved"], cwd=wt, capture_output=True, check=True
    )

    cleanup_worktree(wt, git_repo)

    branches = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "user-saved" in branches
    assert "subagent-owned" not in branches


def test_cleanup_without_ownership_retains_branch(
    git_repo: Path, tmp_path: Path
) -> None:
    """Legacy and external worktrees must not have their branch names guessed."""
    wt = tmp_path / "external"
    subprocess.run(
        ["git", "worktree", "add", str(wt), "-b", "external"],
        cwd=git_repo,
        capture_output=True,
        check=True,
    )

    cleanup_worktree(wt, git_repo)

    assert not wt.exists()
    result = subprocess.run(
        ["git", "show-ref", "--verify", "refs/heads/external"],
        cwd=git_repo,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0


def test_worktree_isolation(git_repo: Path, tmp_path: Path):
    """Test that changes in worktree don't affect main repo."""
    worktree_base = tmp_path / "worktrees"
    wt = create_worktree(git_repo, branch_name="isolated", worktree_base=worktree_base)

    # Create a file in the worktree
    (wt / "new_file.txt").write_text("worktree change\n")

    # Main repo should not have the file
    assert not (git_repo / "new_file.txt").exists()

    # Main repo README should still be unchanged
    assert (git_repo / "README.md").read_text() == "# Test\n"

    cleanup_worktree(wt, git_repo)


# ---------------------------------------------------------------------------
# Tests for has_changes() and smart cleanup (keep_branch_if_changed)
# ---------------------------------------------------------------------------


def test_has_changes_clean_worktree(git_repo: Path, tmp_path: Path):
    """has_changes() returns False for a fresh worktree with no modifications."""
    wt = create_worktree(
        git_repo,
        branch_name="clean-wt",
        worktree_base=tmp_path / "worktrees",
    )
    try:
        assert not has_changes(wt), "Fresh worktree should have no changes"
    finally:
        cleanup_worktree(wt, git_repo)


def test_has_changes_uncommitted_file(git_repo: Path, tmp_path: Path):
    """has_changes() returns True when there are uncommitted file modifications."""
    wt = create_worktree(
        git_repo,
        branch_name="dirty-wt",
        worktree_base=tmp_path / "worktrees",
    )
    try:
        (wt / "new_file.txt").write_text("change\n")
        assert has_changes(wt), "Worktree with new file should show changes"
    finally:
        cleanup_worktree(wt, git_repo)


def test_has_changes_committed(git_repo: Path, tmp_path: Path):
    """has_changes() returns True for a committed change on the worktree branch."""
    wt = create_worktree(
        git_repo,
        branch_name="committed-wt",
        worktree_base=tmp_path / "worktrees",
    )
    try:
        (wt / "new_file.txt").write_text("change\n")
        subprocess.run(["git", "add", "."], cwd=wt, capture_output=True, check=True)
        subprocess.run(
            ["git", "commit", "--no-verify", "-m", "worktree commit"],
            cwd=wt,
            capture_output=True,
            check=True,
        )
        # The worktree has a commit not in the main repo
        assert has_changes(wt), "Worktree with local commit should show changes"
    finally:
        cleanup_worktree(wt, git_repo)


def test_cleanup_keeps_branch_when_changed(git_repo: Path, tmp_path: Path):
    """cleanup_worktree keep_branch_if_changed=True preserves branch when worktree has changes."""
    branch = "changed-wt"
    wt = create_worktree(
        git_repo,
        branch_name=branch,
        worktree_base=tmp_path / "worktrees",
    )

    # Add an uncommitted file to make the worktree dirty
    (wt / "agent_output.txt").write_text("result\n")

    preserved = cleanup_worktree(wt, git_repo, keep_branch_if_changed=True)

    # Working tree should be gone
    assert not wt.exists(), "Worktree directory should be removed"
    # Branch should be preserved and returned
    assert preserved == branch

    result = subprocess.run(
        ["git", "branch", "--list", branch],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert branch in result.stdout, "Branch should be preserved when there are changes"

    # Manual cleanup of the preserved branch
    subprocess.run(
        ["git", "branch", "-D", branch],
        cwd=git_repo,
        capture_output=True,
        check=False,
    )


def test_cleanup_removes_branch_when_unchanged(git_repo: Path, tmp_path: Path):
    """cleanup_worktree keep_branch_if_changed=True removes branch when worktree is clean."""
    branch = "clean-keep"
    wt = create_worktree(
        git_repo,
        branch_name=branch,
        worktree_base=tmp_path / "worktrees",
    )

    preserved = cleanup_worktree(wt, git_repo, keep_branch_if_changed=True)

    # No changes → full cleanup
    assert preserved is None
    assert not wt.exists()

    result = subprocess.run(
        ["git", "branch", "--list", branch],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert branch not in result.stdout, (
        "Branch should be deleted when worktree is clean"
    )


def test_two_worktrees_are_isolated(git_repo: Path, tmp_path: Path):
    """Changes in one worktree do not appear in another worktree."""
    base = tmp_path / "worktrees"
    wt_a = create_worktree(git_repo, branch_name="agent-a", worktree_base=base)
    wt_b = create_worktree(git_repo, branch_name="agent-b", worktree_base=base)

    try:
        (wt_a / "a_output.txt").write_text("from A\n")
        (wt_b / "b_output.txt").write_text("from B\n")

        assert not (wt_a / "b_output.txt").exists(), "A should not see B's files"
        assert not (wt_b / "a_output.txt").exists(), "B should not see A's files"
        assert not (git_repo / "a_output.txt").exists(), "main repo unaffected by A"
        assert not (git_repo / "b_output.txt").exists(), "main repo unaffected by B"
    finally:
        cleanup_worktree(wt_a, git_repo)
        cleanup_worktree(wt_b, git_repo)


def test_cleanup_worktree_without_repo_path(git_repo: Path, tmp_path: Path):
    """cleanup_worktree(wt) with default repo_path=None deletes the worktree and branch cleanly."""
    branch = "cleanup-default-repo"
    wt = create_worktree(
        git_repo,
        branch_name=branch,
        worktree_base=tmp_path / "worktrees",
    )

    cleanup_worktree(wt)

    assert not wt.exists(), "Worktree directory should be removed"
    result = subprocess.run(
        ["git", "branch", "--list", branch],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    )
    assert branch not in result.stdout, (
        "Worktree branch should be deleted when repo_path is omitted"
    )


def test_cleanup_worktree_without_repo_path_non_git_dir(tmp_path: Path):
    """cleanup_worktree(path) falls back cleanly when path is not a git worktree."""
    plain_dir = tmp_path / "not-a-git-repo"
    plain_dir.mkdir()
    (plain_dir / "file.txt").write_text("hello")

    cleanup_worktree(plain_dir)

    assert not plain_dir.exists()


def test_cleanup_worktree_ignores_prune_oserror(
    git_repo: Path, tmp_path: Path, monkeypatch
):
    """cleanup_worktree ignores OSError during final worktree prune."""
    wt = create_worktree(
        git_repo,
        branch_name="cleanup-prune-oserror",
        worktree_base=tmp_path / "worktrees",
    )
    real_run = subprocess.run

    def flaky_prune(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "prune" in cmd:
            raise OSError("simulated prune failure")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", flaky_prune)

    cleanup_worktree(wt)

    assert not wt.exists()


_COMMIT = "echo work > new.py; git add new.py; git commit -q --no-verify -m work"


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (f"git checkout -q -b feature; {_COMMIT}", "feature"),
        (f"{_COMMIT}; git checkout -q -b feature", "feature"),
        (f"git branch -m feature; {_COMMIT}", "feature"),
        (f"git checkout -q --detach; {_COMMIT}", "sub"),
        (
            f"{_COMMIT}; git checkout -q --detach HEAD~1; {_COMMIT.replace('new', 'b')}",
            "sub-detached",
        ),
        (f"{_COMMIT}; git checkout -q other", "sub"),
        ("git checkout -q other", None),
        ("git checkout -q --detach other", None),
        ("git checkout -q -b feature", None),
        ("git branch -m feature", None),
        (f"git checkout -q --detach; {_COMMIT}; git tag done", "sub"),
        (f"git checkout -q -b feature; {_COMMIT}; git checkout -q --detach", "feature"),
        (
            f"git checkout -q --detach; {_COMMIT}; git branch -D sub; git checkout -q -b sub",
            "sub",
        ),
        (
            f"git checkout -q --detach; {_COMMIT}; git branch -D sub; git checkout -q -b feature",
            "feature",
        ),
        (
            (
                f"git checkout -q --detach; {_COMMIT}; git branch -D sub; "
                "git checkout -q -b sub; git checkout -q other"
            ),
            "sub",
        ),
        (f"git checkout -q -b feature; {_COMMIT}; git checkout -q sub", "feature"),
        (f"git checkout -q -b feature; {_COMMIT}; git checkout -q other", "feature"),
    ],
    ids=[
        "own-branch",
        "own-branch-after-commit",
        "renamed",
        "detached",
        "detached-beside-commits",
        "commit-then-visit",
        "visit",
        "visit-detached",
        "empty-branch",
        "renamed-empty",
        "detached-and-tagged",
        "own-branch-then-detached",
        "recreated-on-its-branch",
        "recreated-as-feature",
        "recreated-then-visit",
        "feature-then-back",
        "feature-then-other",
    ],
)
def test_cleanup_names_the_branch_that_has_the_commits(
    git_repo: Path, tmp_path: Path, script: str, expected: str | None
) -> None:
    """The commits of a subagent stay on a branch, and that branch is returned."""

    def git(cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()

    # A branch with a commit that isn't the subagent's.
    start = git(git_repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(git_repo, "checkout", "-q", "-b", "other")
    git(git_repo, "commit", "-q", "--no-verify", "--allow-empty", "-m", "other")
    git(git_repo, "checkout", "-q", start)

    wt = create_worktree(git_repo, branch_name="sub", worktree_base=tmp_path / "wts")
    subprocess.run(["bash", "-ec", script], cwd=wt, capture_output=True, check=True)
    made = set(git(wt, "log", "-g", "--format=%H %s", "HEAD").splitlines())

    kept = cleanup_worktree(wt, git_repo, keep_branch_if_changed=True)

    assert kept == expected
    assert not wt.exists()
    reachable = git(git_repo, "log", "--branches", "--format=%H %s").splitlines()
    assert made <= set(reachable)
    branches = git(git_repo, "branch", "--format=%(refname:short)").splitlines()
    # The branch gptme made goes, unless it has commits that no other branch has.
    assert ("sub" in branches) == (expected in ("sub", "sub-detached"))
    if expected:
        names = git(git_repo, "ls-tree", "--name-only", expected).splitlines()
        assert {"new.py", "b.py"} & set(names)


def _drop_head_reflog(worktree: Path) -> None:
    git_dir = Path(
        subprocess.run(
            ["git", "rev-parse", "--absolute-git-dir"],
            cwd=worktree,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    (git_dir / "logs" / "HEAD").unlink()


def test_cleanup_keeps_owned_commits_when_head_reflog_is_gone(
    git_repo: Path, tmp_path: Path
) -> None:
    """core.logAllRefUpdates off, or an expired HEAD log, must not drop a commit."""
    wt = create_worktree(git_repo, branch_name="sub", worktree_base=tmp_path / "wts")
    subprocess.run(["bash", "-ec", _COMMIT], cwd=wt, capture_output=True, check=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=wt, capture_output=True, text=True, check=True
    ).stdout.strip()
    _drop_head_reflog(wt)

    assert cleanup_worktree(wt, git_repo, keep_branch_if_changed=True) == "sub"
    contained = subprocess.run(
        ["git", "branch", "--contains", commit],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "sub" in contained


def test_cleanup_keeps_a_recreated_branch_when_head_reflog_is_gone(
    git_repo: Path, tmp_path: Path
) -> None:
    """The branch created at the commit is the work, even with no HEAD reflog."""
    wt = create_worktree(git_repo, branch_name="sub", worktree_base=tmp_path / "wts")
    script = f"git checkout -q --detach; {_COMMIT}; git branch -D sub; git checkout -q -b sub"
    subprocess.run(["bash", "-ec", script], cwd=wt, capture_output=True, check=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=wt, capture_output=True, text=True, check=True
    ).stdout.strip()
    _drop_head_reflog(wt)

    assert cleanup_worktree(wt, git_repo, keep_branch_if_changed=True) == "sub"
    contained = subprocess.run(
        ["git", "branch", "--contains", commit],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "sub" in contained


def test_commit_leftovers_uses_the_branch_name_above_the_opening_commit(
    git_repo: Path, tmp_path: Path
) -> None:
    """Uncommitted files still land on the branch when the marker has two lines."""
    wt = create_worktree(git_repo, branch_name="sub", worktree_base=tmp_path / "wts")
    (wt / "left.py").write_text("x = 1\n")

    assert commit_leftovers(wt) is True
    committed = subprocess.run(
        ["git", "show", "--format=", "--name-only", "HEAD"],
        cwd=wt,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "left.py" in committed.splitlines()


def test_cleanup_does_not_keep_an_untouched_branch_from_another_worktree(
    git_repo: Path, tmp_path: Path
) -> None:
    """Opening from another worktree's commit is not new work of its own."""
    feature = create_worktree(
        git_repo, branch_name="feature", worktree_base=tmp_path / "wts"
    )
    subprocess.run(
        ["git", "commit", "-q", "--no-verify", "--allow-empty", "-m", "feature"],
        cwd=feature,
        check=True,
    )
    primary = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    opened = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=feature,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert opened != primary

    sub = create_worktree(feature, branch_name="sub", worktree_base=tmp_path / "wts")
    assert cleanup_worktree(sub, git_repo, keep_branch_if_changed=True) is None
    branches = subprocess.run(
        ["git", "branch", "--format=%(refname:short)"],
        cwd=git_repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "sub" not in branches


def test_old_marker_does_not_use_the_primary_worktree_head(
    git_repo: Path, tmp_path: Path
) -> None:
    """A marker with only the branch name does not compare against primary HEAD."""
    feature = create_worktree(
        git_repo, branch_name="feature", worktree_base=tmp_path / "wts"
    )
    subprocess.run(
        ["git", "commit", "-q", "--no-verify", "--allow-empty", "-m", "feature"],
        cwd=feature,
        check=True,
    )
    sub = create_worktree(feature, branch_name="sub", worktree_base=tmp_path / "wts")
    git_dir = Path(
        subprocess.run(
            ["git", "rev-parse", "--absolute-git-dir"],
            cwd=sub,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    (git_dir / "gptme-created-branch").write_text("sub\n", encoding="utf-8")

    assert cleanup_worktree(sub, git_repo, keep_branch_if_changed=True) is None


def test_cleanup_keeps_the_folder_when_commits_cannot_be_saved(
    git_repo: Path, tmp_path: Path
) -> None:
    """Commits on a detached HEAD aren't dropped if no branch can take them."""
    wt = create_worktree(git_repo, branch_name="sub", worktree_base=tmp_path / "wts")
    script = f"git checkout -q --detach; {_COMMIT}"
    subprocess.run(["bash", "-ec", script], cwd=wt, capture_output=True, check=True)
    lock = git_repo / ".git" / "refs" / "heads" / "sub.lock"
    lock.touch()

    assert cleanup_worktree(wt, git_repo, keep_branch_if_changed=True) == str(wt)
    assert (wt / "new.py").exists()
    assert "git merge" not in preserved_notice(str(wt))

    lock.unlink()
    assert cleanup_worktree(wt, git_repo, keep_branch_if_changed=True) == "sub"
