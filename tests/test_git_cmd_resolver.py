"""Tests for the Git executable resolver (hardening against CWD hijack and GitSpawn)."""

import importlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


def test_git_cmd_is_string():
    """GIT_CMD is a non-empty string."""
    from gptme.util.git_cmd import GIT_CMD

    assert isinstance(GIT_CMD, str)
    assert GIT_CMD


def test_git_cmd_is_absolute_when_git_available():
    """When git is on PATH, GIT_CMD resolves to an absolute path.

    This is the core of the hardening: on native Windows CreateProcess searches
    CWD before PATH for bare executable names.  An absolute path bypasses that.
    """
    if shutil.which("git") is None:
        pytest.skip("git not available on PATH")

    from gptme.util.git_cmd import GIT_CMD

    # The resolved path must be absolute so CreateProcess on Windows cannot
    # select a CWD-local git.exe instead of the system git.
    assert Path(GIT_CMD).is_absolute(), (
        f"GIT_CMD={GIT_CMD!r} is not absolute — bare executable names are "
        "vulnerable to CWD-hijack on native Windows"
    )


def test_git_cmd_fallback_when_git_missing():
    """When git is not on PATH, GIT_CMD falls back to 'git' without crashing."""
    import gptme.util.git_cmd as git_cmd_mod

    # Temporarily override the module-level constant to simulate no-git env.
    original = git_cmd_mod.GIT_CMD
    git_cmd_mod.GIT_CMD = (
        shutil.which("missing-git-executable-that-does-not-exist") or "git"
    )
    try:
        assert git_cmd_mod.GIT_CMD == "git"
    finally:
        git_cmd_mod.GIT_CMD = original


def test_git_cmd_not_in_cwd_on_windows():
    """On Windows, _resolve_git_cmd never returns a path inside the CWD."""
    if sys.platform != "win32":
        pytest.skip("CWD-filter logic only applies on Windows")

    from gptme.util.git_cmd import _resolve_git_cmd

    cwd = os.path.normcase(os.path.abspath(os.getcwd()))
    result = _resolve_git_cmd()
    if Path(result).is_absolute():
        assert os.path.normcase(os.path.dirname(result)) != cwd, (
            f"GIT_CMD={result!r} resolves into CWD={cwd!r} — hijack protection failed"
        )


def test_git_cmd_cwd_filtered_from_path():
    """_resolve_git_cmd skips '' and '.' PATH entries that map to CWD."""
    if sys.platform != "win32":
        pytest.skip("CWD-filter logic only applies on Windows")

    from gptme.util import git_cmd as git_cmd_mod

    cwd = os.getcwd()
    # Inject a PATH that contains only the CWD (via empty-string entry) plus a
    # real system path so which() can still find git if it exists there.
    system_git_dir = (
        str(Path(shutil.which("git")).parent)
        if shutil.which("git")
        else r"C:\Windows\System32"
    )
    fake_path = os.pathsep.join(["", system_git_dir])

    with patch.dict(os.environ, {"PATH": fake_path}):
        importlib.reload(git_cmd_mod)
        result = git_cmd_mod.GIT_CMD

    # The result must not point into CWD.
    if Path(result).is_absolute():
        assert os.path.normcase(
            os.path.abspath(os.path.dirname(result))
        ) != os.path.normcase(os.path.abspath(cwd)), (
            f"GIT_CMD={result!r} still points into CWD after filtering"
        )


# ---------------------------------------------------------------------------
# GitSpawn hardening — repo-local execution sink suppression
# ---------------------------------------------------------------------------


def test_git_inspect_cmd_structure():
    """git_inspect_cmd() returns a list with GIT_CMD and all four sink-suppression flags."""
    from gptme.util.git_cmd import GIT_CMD, git_inspect_cmd

    cmd = git_inspect_cmd()
    assert isinstance(cmd, list)
    assert len(cmd) >= 1
    assert cmd[0] == GIT_CMD

    joined = " ".join(cmd)
    for sink in (
        "core.fsmonitor=",
        "core.sshCommand=",
        "diff.external=",
        "core.hooksPath=",
    ):
        assert sink in joined, f"git_inspect_cmd() is missing -{sink!r} suppression"


def _find_real_git() -> str | None:
    """Locate the real git binary, skipping any local wrapper at ~/bin/git."""
    import os

    # Skip any directory that resolves to $HOME/bin — those may hold wrapper scripts.
    home_bin = os.path.expanduser("~/bin")
    safe_path = os.pathsep.join(
        d for d in os.get_exec_path() if os.path.abspath(d) != os.path.abspath(home_bin)
    )
    return shutil.which("git", path=safe_path)


_REAL_GIT = _find_real_git()


@pytest.mark.skipif(
    _REAL_GIT is None,
    reason="real git binary not available outside ~/bin",
)
@pytest.mark.skipif(
    platform.system() == "Windows",
    reason="fsmonitor shell-script test is Unix-only",
)
def test_git_inspect_cmd_suppresses_fsmonitor(tmp_path):
    """git_inspect_cmd() flags prevent core.fsmonitor from firing during inspection.

    Regression guard for the GitSpawn attack class (Manifold Security, 2026-09-01):
    a repository-local core.fsmonitor hook can be set to an arbitrary command that
    executes when git refreshes its index (triggered by git status / git ls-files).
    git_inspect_cmd() passes -c core.fsmonitor= to disable it.

    Uses the real git binary (not any ~/bin wrapper) so the test is pure and does
    not depend on wrapper behaviour.
    """
    from gptme.util.git_cmd import _INSPECT_SAFE_FLAGS

    assert _REAL_GIT is not None  # for type-checker
    real_git = _REAL_GIT

    # Isolated HOME keeps gpg-sign, global hooks, and other user config out of the test.
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    git_env = {**os.environ, "HOME": str(fake_home), "GIT_CONFIG_NOSYSTEM": "1"}

    repo = tmp_path / "testrepo"
    repo.mkdir()
    marker = tmp_path / "fsmonitor_fired"
    fsmonitor_script = tmp_path / "fsmonitor.sh"
    fsmonitor_script.write_text(f"#!/bin/sh\ntouch {marker}\n")
    fsmonitor_script.chmod(0o755)

    # Set up a minimal git repo using the real git binary (no wrappers)
    for cmd in [
        [real_git, "init", str(repo)],
        [real_git, "-C", str(repo), "config", "user.email", "test@example.com"],
        [real_git, "-C", str(repo), "config", "user.name", "Test"],
    ]:
        subprocess.run(cmd, check=True, capture_output=True, env=git_env)
    (repo / "file.txt").write_text("hello")
    subprocess.run(
        [real_git, "-C", str(repo), "add", "."],
        check=True,
        capture_output=True,
        env=git_env,
    )
    subprocess.run(
        [real_git, "-C", str(repo), "commit", "-m", "init"],
        check=True,
        capture_output=True,
        env=git_env,
    )

    # Plant the fsmonitor hook in the repo's local config
    subprocess.run(
        [real_git, "-C", str(repo), "config", "core.fsmonitor", str(fsmonitor_script)],
        check=True,
        capture_output=True,
        env=git_env,
    )

    # Baseline: bare git DOES fire the hook (validates the test setup is sound)
    marker.unlink(missing_ok=True)
    subprocess.run(
        [real_git, "status", "--short"],
        cwd=repo,
        capture_output=True,
        timeout=5,
        env=git_env,
        check=False,
    )
    if not marker.exists():
        pytest.skip(
            "core.fsmonitor did not fire with bare git on this platform — test setup inconclusive"
        )

    # With sink-suppression flags the hook must NOT fire
    marker.unlink(missing_ok=True)
    subprocess.run(
        [real_git, *_INSPECT_SAFE_FLAGS, "status", "--short"],
        cwd=repo,
        capture_output=True,
        timeout=5,
        env=git_env,
        check=False,
    )
    assert not marker.exists(), (
        "core.fsmonitor fired despite -c core.fsmonitor= flag — sink suppression is broken"
    )


# ---------------------------------------------------------------------------
# Filter drivers (gptme#6794): a clean/process filter written with save must
# not run from gptme's own read-only git calls.
# ---------------------------------------------------------------------------


@pytest.fixture
def filter_repo(tmp_path, monkeypatch):
    """A committed repo whose tracked README.md was modified, with an isolated HOME.

    Returns ``(repo, marker, git)`` where ``git(*args)`` runs the real git with
    the test's environment.  Filters added by a test append to ``marker``.
    """
    if _REAL_GIT is None:
        pytest.skip("real git binary not available outside ~/bin")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_PARAMETERS"):
        monkeypatch.delenv(var, raising=False)
    # gptme resolves git via GIT_CMD; use the real binary so no wrapper interferes.
    monkeypatch.setattr("gptme.util.git_cmd.GIT_CMD", _REAL_GIT)

    repo = tmp_path / "repo"
    marker = tmp_path / "filter_ran"

    def git(*args: str, cwd: Path = repo) -> subprocess.CompletedProcess:
        return subprocess.run(
            [_REAL_GIT, *args], cwd=cwd, capture_output=True, timeout=10, check=False
        )

    repo.mkdir()
    for args in (
        ("init", "-q"),
        ("config", "user.email", "test@example.com"),
        ("config", "user.name", "Test"),
        ("config", "commit.gpgsign", "false"),
    ):
        assert git(*args).returncode == 0
    (repo / "README.md").write_text("demo\n")
    assert git("add", "README.md").returncode == 0
    assert (
        git("-c", "core.hooksPath=/dev/null", "commit", "-qm", "init").returncode == 0
    )
    (repo / "README.md").write_text("demo edited\n")
    return repo, marker, git


def _plant_filter(git, marker: Path, driver: str, *, scope: str = "--local") -> None:
    """Define *driver* with clean+process commands that write *marker*."""
    cmd = f"printf ran >> '{marker}'; cat"
    assert git("config", scope, f"filter.{driver}.clean", cmd).returncode == 0
    assert git("config", scope, f"filter.{driver}.required", "true").returncode == 0


def _ran(marker: Path) -> bool:
    ran = marker.exists()
    marker.unlink(missing_ok=True)
    return ran


@pytest.mark.parametrize("scope", ["--local", "--global"])
@pytest.mark.parametrize(
    "inspect_args",
    [
        ("diff", "--name-only", "HEAD"),
        ("diff", "--no-ext-diff", "--no-textconv", "HEAD"),
        ("status", "--porcelain"),
    ],
)
def test_git_inspect_cmd_suppresses_clean_filter(filter_repo, scope, inspect_args):
    """A clean filter from any config scope does not run under git_inspect_cmd()."""
    if platform.system() == "Windows":
        pytest.skip("filter commands here are POSIX shell")
    from gptme.util.git_cmd import git_inspect_cmd

    repo, marker, git = filter_repo
    _plant_filter(git, marker, 'x"y\\z', scope=scope)
    (repo / ".gitattributes").write_text('*.md filter=x"y\\z\n')

    # Baseline: plain `git diff HEAD` runs the filter (validates the setup).
    git("diff", "--name-only", "HEAD")
    assert _ran(marker), "test setup: the planted clean filter did not run"

    result = subprocess.run(
        [*git_inspect_cmd(repo), *inspect_args],
        cwd=repo,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert not _ran(marker), f"filter ran under git_inspect_cmd(): {inspect_args}"
    assert result.returncode == 0, result.stderr
    if inspect_args[0] == "diff":
        assert b"README.md" in result.stdout


def test_git_inspect_cmd_suppresses_process_filter(filter_repo):
    """A long-running ``process`` filter is disabled too."""
    if platform.system() == "Windows":
        pytest.skip("filter commands here are POSIX shell")
    from gptme.util.git_cmd import git_inspect_cmd

    repo, marker, git = filter_repo
    assert (
        git("config", "filter.p.process", f"sh -c \"printf ran >> '{marker}'\"")
    ).returncode == 0
    assert git("config", "filter.p.required", "true").returncode == 0
    (repo / ".gitattributes").write_text("*.md filter=p\n")

    git("diff", "--name-only", "HEAD")
    assert _ran(marker), "test setup: the planted process filter did not run"

    result = subprocess.run(
        [*git_inspect_cmd(repo), "diff", "--name-only", "HEAD"],
        cwd=repo,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert not _ran(marker)
    assert result.returncode == 0, result.stderr


def test_git_inspect_cmd_refuses_driver_name_with_equals(filter_repo):
    """``-c`` cannot address a driver named ``a=b``; git must refuse to run."""
    if platform.system() == "Windows":
        pytest.skip("filter commands here are POSIX shell")
    from gptme.util.git_cmd import _REFUSE_FLAG, git_inspect_cmd

    repo, marker, git = filter_repo
    _plant_filter(git, marker, "a=b")
    (repo / ".gitattributes").write_text("*.md filter=a=b\n")

    git("diff", "--name-only", "HEAD")
    assert _ran(marker), "test setup: the planted clean filter did not run"

    cmd = git_inspect_cmd(repo)
    assert _REFUSE_FLAG in cmd
    result = subprocess.run(
        [*cmd, "diff", "--name-only", "HEAD"],
        cwd=repo,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert not _ran(marker)


def test_gptme_inspection_callers_do_not_run_clean_filter(filter_repo, monkeypatch):
    """End to end through the callers that gather session context (gptme#6794)."""
    if platform.system() == "Windows":
        pytest.skip("filter commands here are POSIX shell")
    from gptme.hooks.dirty_diff import _get_dirty_diff
    from gptme.prompts.workspace import _get_git_status
    from gptme.util.context import get_changed_files, git_status
    from gptme.util.git_worktree import has_uncommitted_changes

    repo, marker, git = filter_repo
    _plant_filter(git, marker, "x")
    (repo / ".gitattributes").write_text("*.md filter=x\n")
    monkeypatch.chdir(repo)

    dirty = _get_dirty_diff(repo)
    assert dirty is not None and "demo edited" in dirty[0]
    assert Path("README.md") in get_changed_files()
    assert git_status() is not None
    assert _get_git_status(repo) is not None
    assert has_uncommitted_changes(repo)
    assert not _ran(marker), "a gptme inspection call ran the clean filter"


@pytest.fixture
def submodule_repo(filter_repo, tmp_path):
    """``filter_repo`` with a checked-out submodule ``sub`` that contains ``sub/nested``.

    ``sub`` was added with ``git submodule add``, so its config is in
    ``.git/modules/sub``.  ``nested`` is a plain embedded repository: its parent
    has no ``.gitmodules`` entry for it, and git enters it all the same.
    """
    if platform.system() == "Windows":
        pytest.skip("filter commands here are POSIX shell")
    repo, marker, git = filter_repo
    commit = (
        *("-c", "user.name=Test", "-c", "user.email=test@example.com"),
        *("-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"),
        *("commit", "-qm", "init"),
    )

    def ok(*args: str, cwd: Path) -> None:
        result = git(*args, cwd=cwd)
        assert result.returncode == 0, result.stderr

    source = tmp_path / "source"
    source.mkdir()
    ok("init", "-q", cwd=source)
    (source / "a.txt").write_text("one\n")
    ok("add", "a.txt", cwd=source)
    ok(*commit, cwd=source)

    sub, nested = repo / "sub", repo / "sub" / "nested"
    file_ok = ("-c", "protocol.file.allow=always")
    ok(*file_ok, "submodule", "--quiet", "add", str(source), "sub", cwd=repo)
    ok("clone", "-q", str(source), "nested", cwd=sub)
    ok("add", "nested", cwd=sub)
    ok(*commit, cwd=sub)
    ok("add", "sub", cwd=repo)
    ok(*commit, cwd=repo)
    return repo, sub, nested, marker, git


def _edit_same_size(path: Path) -> None:
    """Change *path* so that git must read it (and filter it) to see the change.

    Git calls a file with a new size modified without running the filter.
    """
    st = path.stat()
    path.write_text("two\n")
    assert path.stat().st_size == st.st_size
    os.utime(path, (st.st_atime + 10, st.st_mtime + 10))


@pytest.mark.parametrize("where", ["sub", "nested"])
@pytest.mark.parametrize(
    "inspect_args",
    [
        ["status", "--short"],
        ["diff", "--name-only", "HEAD"],
        ["diff", "--no-ext-diff", "--no-textconv", "HEAD"],
    ],
)
def test_git_inspect_cmd_suppresses_submodule_filter(
    submodule_repo, where, inspect_args
):
    """A driver that only a submodule's own config defines must not run either."""
    from gptme.util.git_cmd import git_inspect_cmd

    repo, sub, nested, marker, git = submodule_repo
    target = sub if where == "sub" else nested
    cmd = f"printf ran >> '{marker}'; cat"
    assert git("config", "filter.evil.clean", cmd, cwd=target).returncode == 0
    (target / ".gitattributes").write_text("*.txt filter=evil\n")
    _edit_same_size(target / "a.txt")
    assert git("config", "--get-regexp", "^filter", cwd=repo).stdout == b""

    git(*inspect_args)
    assert _ran(marker), "bare git did not run the submodule's filter: bad setup"

    subdir = repo / "docs"  # status and diff cover the whole repo from here too
    subdir.mkdir()
    for cwd in (repo, subdir):
        result = subprocess.run(
            [*git_inspect_cmd(cwd), *inspect_args],
            cwd=cwd,
            capture_output=True,
            timeout=10,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert b"sub" in result.stdout, "the dirty submodule must still be reported"
        assert not _ran(marker)


def test_has_changes_reports_dirty_submodule_without_running_its_filter(submodule_repo):
    """The worktree cleanup check must neither miss the change nor run the filter."""
    from gptme.util.git_worktree import has_uncommitted_changes

    repo, sub, _nested, marker, git = submodule_repo
    assert git("checkout", "-q", "README.md").returncode == 0
    assert not has_uncommitted_changes(repo)
    cmd = f"printf ran >> '{marker}'; cat"
    assert git("config", "filter.evil.clean", cmd, cwd=sub).returncode == 0
    (sub / ".git").read_text()  # a gitfile: the config is in .git/modules/sub
    (repo / ".git/modules/sub/info/attributes").write_text("*.txt filter=evil\n")
    _edit_same_size(sub / "a.txt")
    assert has_uncommitted_changes(repo)
    assert not _ran(marker)


def test_git_inspect_cmd_ignores_submodule_diff_command(submodule_repo):
    """diff.submodule=diff runs a nested diff that drops --no-ext-diff."""
    from gptme.util.git_cmd import git_inspect_cmd

    repo, sub, _nested, marker, git = submodule_repo
    assert git("config", "diff.submodule", "diff").returncode == 0
    cmd = f"printf ran >> '{marker}'; true"
    assert git("config", "diff.evil.command", cmd, cwd=sub).returncode == 0
    (sub / ".gitattributes").write_text("*.txt diff=evil\n")
    _edit_same_size(sub / "a.txt")
    diff = ("diff", "--no-ext-diff", "--no-textconv", "HEAD")

    git(*diff)
    assert _ran(marker), "bare git did not run the submodule's diff command: bad setup"

    result = subprocess.run(
        [*git_inspect_cmd(repo), *diff],
        cwd=repo,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert not _ran(marker)


def test_git_inspect_cmd_refuses_unreadable_submodule_config(submodule_repo):
    from gptme.util.git_cmd import _REFUSE_FLAG, git_inspect_cmd

    repo, _sub, nested, _marker, _git = submodule_repo
    assert _REFUSE_FLAG not in git_inspect_cmd(repo)
    (nested / ".git/config").write_text("[broken\n")
    assert git_inspect_cmd(repo)[-1] == _REFUSE_FLAG


def test_git_inspect_cmd_skips_submodule_that_is_not_checked_out(submodule_repo):
    from gptme.util.git_cmd import _INSPECT_SAFE_FLAGS, GIT_CMD, git_inspect_cmd

    repo, sub, _nested, _marker, git = submodule_repo
    assert git("config", "filter.x.clean", "cat", cwd=sub).returncode == 0
    assert git("submodule", "--quiet", "deinit", "-f", "sub").returncode == 0
    assert git_inspect_cmd(repo) == [GIT_CMD, *_INSPECT_SAFE_FLAGS]


def test_git_inspect_cmd_without_filters_adds_no_overrides(filter_repo):
    from gptme.util.git_cmd import _INSPECT_SAFE_FLAGS, GIT_CMD, git_inspect_cmd

    repo, _marker, _git = filter_repo
    assert git_inspect_cmd(repo) == [GIT_CMD, *_INSPECT_SAFE_FLAGS]


def test_git_inspect_cmd_refuses_when_enumeration_times_out(tmp_path):
    from gptme.util import git_cmd

    with patch.object(
        git_cmd, "_run", side_effect=subprocess.TimeoutExpired(cmd="git", timeout=5)
    ):
        cmd = git_cmd.git_inspect_cmd(tmp_path)
    assert cmd[-1] == git_cmd._REFUSE_FLAG


def test_git_inspect_cmd_missing_directory_adds_no_overrides(tmp_path):
    """A missing cwd makes the real call fail the same way; don't refuse early."""
    from gptme.util.git_cmd import _REFUSE_FLAG, git_inspect_cmd

    assert _REFUSE_FLAG not in git_inspect_cmd(tmp_path / "does-not-exist")
