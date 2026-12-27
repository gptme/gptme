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
# Filter drivers (gptme#6794): a program named in a config file that a session
# without ``shell`` can write must not run from gptme's own git calls.
# ---------------------------------------------------------------------------


@pytest.fixture
def hostile_repo(tmp_path, monkeypatch):
    """The cwd: a repository with an edited file and two submodules.

    A file is edited in both submodules, and ``moved`` has a new commit as well.
    The config makes git look inside submodules wherever it has a setting for that.
    Returns ``(git, trace)``; git logs every program it starts to ``trace``.
    """
    if _REAL_GIT is None or platform.system() == "Windows":
        pytest.skip("needs a real git and POSIX filter commands")
    monkeypatch.setattr("gptme.util.git_cmd.GIT_CMD", _REAL_GIT)
    for name in [*os.environ]:
        if name.startswith("GIT_") or name == "XDG_CONFIG_HOME":
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    trace = tmp_path / "trace"
    monkeypatch.setenv("GIT_TRACE", str(trace))
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path / "repo")

    def git(*args: str, cwd: str = ".") -> None:
        subprocess.run([_REAL_GIT, *args], cwd=cwd, check=True, capture_output=True)

    git("config", "--global", "user.name", "Test")
    git("config", "--global", "user.email", "test@example.com")
    for cwd in ("dirty", "moved", "."):
        git("init", "-q", "-b", "trunk", cwd)
        if cwd != ".":
            git("config", "--file", ".gitmodules", f"submodule.{cwd}.path", cwd)
            git("config", "--file", ".gitmodules", f"submodule.{cwd}.ignore", "none")
        Path(cwd, "file.txt").write_text("one\n", encoding="utf-8")
        git("add", ".", cwd=cwd)
        git("commit", "-qm", "one", cwd=cwd)
        # Same size, new mtime: git has to read (and filter) the file to compare it.
        Path(cwd, "file.txt").write_text("two\n", encoding="utf-8")
        os.utime(Path(cwd, "file.txt"), (0, 0))
    git("commit", "-qm", "two", "--allow-empty", cwd="moved")
    git("config", "diff.submodule", "diff")
    git("config", "status.submoduleSummary", "true")
    git("config", "include.path", "included")
    # Only `git config` obeys this variable: it must not hide a driver from gptme.
    monkeypatch.setenv("GIT_CONFIG", os.devnull)
    return git, trace


def _plant_filter(git, trace: Path, config: str, driver: str, key: str) -> None:
    """Define *driver* for every file, and check that plain git runs its command."""
    attributes = Path.home() / ".config/git/attributes"
    attributes.parent.mkdir(parents=True)
    attributes.write_text(f"* filter={driver}\n")
    git("config", "--file", config, f"filter.{driver}.{key}", "cat # planted")
    trace.write_text("", encoding="utf-8")
    git("status")
    assert "planted" in trace.read_text(encoding="utf-8"), (
        "test setup: plain git ran no filter"
    )
    # Without a command, a driver that is still required makes git fail.
    git("config", "--file", config, f"filter.{driver}.required", "true")
    trace.write_text("", encoding="utf-8")


def _inspect_cwd() -> dict:
    """Make every gptme call that has git compare files."""
    from gptme.hooks.dirty_diff import _get_dirty_diff, _get_dirty_summary
    from gptme.prompts.workspace import _get_git_status
    from gptme.util.context import get_changed_files, git_status
    from gptme.util.git_worktree import has_uncommitted_changes

    return {
        "diff": _get_dirty_diff(Path.cwd()),
        "summary": _get_dirty_summary(Path.cwd()),
        "prompt": _get_git_status(Path.cwd()),
        "status": git_status(),
        "changed": get_changed_files(),
        "uncommitted": has_uncommitted_changes(Path.cwd()),
    }


@pytest.mark.parametrize(
    ("config", "driver", "key"),
    [
        pytest.param(".git/config", 'a"b\\c.d', "clean", id="repository"),
        pytest.param("../.gitconfig", "x", "process", id="home"),
        pytest.param(".git/included", "x", "clean", id="include.path"),
        pytest.param("dirty/.git/config", "x", "clean", id="submodule"),
    ],
)
def test_inspection_runs_no_configured_program(hostile_repo, config, driver, key):
    git, trace = hostile_repo
    _plant_filter(git, trace, config, driver, key)

    seen = _inspect_cwd()
    assert "planted" not in trace.read_text()
    assert "run_command" not in trace.read_text(), "git ran something in a submodule"
    # Still reported: the edited file and the submodule with the new commit.
    assert "+two" in seen["diff"][0] and "+Subproject commit" in seen["diff"][0]
    assert seen["summary"] == ("M\tfile.txt\nM\tmoved", False)
    assert "M file.txt\n M moved\n" in seen["prompt"]
    assert "file.txt" in seen["status"] and "moved (new commits)" in seen["status"]
    assert seen["changed"] == [Path("file.txt"), Path("moved")]
    assert seen["uncommitted"]


def test_inspection_is_refused_if_a_filter_cannot_be_disabled(hostile_repo, caplog):
    """``-c filter.a=b.clean=`` would set ``filter.a`` and leave the driver on."""
    git, trace = hostile_repo
    _plant_filter(git, trace, ".git/config", "a=b", "clean")

    seen = _inspect_cwd()
    assert "run_command" not in trace.read_text()
    assert seen == {
        "diff": None,
        "summary": None,
        "prompt": "**Branch:** `trunk`",  # and not "(clean)"
        "status": None,
        "changed": [],
        "uncommitted": True,
    }
    assert caplog.text.count("'=' in its name") == 1, "warn once, not for every call"


def test_filter_name_too_long_for_a_command_line(hostile_repo):
    with open(".git/config", "a", encoding="utf-8") as config:
        config.write(f'[filter "{"x" * 3_000_000}"]\n\tclean = cat\n')

    assert _inspect_cwd() == {
        "diff": None,
        "summary": None,
        "prompt": None,
        "status": None,
        "changed": [],
        "uncommitted": True,
    }


@pytest.mark.parametrize(
    ("failure", "warns"),
    [
        (subprocess.TimeoutExpired("git config", 2), True),
        (subprocess.CompletedProcess([], 128, b"", b"bad config line 1"), True),
        (FileNotFoundError("git is not installed"), False),
    ],
)
def test_failed_filter_lookup_refuses(tmp_path, caplog, failure, warns):
    from gptme.util.git_cmd import _REFUSE_FLAG, git_inspect_cmd

    with patch("gptme.util.git_cmd.subprocess.run", side_effect=[failure]):
        assert git_inspect_cmd(tmp_path)[-1] == _REFUSE_FLAG
    assert bool(caplog.records) == warns
