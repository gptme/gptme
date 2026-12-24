"""CLI entry points must report unreadable/non-directory paths cleanly, not with a traceback."""

import os
import stat
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_capabilities import capabilities
from gptme.cli.cmd_memory import memory_match
from gptme.config import Config, set_config
from gptme.config.project import ProjectConfig
from gptme.config.trust import approve_precommit_config, find_precommit_config


@pytest.fixture
def locked(tmp_path: Path):
    outer = tmp_path / "locked"
    (outer / "inner").mkdir(parents=True)
    outer.chmod(0)
    if os.access(outer / "inner", os.R_OK):
        outer.chmod(stat.S_IRWXU)
        pytest.skip("permissions not enforced (root?)")
    yield outer / "inner"
    outer.chmod(stat.S_IRWXU)


@pytest.mark.parametrize("kind", ["missing", "file", "under-file", "locked", "loop"])
def test_capabilities_workspace_bad_path_is_usage_error(tmp_path, locked, kind):
    f = tmp_path / "afile"
    f.write_text("x")
    (tmp_path / "la").symlink_to(tmp_path / "lb")
    (tmp_path / "lb").symlink_to(tmp_path / "la")
    p = {
        "missing": tmp_path / "nope",
        "file": f,
        "under-file": f / "sub",
        "locked": locked,
        "loop": tmp_path / "la",
    }[kind]
    r = CliRunner().invoke(capabilities, ["--workspace", str(p)])
    assert r.exit_code == 2, r.output
    assert not isinstance(r.exception, OSError | RuntimeError)


@pytest.mark.parametrize("mode", [0o400, 0o644])
def test_capabilities_workspace_without_search_permission(tmp_path, mode):
    workspace = tmp_path / "readable"
    workspace.mkdir()
    workspace.chmod(mode)
    try:
        if os.access(workspace, os.X_OK):
            pytest.skip("permissions not enforced (root?)")
        r = CliRunner().invoke(capabilities, ["--workspace", str(workspace)])
        assert r.exit_code == 2, (r.output, r.exception)
        assert not isinstance(r.exception, OSError | RuntimeError)
    finally:
        workspace.chmod(stat.S_IRWXU)


def test_memory_match_lesson_dir_unreadable_is_usage_error(locked):
    r = CliRunner().invoke(memory_match, ["--lesson-dir", str(locked), "x"])
    assert r.exit_code == 2, r.output
    assert not isinstance(r.exception, OSError)


def test_find_precommit_config_unreadable_workspace(locked):
    assert find_precommit_config(locked) is None


@pytest.mark.parametrize("runner", ["pre-commit", "prek"])
def test_precommit_approval_unreadable_workspace_in_repo(locked, monkeypatch, runner):
    repo = locked.parent.parent
    (repo / ".git").mkdir()
    config = repo / ("prek.toml" if runner == "prek" else ".pre-commit-config.yaml")
    config.write_text("repos = []\n" if runner == "prek" else "repos: []\n")
    monkeypatch.setattr(
        "shutil.which", lambda name: f"/usr/bin/{runner}" if name == runner else None
    )
    monkeypatch.delenv("GPTME_CHECK", raising=False)
    monkeypatch.delenv("CHECK", raising=False)
    monkeypatch.setattr("gptme.config.trust._launcher_trusts_all", False)
    set_config(Config(project=ProjectConfig(_workspace=repo)))

    assert approve_precommit_config(interactive=False, workspace=locked) is False
    assert find_precommit_config(locked) == config


@pytest.mark.parametrize("mode", [0, stat.S_IWUSR | stat.S_IXUSR, stat.S_IRUSR])
def test_main_workspace_without_read_or_search_is_usage_error(tmp_path, mode):
    from gptme.cli.main import main

    workspace = tmp_path / "ws"
    workspace.mkdir()
    workspace.chmod(mode)
    try:
        if os.access(workspace, os.R_OK | os.X_OK):
            pytest.skip("permissions not enforced (root?)")
        r = CliRunner().invoke(main, ["-w", str(workspace), "--non-interactive", "hi"])
    finally:
        workspace.chmod(stat.S_IRWXU)
    assert r.exit_code == 2, r.output
    assert "is not a readable directory" in r.output
    assert not isinstance(r.exception, PermissionError)
