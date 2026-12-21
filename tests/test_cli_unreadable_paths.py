"""CLI entry points must report unreadable/non-directory paths cleanly, not with a traceback."""

import os
import stat
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.cmd_capabilities import capabilities
from gptme.cli.cmd_memory import memory_match
from gptme.config.trust import find_precommit_config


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


def test_memory_match_lesson_dir_unreadable_is_usage_error(locked):
    r = CliRunner().invoke(memory_match, ["--lesson-dir", str(locked), "x"])
    assert r.exit_code == 2, r.output
    assert not isinstance(r.exception, OSError)


def test_find_precommit_config_unreadable_workspace(locked):
    assert find_precommit_config(locked) is None
