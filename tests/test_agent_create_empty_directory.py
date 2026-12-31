"""gptme-agent create into a directory the user already made, empty."""

from __future__ import annotations

import os
import subprocess
from typing import TYPE_CHECKING

import pytest

from gptme.agent.workspace import WorkspaceError, create_workspace_from_template

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _allow_test_git_identity(monkeypatch):
    # Some boxes refuse commits under an identity they don't know.
    monkeypatch.setenv("ALLOW_GIT_IDENTITY", "1")


def _template(root: Path, fork_script: str | None = None) -> Path:
    tpl = root / "tpl"
    tpl.mkdir()
    (tpl / "gptme.toml").write_text('[agent]\nname = "template"\n')
    if fork_script is not None:
        script = tpl / "scripts" / "fork.sh"
        script.parent.mkdir()
        script.write_text(fork_script)
        script.chmod(0o755)
    git = ["git", "-C", str(tpl), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (["init", "-q", "-b", "master"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], check=True)
    return tpl


def _create(tpl: Path, dest: Path, fork_command: str | None = None) -> Path:
    return create_workspace_from_template(
        path=dest,
        agent_name="bob",
        template_repo=str(tpl),
        template_branch="master",
        fork_command=fork_command,
    )


def test_create_workspace_accepts_empty_directory(tmp_path: Path):
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.mkdir()
    _create(tpl, dest)
    assert (dest / "gptme.toml").exists()
    assert (dest / ".git").is_dir()


def test_the_empty_directory_is_kept_not_replaced(tmp_path: Path):
    """A shell that did ``cd agent`` must still be standing in the workspace."""
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.mkdir()
    inode = dest.stat().st_ino
    _create(tpl, dest)
    assert dest.stat().st_ino == inode


def test_create_workspace_from_empty_directory_with_fork_script(tmp_path: Path):
    tpl = _template(tmp_path, '#!/bin/sh\nmkdir -p "$1"\ncp gptme.toml "$1/"\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    # A fork script that refuses an existing destination must still work.
    _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
    assert (dest / "gptme.toml").exists()


def test_a_failed_create_leaves_the_empty_directory_as_it_was(tmp_path: Path):
    tpl = _template(tmp_path, '#!/bin/sh\nmkdir -p "$1"\ntouch "$1/half"\nexit 3\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    with pytest.raises(WorkspaceError, match="Fork command failed"):
        _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
    assert dest.is_dir()
    assert list(dest.iterdir()) == []


def test_a_directory_with_files_is_still_refused(tmp_path: Path):
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.mkdir()
    (dest / "notes.txt").write_text("mine")
    with pytest.raises(WorkspaceError, match="already exists"):
        _create(tpl, dest)
    assert [p.name for p in dest.iterdir()] == ["notes.txt"]


def test_a_file_at_the_destination_is_still_refused(tmp_path: Path):
    tpl, dest = _template(tmp_path), tmp_path / "agent"
    dest.write_text("a file")
    with pytest.raises(WorkspaceError, match="already exists"):
        _create(tpl, dest)
    assert dest.read_text() == "a file"


def test_files_put_there_while_cloning_are_kept(tmp_path: Path, monkeypatch):
    tpl = _template(tmp_path, '#!/bin/sh\nmkdir -p "$1"\ncp gptme.toml "$1/"\n')
    dest = tmp_path / "agent"
    dest.mkdir()
    fork = tpl / "scripts" / "fork.sh"
    # The script runs after the destination was checked; add a file just then.
    fork.write_text(
        f'#!/bin/sh\nmkdir -p "$1"\ncp gptme.toml "$1/"\ntouch "{dest}/theirs"\n'
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(tpl),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e.com",
            "commit",
            "-qam",
            "y",
        ],
        check=True,
    )
    with pytest.raises(WorkspaceError, match="no longer empty"):
        _create(tpl, dest, fork_command="./scripts/fork.sh {path} {name}")
    assert sorted(p.name for p in dest.iterdir()) == ["theirs"]
    assert os.path.isdir(dest)
