"""LogManager.fork() must carry the whole conversation directory."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gptme.commands.base import CommandContext
from gptme.commands.session import cmd_fork
from gptme.config import ChatConfig
from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.message import Message


@pytest.mark.parametrize("branch", ["main", "feature"])
def test_fork_keeps_compaction_artifacts(tmp_path: Path, monkeypatch, branch: str):
    """Forking from any branch must copy the full logdir, not just branches/."""
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr("gptme.logmanager.manager.get_logs_dir", lambda: logs)
    logdir = logs / "orig"
    manager = LogManager(
        [Message("system", "s"), Message("user", "u"), Message("assistant", "a")],
        logdir=logdir,
    )
    manager.write()
    (logdir / "tool-outputs").mkdir()
    (logdir / "tool-outputs" / "autocompact-abc.txt").write_text("original output")
    (logdir / "compaction.jsonl").write_text("{}\n")
    (logdir / "config.toml").write_text('[chat]\nworkspace = "/tmp"\n')
    # LogManager takes no lock under pytest, so plant the file it would leave.
    (logdir / ".lock").touch()
    if branch != "main":
        manager.branch(branch)

    manager.fork("forked")

    new = logs / "forked"
    expected = [
        "conversation.jsonl",
        "tool-outputs/autocompact-abc.txt",
        "compaction.jsonl",
        "config.toml",
    ]
    if branch != "main":
        expected.append(f"branches/{branch}.jsonl")
    missing = [p for p in expected if not (new / p).exists()]
    assert not missing, f"fork from branch {branch!r} lost: {missing}"
    assert not (new / ".lock").exists()


@pytest.fixture
def orig(tmp_path: Path, monkeypatch) -> LogManager:
    """The conversation "orig", with files in its own workspace."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    logdir = get_logs_dir() / "orig"
    workspace = logdir / "workspace"
    (workspace / "sub").mkdir(parents=True)
    (workspace / "notes.txt").write_text("work")
    ChatConfig(_logdir=logdir, workspace=workspace.resolve(), model="m").save()
    manager = LogManager.load(logdir, create=True)
    manager.append(Message("user", "hi", quiet=True))
    return manager


def test_fork_works_in_its_own_copy_of_the_workspace(orig: LogManager):
    source = orig.workspace
    if sys.platform != "win32":  # needs a privilege there
        (source / "link").symlink_to(source / "notes.txt")
    orig.fork("copy")
    copy = (get_logs_dir() / "copy").resolve()
    config = ChatConfig.from_logdir(copy)
    assert (config.workspace, config.model) == (copy / "workspace", "m")
    assert ChatConfig.from_logdir(source.parent).workspace == source
    if sys.platform != "win32":
        assert Path(os.readlink(copy / "workspace" / "link")).is_relative_to(copy)


def test_fork_shares_a_workspace_outside_the_conversation(orig: LogManager, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    shutil.rmtree(orig.workspace)
    ChatConfig(_logdir=orig.logdir, workspace=project).save()
    orig.fork("copy")
    assert ChatConfig.from_logdir(orig.logdir).workspace == project


@pytest.mark.parametrize("with_shell", [False, True])
def test_fork_command_goes_on_in_the_copy(orig: LogManager, monkeypatch, with_shell):
    """What is written after /fork must be in the fork's folder, not the original's."""
    from gptme.tools.shell import ShellSession
    from gptme.util.workspace import _shell_var

    monkeypatch.chdir(orig.workspace / "sub")
    shell = ShellSession() if with_shell else None
    token = _shell_var.set(shell)
    try:
        cmd_fork(CommandContext(["copy"], "copy", orig))
        expected = (get_logs_dir() / "copy" / "workspace" / "sub").resolve()
        assert Path.cwd() == expected
        if shell:
            assert shell.get_cwd().resolve() == expected
    finally:
        _shell_var.reset(token)
        if shell:
            shell.close()


def test_fork_moves_the_lock_to_the_new_conversation(orig: LogManager, monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # gptme takes no locks under pytest
    code = "import sys; from gptme.logmanager import LogManager; LogManager.load(sys.argv[1])"

    def opens(name: str) -> bool:
        path = str(get_logs_dir() / name)
        run = subprocess.run(
            [sys.executable, "-c", code, path], check=False, capture_output=True
        )
        assert run.returncode == 0 or b"ConversationLockedError" in run.stderr
        return run.returncode == 0

    with LogManager.load(orig.logdir) as manager:
        assert not opens("orig")
        manager.fork("copy")
        assert (opens("orig"), opens("copy")) == (True, False)
    assert opens("copy")
