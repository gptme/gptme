"""LogManager.fork() must carry the whole conversation directory."""

import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from gptme.commands import execute_cmd
from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.shell import ShellSession
from gptme.util.program_status import _conversation, _current, session_status
from gptme.util.workspace import _shell_var


@pytest.fixture(autouse=True)
def outside_any_session():
    """Tests that run a turn leave its end state; a session then counts as nested."""
    token = _current.set(("clear", None))
    yield
    _current.reset(token)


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
def logs(tmp_path: Path, monkeypatch) -> Path:
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    return logs


def _chat(logs: Path) -> LogManager:
    manager = LogManager.load(logs / "orig", create=True)
    manager.append(Message("user", "hi", quiet=True))
    return manager


def _own_workspace(logs: Path) -> Path:
    workspace = logs / "orig" / "workspace"
    workspace.mkdir(parents=True)
    ChatConfig(_logdir=logs / "orig", workspace=workspace).save()
    return workspace


def _opens(logdir: Path) -> bool:
    """Whether another process can open the conversation."""
    code = "import sys; from gptme.logmanager import LogManager; LogManager.load(sys.argv[1])"
    result = subprocess.run(
        [sys.executable, "-c", code, str(logdir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0 or "ConversationLockedError" in result.stderr
    return result.returncode == 0


@pytest.mark.parametrize("files", [True, False])
def test_fork_gets_its_own_workspace(logs: Path, files: bool):
    workspace = _own_workspace(logs)
    if files:
        (workspace / "notes.txt").write_text("work")
        (workspace / "link").symlink_to(workspace / "notes.txt")
    _chat(logs).fork("copy")

    own = (logs / "copy" / "workspace").resolve()
    config = ChatConfig.from_logdir(logs / "copy")
    assert config.workspace == own
    config.save()  # what opening the fork does; it refused a foreign workspace
    assert ChatConfig.from_logdir(logs / "orig").workspace == workspace.resolve()
    if files:
        assert (own / "notes.txt").read_text() == "work"
        assert (own / "link").readlink() == own / "notes.txt"


def test_fork_repoints_a_conversation_root_workspace(logs: Path):
    manager = _chat(logs)
    original = (logs / "orig").resolve()
    ChatConfig(_logdir=original, workspace=original).save()
    (original / "notes.txt").write_text("original")
    manager.fork("copy")

    copied = (logs / "copy").resolve()
    config = ChatConfig.from_logdir(copied)
    assert config.workspace == copied
    config.save()
    (config.workspace / "notes.txt").write_text("copy")
    assert (original / "notes.txt").read_text() == "original"
    shutil.rmtree(original)
    reopened = LogManager.load(copied, lock=False)
    assert reopened.log[-1].content == "hi"
    assert ChatConfig.from_logdir(copied).workspace == copied
    assert (copied / "notes.txt").read_text() == "copy"


def test_fork_shares_a_workspace_outside_the_conversation(logs: Path, tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()
    ChatConfig(_logdir=logs / "orig", workspace=project).save()
    _chat(logs).fork("copy")
    assert ChatConfig.from_logdir(logs / "copy").workspace == project.resolve()


@pytest.mark.parametrize("branch", ["main", "feature"])
def test_fork_keeps_attached_files_when_the_original_is_deleted(
    logs: Path, tmp_path: Path, branch: str
):
    workspace = _own_workspace(logs)
    attached = logs / "orig" / "attachments" / "a.png"
    attached.parent.mkdir()
    outside = tmp_path / "outside.png"
    files = [attached, workspace / "b.png", outside]
    for file in files:
        file.write_bytes(file.name.encode())
    manager = _chat(logs)
    manager.append(Message("user", "look", files=[*files], quiet=True))
    manager.branch("feature")  # a second transcript with the same message
    manager.fork("copy")
    shutil.rmtree(logs / "orig")

    copy = (logs / "copy").resolve()
    message = LogManager.load(copy, branch=branch, lock=False).log[-1]
    own = [copy / "attachments" / "a.png", copy / "workspace" / "b.png", outside]
    assert message.files == own
    assert [Path(f).read_bytes() for f in own] == [b"a.png", b"b.png", b"outside.png"]
    assert set(message.file_hashes) == {str(f) for f in own}


def test_fork_finds_attached_files_named_through_a_link(logs: Path, tmp_path: Path):
    attached = logs / "orig" / "attachments" / "a.png"
    attached.parent.mkdir(parents=True)
    attached.write_bytes(b"a")
    (tmp_path / "alias").symlink_to(logs, target_is_directory=True)
    manager = _chat(logs)
    named = tmp_path / "alias" / "orig" / "attachments" / "a.png"
    manager.append(Message("user", "look", files=[named], quiet=True))
    manager.fork("copy")
    own = logs / "copy" / "attachments" / "a.png"
    message = manager.log[-1]
    assert message.files == [own]
    assert list(message.file_hashes) == [str(own)]


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("workspace", [False, True])
def test_fork_retargets_attachment_links(logs: Path, directory: bool, workspace: bool):
    if workspace:
        _own_workspace(logs)
    manager = _chat(logs)
    attachments = logs / "orig" / "attachments"
    attachments.mkdir()
    (attachments / "real").mkdir()
    (attachments / "real" / "a.png").write_bytes(b"picture")
    outside = logs.parent / "outside.png"
    outside.write_bytes(b"shared")
    (attachments / "outside").symlink_to(outside)
    target = attachments / "real" if directory else attachments / "real" / "a.png"
    link = attachments / "linked"
    link.symlink_to(target, target_is_directory=directory)
    attached = link / "a.png" if directory else link
    manager.append(Message("user", "look", files=[attached], quiet=True))
    manager.fork("copy")
    shutil.rmtree(logs / "orig")

    copied = logs / "copy" / "attachments"
    assert (copied / "linked").is_symlink()
    expected = copied / attached.relative_to(attachments)
    assert manager.log[-1].files == [expected]
    assert expected.read_bytes() == b"picture"
    assert (copied / "outside").readlink() == outside
    assert (copied / "outside").read_bytes() == b"shared"
    reopened = LogManager.load(logs / "copy", lock=False)
    assert reopened.log[-1].files == [expected.resolve()]
    assert Path(reopened.log[-1].files[0]).read_bytes() == b"picture"


def test_fork_moves_process_before_shell_failure(logs: Path, monkeypatch):
    workspace = _own_workspace(logs)
    manager = _chat(logs)
    monkeypatch.chdir(workspace)

    class BrokenShell:
        def get_cwd(self) -> Path:
            raise BrokenPipeError("shell exited")

    token = _shell_var.set(cast(ShellSession, BrokenShell()))
    try:
        with pytest.raises(BrokenPipeError, match="shell exited"):
            execute_cmd(Message("user", "/fork copy"), manager)
        assert manager.logdir == logs / "copy"
        assert Path.cwd() == logs / "copy" / "workspace"
    finally:
        _shell_var.reset(token)


def test_fork_moves_the_lock_to_the_new_conversation(logs: Path, monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST")  # gptme takes no locks under pytest
    with _chat(logs) as manager:
        assert not _opens(logs / "orig")
        manager.fork("copy")
        assert _opens(logs / "orig")
        assert not _opens(logs / "copy")
    assert _opens(logs / "copy")


@pytest.mark.parametrize("step", ["_open_lock", "write"])
def test_failed_fork_leaves_the_original_open_and_locked(
    logs: Path, monkeypatch, step: str
):
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    attached = logs / "orig" / "attachments" / "a.png"
    attached.parent.mkdir(parents=True)
    attached.write_bytes(b"a")
    with _chat(logs) as manager:
        manager.append(Message("user", "look", files=[attached], quiet=True))
        run = getattr(manager, step)

        def fail(*args, **kwargs) -> None:
            run(*args, **kwargs)
            if manager.logdir.name == "copy":
                raise OSError("disk full")

        monkeypatch.setattr(manager, step, fail)
        with pytest.raises(OSError, match="disk full"):
            manager.fork("copy")
        assert manager.logdir == (logs / "orig").resolve()
        assert manager.chat_id == "orig"
        assert not (logs / "copy").exists()
        assert not _opens(logs / "orig")

        manager.append(Message("user", "still here", quiet=True))
        saved = LogManager.load(logs / "orig", lock=False).log
        assert [m.content for m in saved] == ["hi", "look", "still here"]
        assert saved[1].files == [attached]
        monkeypatch.setattr(manager, step, run)
        manager.fork("copy")
        assert _opens(logs / "orig")
        assert not _opens(logs / "copy")


def test_fork_does_not_touch_an_existing_conversation(logs: Path, capsys):
    (logs / "copy").mkdir()
    (logs / "copy" / "keep").write_text("mine")
    manager = _chat(logs)
    with pytest.raises(FileExistsError):
        manager.fork("copy")
    execute_cmd(Message("user", "/fork copy"), manager)
    assert "already a conversation named 'copy'" in capsys.readouterr().out
    assert manager.logdir == logs / "orig"
    assert (logs / "copy" / "keep").read_text() == "mine"


@pytest.mark.parametrize("with_shell", [True, False])
def test_fork_command_continues_in_the_copied_workspace(
    logs: Path, monkeypatch, with_shell: bool
):
    workspace = _own_workspace(logs)
    (workspace / "sub").mkdir()
    monkeypatch.chdir(workspace / "sub")
    shell = ShellSession() if with_shell else None
    token = _shell_var.set(shell)
    try:
        manager = _chat(logs)
        with session_status(manager.logdir.name):
            execute_cmd(Message("user", "/fork copy"), manager)
            assert _conversation.get() == "copy"
        own = (logs / "copy" / "workspace" / "sub").resolve()
        assert Path.cwd() == own
        if shell:
            assert shell.run("pwd", output=False)[1].strip() == str(own)
    finally:
        _shell_var.reset(token)
        if shell:
            shell.close()


def test_fork_command_moves_the_process_when_the_shell_is_elsewhere(
    logs: Path, monkeypatch, tmp_path: Path
):
    workspace = _own_workspace(logs)
    monkeypatch.chdir(workspace)
    shell = ShellSession(cwd=str(tmp_path))
    token = _shell_var.set(shell)
    try:
        execute_cmd(Message("user", "/fork copy"), _chat(logs))
        assert Path.cwd() == (logs / "copy" / "workspace").resolve()
        assert shell.get_cwd() == tmp_path
    finally:
        _shell_var.reset(token)
        shell.close()


@pytest.mark.slow
def test_fork_with_an_exited_shell_reports_the_new_conversation(logs, monkeypatch):
    workspace = _own_workspace(logs)
    monkeypatch.chdir(workspace)
    shell = ShellSession()
    token = _shell_var.set(shell)
    try:
        shell.process.kill()
        shell.process.wait(timeout=5)
        assert shell.get_cwd() == workspace
        manager = _chat(logs)
        with session_status(manager.logdir.name):
            execute_cmd(Message("user", "/fork copy"), manager)
            assert manager.logdir.name == "copy"
            assert _conversation.get() == "copy"
        own = (logs / "copy" / "workspace").resolve()
        assert Path.cwd() == own
        assert shell.run("pwd", output=False)[1].strip() == str(own)
    finally:
        _shell_var.reset(token)
        shell.close()
