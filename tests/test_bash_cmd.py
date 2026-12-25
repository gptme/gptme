"""The shell tool must find a working bash, and say so when there is none."""

import subprocess
import sys
import tempfile
import time
from unittest.mock import Mock

import pytest

from gptme.tools.shell import ShellSession
from gptme.tools.shell_background import start_background_job
from gptme.util.bash_cmd import bash_cmd, find_bash

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")


@posix_only
def test_posix_starts_bash_from_path():
    assert bash_cmd() == "bash"


@posix_only
@pytest.mark.parametrize("before_exit", ["", "read -r line"])
def test_bash_that_dies_on_startup_is_an_error_not_a_restart_loop(
    tmp_path, monkeypatch, before_exit
):
    starts = tmp_path / "starts"
    fake = tmp_path / "bin" / "bash"
    fake.parent.mkdir()
    # Reading stdin first makes the shell die after the setup command was sent.
    fake.write_text(f"#!/bin/sh\necho start >> '{starts}'\n{before_exit}\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:/usr/bin:/bin")
    monkeypatch.delenv("GPTME_SHELL_MEMORY_LIMIT", raising=False)
    # A sandbox wrapper would fail first on this PATH, or launch instead of bash.
    monkeypatch.delenv("GPTME_SANDBOX", raising=False)

    with pytest.raises(RuntimeError, match="bash exited while starting"):
        ShellSession()
    assert starts.read_text() == "start\n"


@posix_only
def test_output_survives_when_the_replacement_shell_cannot_start(monkeypatch):
    monkeypatch.delenv("GPTME_SHELL_MEMORY_LIMIT", raising=False)
    shell = ShellSession()
    try:
        with monkeypatch.context() as m:
            m.setattr(shell, "restart", Mock(side_effect=RuntimeError("no bash")))
            code, out, err = shell.run("echo important; exit 3", output=False)
        assert (code, out.strip()) == (3, "important")
        assert "could not be started: no bash" in err
    finally:
        shell.close()


@posix_only
def test_missing_bash_says_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("GPTME_SHELL_MEMORY_LIMIT", raising=False)
    # A sandbox wrapper would fail first on this PATH, or launch instead of bash.
    monkeypatch.delenv("GPTME_SANDBOX", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(RuntimeError, match="needs bash") as error:
        ShellSession()
    assert isinstance(error.value.__cause__, FileNotFoundError)
    # A failed start must not leave its state snapshot behind.
    assert not list(tmp_path.glob("gptme-shell-state-*"))


@windows_only
@pytest.mark.parametrize("git_on_path", ["cmd", "bin", r"mingw64\bin"])
def test_windows_finds_git_bash_when_only_git_is_on_path(
    tmp_path, monkeypatch, git_on_path
):
    git_dir = tmp_path / "Git" / git_on_path
    git_dir.mkdir(parents=True)
    (git_dir / "git.exe").touch()
    bash = tmp_path / "Git" / "bin" / "bash.exe"
    bash.parent.mkdir(exist_ok=True)
    bash.touch()
    monkeypatch.setenv("PATH", rf"C:\Windows\System32;{git_dir}")
    found = find_bash()
    assert found is not None
    assert found.lower() == str(bash).lower()


@windows_only
def test_windows_ignores_bash_in_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / "bash.exe").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", rf".;{tmp_path};C:\Windows\System32")
    # No installed Git to fall back to: only the planted file and WSL are left.
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "none"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    assert find_bash() is None
    with pytest.raises(RuntimeError, match="Install Git for Windows"):
        bash_cmd()


@windows_only
def test_windows_ignores_bash_in_a_relative_path_entry(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "bash.exe").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", r"bin;C:\Windows\System32")
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "none"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "none"))
    assert find_bash() is None


@windows_only
def test_windows_resolved_bash_runs_a_script():
    result = subprocess.run(
        [bash_cmd(), "-c", "echo $((40 + 2))"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout.strip()) == (0, "42"), result


@windows_only
def test_windows_shell_session_runs_commands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # restores the cwd that the shell changes
    (tmp_path / "sub dir").mkdir()
    shell = ShellSession()
    try:
        code, out, _ = shell.run("echo $((40 + 2))", output=False)
        assert (code, out.strip()) == (0, "42")
        code, out, _ = shell.run("FOO=kept; echo $FOO | tr a-z A-Z", output=False)
        assert (code, out.strip()) == (0, "KEPT")
        code, _, _ = shell.run("cd 'sub dir' && echo hi > file.txt", output=False)
        assert code == 0
        assert shell.get_cwd().samefile(tmp_path / "sub dir")
        assert (shell.get_cwd() / "file.txt").read_text().strip() == "hi"
    finally:
        shell.close()


@windows_only
def test_windows_timeout_stops_the_whole_command(tmp_path, monkeypatch):
    """Git's bin\\bash.exe is a launcher: killing only it leaves bash running."""
    monkeypatch.chdir(tmp_path)
    shell = ShellSession()
    try:
        code, _, _ = shell.run(
            "for i in 1 2 3 4; do sleep 1; done; echo ran > after",
            output=False,
            timeout=1,
        )
        assert code == -124
        time.sleep(6)
        assert not (tmp_path / "after").exists()
    finally:
        shell.close()


@windows_only
def test_windows_killing_a_background_job_stops_the_whole_command(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    job = start_background_job("sleep 3; echo ran > after")
    time.sleep(1)
    job.kill()
    time.sleep(4)
    assert not (tmp_path / "after").exists()


def _windows_process_is_running(pid: str) -> bool:
    listed = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return f'"{pid}"' in listed


# Git Bash's own programs lose their parent PID, so taskkill /T misses them.
_SLEEP_AND_PRINT_PID = "sleep 60 & sleep 1; cat /proc/$!/winpid"


@windows_only
def test_windows_closing_the_shell_stops_git_bash_programs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shell = ShellSession()
    try:
        _, out, _ = shell.run(_SLEEP_AND_PRINT_PID, output=False)
        pid = out.strip()
        assert _windows_process_is_running(pid), out
    finally:
        shell.close()
    time.sleep(0.5)
    assert not _windows_process_is_running(pid)


@windows_only
def test_windows_killing_a_background_job_stops_git_bash_programs(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    job = start_background_job(f"{_SLEEP_AND_PRINT_PID} > pid; wait")
    deadline = time.monotonic() + 15
    pid = ""
    while not pid and time.monotonic() < deadline:
        time.sleep(0.2)
        if (tmp_path / "pid").exists():
            pid = (tmp_path / "pid").read_text().strip()
    assert _windows_process_is_running(pid)
    job.kill()
    time.sleep(0.5)
    assert not _windows_process_is_running(pid)


def test_kill_process_tree_runs_the_system_taskkill_not_one_from_the_cwd(
    monkeypatch,
):
    """A bare ``taskkill`` is resolved from the cwd, which is the user's repo."""
    from gptme.util import win_pipe

    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    seen: list[list[str]] = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return Mock()

    monkeypatch.setattr(win_pipe.subprocess, "run", fake_run)
    process = Mock(pid=1234)
    process.poll.return_value = None
    win_pipe.kill_process_tree(process)

    assert len(seen) == 1
    exe = seen[0][0].replace("\\", "/")
    assert exe == "C:/Windows/System32/taskkill.exe"
    assert seen[0][1:] == ["/F", "/T", "/PID", "1234"]


@pytest.mark.parametrize("after_exit", [False, True])
def test_kill_process_tree_reaches_an_exited_shells_job_only_when_asked(
    monkeypatch, after_exit
):
    """``yes & exit``: the shell is gone, but its job still holds the flood."""
    from gptme.util import win_pipe

    killed: list[int] = []
    monkeypatch.setattr(win_pipe, "_terminate_job", killed.append)
    process = Mock()
    process.poll.return_value = 0
    monkeypatch.setitem(win_pipe._jobs, process, 7)
    win_pipe.kill_process_tree(process, after_exit=after_exit)

    assert killed == ([7] if after_exit else [])
    process.kill.assert_not_called()
