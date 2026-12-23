"""The shell tool must find a working bash, and say so when there is none."""

import subprocess
import sys
import tempfile

import pytest

from gptme.tools.shell import ShellSession
from gptme.util.bash_cmd import bash_cmd, find_bash

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")


@posix_only
def test_posix_starts_bash_from_path():
    assert bash_cmd() == "bash"


@posix_only
def test_bash_that_dies_on_startup_is_an_error_not_a_restart_loop(
    tmp_path, monkeypatch
):
    starts = tmp_path / "starts"
    fake = tmp_path / "bin" / "bash"
    fake.parent.mkdir()
    fake.write_text(f"#!/bin/sh\necho start >> '{starts}'\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:/usr/bin:/bin")
    monkeypatch.delenv("GPTME_SHELL_MEMORY_LIMIT", raising=False)

    with pytest.raises(RuntimeError, match="bash exited while starting"):
        ShellSession()
    assert starts.read_text() == "start\n"


@posix_only
def test_missing_bash_reports_the_original_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("GPTME_SHELL_MEMORY_LIMIT", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        ShellSession()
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
