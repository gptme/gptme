"""`$_` in the shell tool is the last argument of the user's previous command."""

import os
import shutil
from pathlib import Path

import pytest

from gptme.tools import ToolUse, init_tools
from gptme.tools.shell import ShellSession

pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")


def _run(script: str) -> str:
    return "".join(m.content for m in ToolUse("shell", [], script).execute())


@pytest.fixture(autouse=True)
def _in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_tools(["shell"])


@pytest.mark.parametrize("separator", [" && ", "; ", "\n"])
def test_file_is_moved_into_the_new_folder(tmp_path: Path, separator: str):
    """It used to be moved onto gptme's own state file, which destroyed it."""
    (tmp_path / "notes.txt").write_text("precious")
    _run(f"mkdir -p docs{separator}mv notes.txt $_")
    assert (tmp_path / "docs" / "notes.txt").read_text() == "precious"


def test_last_argument_survives_from_one_call_to_the_next(tmp_path: Path):
    _run("mkdir -p 'my docs'")
    _run('touch "$_/a.txt"')
    assert (tmp_path / "my docs" / "a.txt").exists()


def test_last_argument_keeps_quotes_dollars_and_newlines():
    out = _run(
        """true 'a"b $HOME `id` *' && printf '<%s>' "$_"\ntrue $'x\\ny' && printf '<%s>' "$_" """
    )
    assert """<a"b $HOME `id` *>""" in out
    assert "<x\ny>" in out


def test_new_or_restarted_shell_has_no_last_argument():
    """gptme's own setup command must not leave its argument there."""
    shell = ShellSession()
    try:
        assert shell.run('echo "<$_>"', output=False)[1].strip() == "<>"
        shell.run("true abc", output=False)
        shell.restart()
        assert shell.run('echo "<$_>"', output=False)[1].strip() == "<>"
    finally:
        shell.close()


def test_status_is_unchanged():
    assert "rc=3" in _run('(exit 3) || echo "rc=$?"')
    assert "Return code: 3" in _run("(exit 3)")
    assert "Return code: 1" in _run("mkdir -p d && ls -d $_ && false")


@pytest.mark.slow
@pytest.mark.skipif(os.name != "posix", reason="uses a POSIX sudo shim")
@pytest.mark.parametrize("tty_command", ["sudo mkdir -p docs", "sudo false"])
@pytest.mark.parametrize("same_call", [False, True])
def test_tty_statement_cannot_reuse_a_stale_move_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tty_command: str, same_call: bool
) -> None:
    # Exercise the real routing and subprocess without requiring root or a password.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sudo = bin_dir / "sudo"
    sudo.write_text('#!/bin/sh\nexec "$@"\n')
    sudo.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setattr(ShellSession, "_can_use_tty", lambda self: True)
    (tmp_path / "notes.txt").write_text("precious")
    (tmp_path / "build.tar").write_text("build")
    shell = ShellSession()
    try:
        assert shell.run("touch notes.txt", output=False)[0] == 0
        if same_call:
            result = shell.run(f"{tty_command}\nmv build.tar $_", output=False)
        else:
            assert shell.run(tty_command, output=False)[0] == (
                1 if tty_command == "sudo false" else 0
            )
            result = shell.run("mv build.tar $_", output=False)
        assert (tmp_path / "notes.txt").read_text() == "precious"
        assert (tmp_path / "build.tar").read_text() == "build"
        assert result[0] != 0
    finally:
        shell.close()


def test_tracing_does_not_show_the_restore():
    _run("set -x")
    assert "__gptme" not in _run("mkdir -p t && ls -d $_\nls -d $_")
