"""`$_` in the shell tool is the last argument of the user's previous command."""

import shutil
from pathlib import Path

import pytest

from gptme.tools import ToolUse, init_tools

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


def test_status_is_unchanged():
    assert "rc=1" in _run('false; echo "rc=$?"')
    assert "rc=3" in _run('(exit 3) || echo "rc=$?"')


def test_tracing_does_not_show_the_restore():
    _run("set -x")
    assert "__gptme" not in _run("mkdir -p t && ls -d $_\nls -d $_")
