"""``watch run|until|stream`` runs the command as the shell would read it."""

import re
import shlex
import subprocess
import time

import pytest

from gptme.tools import ToolUse, init_tools
from gptme.tools.watch import (
    _command_from_watch_content,
    take_queued_watch_events,
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "my home"
    folder.mkdir()
    (folder / "done.flag").write_text("ready\n")
    (folder / "a.log").write_text("ERROR one\n")
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.delenv("PWD_MISSING", raising=False)
    monkeypatch.chdir(folder)
    return folder


@pytest.mark.parametrize(
    "command",
    [
        "test -f ~/done.flag",
        'test -f "$HOME/done.flag"',
        'cat ~/"done.flag"',
        "cat $PWD_MISSING ~/done.flag",
        "grep ERROR *.log",
        "cat don?.flag",
        "cat [a-d]one.flag",
        "! test -f missing.flag",
        # Not expanded: quoted, escaped, or not at the start of a word.
        "echo '~/x' \\~/x a~b",
        "echo '$HOME' \\$HOME \"\\$HOME\"",
        "echo '*.log' \"*.log\" \\*.log",
        'echo "say \\"hi\\"" a\\ b \'\' end\\ ',
        # No match: the shell passes the pattern on, so URLs keep working.
        "echo http://localhost/x?q=1",
    ],
)
def test_same_result_as_the_shell(home, command):
    built = _command_from_watch_content(f"until {command} --every 1s")
    assert built is not None

    def run(text):
        p = subprocess.run(
            text, shell=True, capture_output=True, text=True, check=False
        )
        return p.returncode, p.stdout

    assert run(built) == run(command)
    assert run(built)[0] == 0


@pytest.mark.parametrize("path", ["~/done.flag", '"$HOME/done.flag"', "*.flag"])
def test_watch_until_finds_the_file(home, path, monkeypatch):
    monkeypatch.setattr("gptme.tools.watch.current_workspace", lambda: home)
    init_tools(["watch"])
    msgs = list(
        ToolUse(
            "watch", [], f"until test -f {path} --every 0.1s --timeout 5s"
        ).execute()
    )
    armed = re.search(r"Armed watch (\w+)", msgs[0].content)
    assert armed
    end = time.monotonic() + 7
    events: list[tuple[str, str, str]] = []
    while not events and time.monotonic() < end:
        time.sleep(0.05)
        events = [e for e in take_queued_watch_events(None) if e[0] == armed[1]]
    assert [
        (status, text.startswith("condition met:")) for _, text, status in events
    ] == [("fired", True)], events


@pytest.mark.parametrize(
    "command",
    [
        'echo "$(touch x)"',
        'echo "`touch x`"',
        "echo `touch x`",
        "echo $(touch x)",
        # An escaped quote doesn't end the string, so this redirect is live.
        'echo "\\"" > x',
    ],
)
def test_refuses_a_second_command(home, command):
    assert _command_from_watch_content(f"run {command}") is None
    init_tools(["watch"])
    msgs = list(ToolUse("watch", [], f"run {command}").execute())
    assert "shell operators" in msgs[0].content
    assert not (home / "x").exists()


def test_other_words_are_written_plainly():
    assert _command_from_watch_content("run e\\cho 'a' \"b c\" ~") == "echo a 'b c' ~"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  a  b ",
        "a\nb\tc\r\nd",
        "a '' \"\"",
        "a\\ ",
        '\'a b\'c "d\\"e" #f',
        "é ~/ü",
    ],
)
def test_words_and_their_source_match(text):
    from gptme.tools.watch import _split_words

    words = _split_words(text)
    assert words == shlex.split(text)
    assert [shlex.split(w.source) for w in words] == [[w] for w in words]  # type: ignore[attr-defined]
