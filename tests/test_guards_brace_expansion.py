"""Bash expands braces first, so a search is judged by the words that come out."""

import subprocess
from pathlib import Path

import pytest

from gptme.guards._brace_expansion import TooManyWords, expand_braces, expand_word
from gptme.guards.secret_path import reads_secret
from gptme.tools.shell_validation import is_allowlisted


@pytest.mark.parametrize(
    "word",
    [
        "--include=*.{py,env}",
        "--include={'*.py',*.env}",
        "{a,b{c,d}}e",
        "{a,}",
        "x{,y}",
        "{a}",
        "{a{b,c}}",
        "{a,b",
        "{1..3}",
        "{03..1}",
        "{1..9..4}",
        "{c..a}",
        "'{a,b}'",
        '"{a,b}"',
        r"\{a,b}",
        r"{a\,b,c}",
        "{'a,b',c}",
        "${X:-{a,b}}",
        "{$X,b}",
    ],
)
def test_expansion_is_what_bash_makes_of_it(word: str) -> None:
    def words(text: str, option: str) -> str:
        script = f"set -f {option}; X=v; printf '<%s>' {text}"
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, check=True
        ).stdout

    assert words(" ".join(expand_word(word)), "+B") == words(word, "-B")


def test_only_words_of_commands_are_expanded() -> None:
    source = b"X={a,b}; f() { echo $(cat {c,d}) > {e,f}; } # {g,h}"
    assert expand_braces(source) == source.replace(b"{c,d}", b"c d")


def test_number_of_words_is_bounded() -> None:
    assert expand_word("{1..99999}") == ["1", "99999"]
    with pytest.raises(TooManyWords):
        expand_word("{a..z}" * 3)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "prod.env").write_text("client_secret=synthetic\n")
    (tmp_path / "notes.txt").write_text("client\n")
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --include=*.{py,env} client .",
        "grep -rn client --include={*.py,*.env} .",
        "grep -r --include={'*.py','*.env'} client .",
        # `--exclude a client sub`: the second word is the pattern.
        "grep -r --exclude {a,client} sub",
        "grep {-r,client} sub",
        "bash -c 'grep -r --include=*.{py,env} client .'",
        "cat {a..z}{a..z}{a..z}",  # more words than are judged
        # Not a brace: `^` negates in a filter as `!` does.
        "grep -r --include='[^n]*' client .",
        "grep -r --exclude-dir='[^s]*' client sub",
    ],
)
def test_braces_that_reach_a_secret_file(folder: Path, command: str) -> None:
    assert reads_secret(command, folder)
    assert not is_allowlisted(command, cwd=folder)


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --include=*.{py,ts} client .",
        "grep -rn client --include={*.py,*.ts} . | head -20",
        "grep -r --include '*.{py,env}' client .",  # quoted: one odd name
        "cat {notes,other}.txt",
        "grep -E 'a{1,2}' notes.txt",
        "grep -r --exclude='[^n]*' client .",
        "echo {a..z}{a..z}{a..z}",  # reads no file
    ],
)
def test_braces_that_reach_no_secret_file(folder: Path, command: str) -> None:
    assert not reads_secret(command, folder)
