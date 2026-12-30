"""Bash expands braces first, so a search is judged by the words that come out."""

import shlex
import subprocess
from pathlib import Path

import pytest

from gptme.guards import _secret_reach
from gptme.guards._brace_expansion import TooManyWords, expand_braces, expand_word
from gptme.guards.secret_path import reads_secret
from gptme.tools.shell_validation import is_allowlisted


@pytest.fixture
def gnu_grep(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rules of GNU grep, also when the tests run on a Mac."""
    monkeypatch.setattr(_secret_reach, "_MAY_BE_BSD_GREP", False)


def _bash_words(text: str, option: str) -> str:
    script = f"set -f {option}; X=v; printf '<%s>' {text}"
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    ).stdout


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
        # Backslash and backtick are among the letters between Z and a.
        "{Z..a}",
        "{a..Z}",
        "x{A..z..27}y",
        r"\\{A..z..27}",
        "{A..z..27}{A..z..27}",
        "{A..z..27}{'q r',$X}",
        # A closing brace with no comma or range before it is text.
        "{x},*.env}",
        "q{},a}",
        "{},a}",
        "{a,b}{},c}",
        "{x..},z}",
        "{x..y},z}",
    ],
)
def test_expansion_is_what_bash_makes_of_it(word: str) -> None:
    assert _bash_words(" ".join(expand_word(word)), "+B") == _bash_words(word, "-B")


@pytest.mark.parametrize(
    ("word", "since_5_3"),
    [
        ("{a..{b,c}}", "<{a..b}><{a..c}>"),
        (
            "{x..{1..3}}k{a,b}",
            "<{x..1}ka><{x..1}kb><{x..2}ka><{x..2}kb><{x..3}ka><{x..3}kb>",
        ),
        ("{'a,b'..c}", "<{a,b..c}>"),
    ],
)
def test_malformed_range_is_read_as_before_bash_5_3(word: str, since_5_3: str) -> None:
    # bash 5.3 keeps the outer braces. The guard keeps the older reading, which
    # is the one that can name a real file.
    ours = _bash_words(" ".join(expand_word(word)), "+B")
    assert ours != since_5_3
    assert _bash_words(word, "-B") in (ours, since_5_3)


def test_only_words_of_commands_are_expanded() -> None:
    source = b"X={a,b}; f() { echo $(cat {c,d}) > {e,f}; } # {g,h}"
    assert expand_braces(source) == (source.replace(b"{c,d}", b"c d"), set())


@pytest.mark.parametrize(
    "command",
    [
        "printf '<%s>' {x,#}; printf '<%s>' y",
        "printf '<%s>' {x,#a} y",
        "printf '<%s>' {x,2}>&1 y",
        "printf '<%s>' $(printf '%s ' {x,#}) y",
        "echo {if,!,{,}}",
        # tree-sitter takes the first word apart, and joins the two of the second.
        r"printf '<%s>' {a,b}\,{c,d}",
        "printf '<%s>' } {x,#}; printf '<%s>' y",
        "printf '<%s>' {Z..a} '`' y; printf '<%s>' z",
    ],
)
def test_expanded_text_reads_the_same(command: str) -> None:
    def output(script: str, option: str) -> str:
        return subprocess.run(
            ["bash", option, "-c", script], capture_output=True, text=True, check=True
        ).stdout

    expanded, unjudged = expand_braces(command.encode())
    assert not unjudged
    assert output(expanded.decode(), "+B") == output(command, "-B")


@pytest.mark.parametrize(
    "word",
    [
        "{1..99999999999999999999}",
        "{1..1..99999999999999999999}",
        "{1.." + "9" * 5000 + "}",
    ],
)
def test_range_with_too_large_a_number_is_left_alone(word: str) -> None:
    assert expand_word(word) == [word]


def test_widest_range_is_too_many_words() -> None:
    with pytest.raises(TooManyWords):
        expand_word(f"{{{-(2**63)}..{2**63 - 1}}}")


def test_no_value_of_a_range_is_left_out(folder: Path) -> None:
    assert expand_word("{1..1024}") == [str(n) for n in range(1, 1025)]
    (folder / "notes50").symlink_to(folder / "sub" / "prod.env")
    (folder / "pkg50").mkdir()
    (folder / "pkg50" / "prod.env").write_text("client_secret=synthetic\n")
    for values in ("{1..99}", "{1..5000}"):
        assert reads_secret(f"cat notes{values}", folder)
        assert reads_secret(f"grep -r client pkg{values}", folder)
    assert not reads_secret("cat other{1..99}", folder)
    assert not reads_secret("echo {1..5000}", folder)


def test_braces_nested_too_deep_are_not_judged(folder: Path) -> None:
    command = "cat sub/prod.{env,x}"
    for name in "abcdef":
        command = f"echo {{{name},$({command})}}"
        assert reads_secret(command, folder)


def test_number_of_words_is_bounded() -> None:
    for word in ("{1..1025}", "{1..99999}", "{a..z}" * 3):
        with pytest.raises(TooManyWords):
            expand_word(word)
    many = b"echo " + b"{a..z}" * 3
    assert expand_braces(many + b"; cat {c,d}") == (many + b"; cat c d", {many})
    nested = b"echo " + b"{a," * 5000 + b"b" + b"}" * 5000
    assert expand_braces(nested) == (nested, {nested})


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
        "echo {x,#}; grep -r --include=*.{py,env} client .",
        "echo } {x,#}; grep -r --include=*.{py,env} client .",
        # A backslash and a backtick come out of the range.
        "echo {Z..a} '`'; grep -r --include=*.{py,env} client .",
        "echo {A..z..27} ; grep -r --include=*.{py,env} client .",
        "(echo {Z..a}x '`'); grep -r --include=*.{py,env} client .",
        "echo {A..z..31}'`'; grep -r --include=*.{py,env} client .",
        "echo {A..z..27}\"w\"'`'; grep -r --include=*.{py,env} client .",
        "echo {A..z..31}#'\ncat sub/prod.env\n#`'",
        "cat sub/pro{A..z..27}d.env",
        "{cat,sub/prod.env}",
        "echo x; {cat,sub/prod.env} notes.txt",
        "{{cat,sub/prod.env},notes.txt}",
        "{bash,-c,'cat sub/prod.env'}",
        # More words than are judged.
        "{cat,sub/prod.env,{a..z}{a..z}{a..z}}",
        "cat {a..z}{a..z}{a..z}",
        "cat 2>&1 {a..z}{a..z}{a..z}",
        "{cat,sub/prod.env} {a..z}{a..z}{a..z}",
        "env {-i,cat} sub/prod.env {a..z}{a..z}{a..z}",
        "{bash,-c,'cat sub/prod.env'} {a..z}{a..z}{a..z}",
        "bash {-c,'cat sub/prod.env'} {a..z}{a..z}{a..z}",
        # Not a brace: `^` negates in a filter as `!` does.
        "grep -r --include='[^n]*' client .",
        "grep -r --exclude-dir='[^s]*' client sub",
        # The cwd is not excluded when no path is given.
        "grep -r --exclude-dir='[^s]*' client",
        "grep -r --exclude-dir='[!s]*' client",
        # Nor when it is given as `.`, whatever its own name is.
        "grep -r --exclude-dir='[!s]*' client .",
        "grep -r --exclude-dir='[!s]*' client ./",
        'grep -r --exclude-dir="$(basename $PWD)" client .',
        "grep -r --exclude-dir=sub client ./sub/.",
        # An include is compared with the whole path of a file named here.
        "grep --include='[^p]*' client ./sub/prod.env",
        "grep --include='s*' client sub/prod.env",
        "grep --include='./s*' client ./sub/prod.env",
        "grep --include='./sub/*' client ./sub/*.env",
        "grep --include='s*' client */prod.env",
    ],
)
def test_braces_that_reach_a_secret_file(folder: Path, command: str) -> None:
    assert reads_secret(command, folder)
    assert not is_allowlisted(command, cwd=folder)


@pytest.mark.usefixtures("gnu_grep")
@pytest.mark.parametrize(
    "command",
    [
        "grep -r --include=*.{py,ts} client .",
        "grep -rn client --include={*.py,*.ts} . | head -20",
        "grep -r --include '*.{py,env}' client .",  # quoted: one odd name
        "cat {notes,other}.txt",
        "{cat,notes.txt}",
        "{ cat notes.txt; }",
        "grep -E 'a{1,2}' notes.txt",
        "grep -r --exclude='[!n]*' client .",
        "grep -r --exclude-dir='s*' client sub/",
        "grep -r --exclude-dir=sub/ client .",
        "grep -r --exclude-dir='s*' client",
        "grep --exclude='p*' client sub/prod.env",
        "grep --include='*.txt' client sub/prod.env notes.txt",
        "echo {a..z}{a..z}{a..z}",  # reads no file
        "echo {a..z}{a..z}{a..z}; grep client notes.txt",
        "bash -c 'echo {a..z}{a..z}{a..z}'; grep client notes.txt",
        "echo {1..99999999999999999999}",
    ],
)
def test_braces_that_reach_no_secret_file(folder: Path, command: str) -> None:
    assert not reads_secret(command, folder)


@pytest.mark.parametrize("operand", ["sub/prod.env", "sub/*.env", "./s*/prod.env"])
def test_include_is_not_compared_with_the_folders_of_the_workspace(
    folder: Path, operand: str
) -> None:
    # grep sees only what was typed, so it skips the file here.
    for name in (folder.name, folder.parts[1]):
        assert not reads_secret(f"grep --include='{name}*' client {operand}", folder)
    # Written with the whole path, grep sees the folders, too.
    for whole in (f"{folder}/sub/prod.env", f"{folder}/sub/*.env"):
        assert reads_secret(f"grep --include='{folder.name}*' client {whole}", folder)


def test_include_is_compared_with_the_home_folder(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(folder))
    for operand in ("~/sub/prod.env", "~/sub/*.env", "$HOME/sub/prod.env"):
        command = f"grep --include='{folder.name}*' client {operand}"
        assert reads_secret(command, folder)


def test_copies_of_a_nested_script_are_judged_once(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts: list[bytes] = []

    def counted(source: bytes) -> tuple[bytes, set[bytes]]:
        scripts.append(source)
        assert len(scripts) < 20
        return expand_braces(source)

    monkeypatch.setattr(_secret_reach, "expand_braces", counted)
    for reader, secret in (("cat notes.txt", False), ("cat sub/prod.env", True)):
        command = reader
        for _ in range(3):
            command = f"echo {{1..30}}$(bash -c {shlex.quote(command)})"
        scripts.clear()
        assert bool(reads_secret(command, folder)) is secret


def test_same_command_with_another_input_is_judged_again(folder: Path) -> None:
    assert reads_secret("cat; cat < sub/prod.env", folder)
    assert reads_secret("cat < sub/prod.env; cat", folder)
    assert reads_secret("echo x | rg client; rg client", folder)
    assert reads_secret("rg client; echo x | rg client", folder)


def test_size_of_the_copies_is_bounded() -> None:
    with pytest.raises(TooManyWords):
        expand_word("{1..1000}$(echo " + "x" * 1000 + ")")
    long = "'{" + "x" * 2**19 + "'"
    assert expand_word(long) == [long]


@pytest.mark.parametrize(
    "command",
    [
        "grep -r --include={x},*.env} client .",
        "cat {x},prod.env}",
        "cat {prod.env..{,x}}",
    ],
)
def test_closing_brace_that_is_text_hides_no_file(tmp_path: Path, command: str) -> None:
    (tmp_path / "prod.env").write_text("client_secret=hunter2\n")
    (tmp_path / "prod.env..").write_text("client_secret=hunter2\n")
    if ".." in command and "{" in _bash_words("{prod.env..{,x}}", "-B"):
        pytest.skip("bash 5.3 keeps the outer braces, so no file has this name")
    shown = subprocess.run(
        ["bash", "-c", command],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,  # one of the words names no file
    )
    assert "hunter2" in shown.stdout
    assert reads_secret(command, tmp_path)
    assert not is_allowlisted(command, cwd=tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        # With this variable, [^n] is "^ or n". It can also be set in the session.
        "POSIXLY_CORRECT=1 grep -r --exclude='[^n]*' client .",
        "export POSIXLY_CORRECT=1; grep -r --exclude-dir='[^x]*' client .",
        "POSIXLY_CORRECT=1 grep -r --exclude-from=skip.txt client .",
        "POSIXLY_CORRECT=1 grep -r --include='[^p]*' client .",
        # Without it, "not n".
        "grep -r --include='[^n]*' client .",
        # The name of the folder is "sub/" for grep.
        "grep -r --exclude-dir=sub client sub/",
        "grep -r --exclude-dir=sub client ./sub//",
        "grep -r --exclude-dir=sub/ client sub/",
        "grep -r --exclude-dir=sub client s*/",
        "x=/; grep -r --exclude-dir=sub client sub$x",
    ],
)
def test_filter_that_skips_less_than_it_seems(folder: Path, command: str) -> None:
    (folder / "skip.txt").write_text("[^n]*\n")
    shown = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, cwd=folder, check=False
    )
    assert "prod.env" in shown.stdout or "client_secret" in shown.stdout
    assert reads_secret(command, folder)
    assert not is_allowlisted(command, cwd=folder)
