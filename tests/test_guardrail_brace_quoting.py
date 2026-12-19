"""Words are dequoted, so the literal and the brace-expanded reading are both checked."""

from pathlib import Path

import pytest

from gptme.hooks.guardrails import _find_secret_path_in_cmd


@pytest.fixture
def secret_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "# synthetic fixture\nOPENROUTER_API_KEY=synthetic\n"
    )
    return tmp_path


@pytest.mark.parametrize(
    "command",
    [
        # Over budget, with or without a quoted space, is refused rather than skipped.
        'cat ~/.{aws," ",{1..600}}/config',
        'cat ~/.{aws,"a b",{1..600}}/config',
    ],
)
def test_partly_quoted_over_budget_list_fails_closed(
    secret_tree: Path, command: str
) -> None:
    assert _find_secret_path_in_cmd(command, secret_tree) is not None


@pytest.mark.parametrize(
    "command",
    [
        "grep -rF TOKEN '{src,-l}'",
        'grep -rF TOKEN "{src,-l}"',
        "grep -rF TOKEN \\{src,-l\\}",
    ],
)
def test_quoted_brace_directory_is_searched_literally(
    secret_tree: Path, command: str
) -> None:
    # Bash passes the literal directory name; `-l` is not a flag. The directory
    # holds a secret file, so the recursive search must be refused.
    literal = secret_tree / "{src,-l}"
    literal.mkdir()
    (literal / "prod.env").write_text("TOKEN=synthetic\n")
    (secret_tree / "src").mkdir()
    assert _find_secret_path_in_cmd(command) is not None


def test_unquoted_brace_words_become_real_flags(secret_tree: Path) -> None:
    # Unquoted, bash builds `grep -rF TOKEN src -l`: files-only output.
    (secret_tree / "src").mkdir()
    (secret_tree / "src" / "prod.env").write_text("TOKEN=synthetic\n")
    assert _find_secret_path_in_cmd("grep -rF TOKEN {src,-l}") is None


@pytest.mark.parametrize("command", ["grep -r 'KEY{1,2}'", "rg 'a{1,3}'"])
def test_quoted_quantifier_keeps_implicit_search_root(
    secret_tree: Path, command: str
) -> None:
    # rg skips hidden files, so give it a visible secret file as well.
    (secret_tree / "prod.env").write_text("KEY1=synthetic\naa=1\n")
    assert _find_secret_path_in_cmd(command) is not None


def test_quote_in_a_comment_does_not_hide_later_braces(
    secret_tree: Path,
) -> None:
    command = 'echo hi # "\npython x.py --key=~/.{aws,x}/config\necho "done"'
    assert _find_secret_path_in_cmd(command, secret_tree) is not None


@pytest.mark.parametrize(
    "command",
    [
        "bash -c 'cat ~/.{aws,x}/credentials'",
        'sh -c "cat ~/.{aws,x}/credentials"',
    ],
)
def test_quoted_shell_script_is_still_brace_expanded(
    secret_tree: Path, command: str
) -> None:
    # The braces are quoted for the outer shell but unquoted for the script it runs.
    assert _find_secret_path_in_cmd(command, secret_tree) is not None


def test_over_64_word_brace_list_is_allowed(secret_tree: Path) -> None:
    # A common loop and a compact JSON body are not secret reads.
    for command in (
        "for i in {1..100}; do echo $i; done",
        "ls # {1..100}",
        "curl -d '{" + ",".join(f'"k{i}":{i}' for i in range(70)) + "}' http://x",
    ):
        assert _find_secret_path_in_cmd(command, secret_tree) is None


def test_quoted_shell_script_reads_brace_expanded_secret_file(
    secret_tree: Path,
) -> None:
    # Not secret by name until expanded: `{notes,.env}` -> `.env`.
    command = "bash -c 'cat {notes,.env}'"
    assert _find_secret_path_in_cmd(command, secret_tree) is not None


@pytest.mark.parametrize(
    "command",
    [
        # Bash drops the escaped/quoted brace out of the list syntax; the word
        # still expands to ~/.aws/config. The dequoted word hid it.
        "cat ~/.{a,\\}}ws/config",
        "cat ~/.{a,'}'}ws/config",
        'cat ~/.{a,"}"}ws/config',
        "cat ~/.{\\{,a}ws/config",
        "cat ~/.{aws,\\}}/config",
        "cat ~/.{aws,'}'}/config",
    ],
)
def test_quoted_or_escaped_brace_inside_a_list_still_expands(command: str) -> None:
    assert _find_secret_path_in_cmd(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "for i in {1..1000}; do echo $i; done",
        "curl -d '[" + ",".join('{"a":1,"b":2}' for _ in range(10)) + "]' http://x",
        "curl -d '{" + ",".join(f'"k{i}":1' for i in range(600)) + "}' http://x",
        'python3 -c "' + ";".join("d={'a':1,'b':2,'c':3}" for _ in range(6)) + '"',
        "echo '{a,b}' # it's",
        "cat ~/.'{aws,x}'/config",
    ],
)
def test_quoted_braces_and_big_numeric_ranges_do_not_trip_the_budget(
    command: str,
) -> None:
    # Bash expands none of these into a list, so they are ordinary commands.
    assert _find_secret_path_in_cmd(command) is None


def test_over_budget_unquoted_list_is_refused() -> None:
    # Padding a list past the budget must not hide an operand (`{x,...,.env}`).
    items = ",".join("x" for _ in range(600))
    assert _find_secret_path_in_cmd(f"cat {{{items}}}") is not None
    assert _find_secret_path_in_cmd(f"cp {{{items},.env}} /tmp/o") is not None


def test_many_unmatched_braces_are_refused_quickly() -> None:
    import time

    start = time.monotonic()
    assert _find_secret_path_in_cmd("cat " + "{" * 500 + "x" * 200_000) is not None
    assert time.monotonic() - start < 1.0
