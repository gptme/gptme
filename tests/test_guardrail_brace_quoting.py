"""Brace expansion only applies to unquoted text; quoting decides, not whitespace."""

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
        # A quoted space must not turn an unquoted over-budget list into a literal.
        'cat ~/.{aws," ",{1..99}}/config',
        'cat ~/.{aws,"a b",{1..99}}/config',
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


def test_quote_in_a_comment_does_not_mask_later_braces(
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
