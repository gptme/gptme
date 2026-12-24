"""Heredocs and here-strings read as code by a shell further in (#7020).

`bash <<< env` was refused, but the same stdin handed on through `sh -c`, a
compound command or a find action reached a shell unchecked, and `$'...'`
operands were read as shlex spells them rather than as bash decodes them.
Everything here is classified as source text; nothing is executed.
"""

import pytest

from gptme.guards._credential_fed_stdin import stdin_code_readings
from gptme.guards._credential_output import credential_output_reason

REFUSED = [
    # The rows from the issue.
    "sh -c bash <<< env",
    "env sh -c bash <<< env",
    r"find . -exec sh -c bash \; <<< env",
    "{ bash; } <<< env",
    "(bash) <<< env",
    r"{ find . -name x -exec bash \; ; } <<< env",
    r"(find . -name x -exec bash \;) <<< env",
    "bash <<< $'env'",
    # Escapes in ANSI-C quoting spell the command out.
    r"bash <<< $'en\x76'",
    "{ bash; } <<< $'env'",
    # A shell named inside the -c script inherits the here-string.
    "sh -c 'bash' <<< env",
    "bash -c 'bash' <<< env",
    "sh -c 'bash -s' <<< env",
    "sh -c 'echo hi; bash' <<< env",
    "nice sh -c 'exec bash' <<< env",
    "timeout 5 sh -c bash <<< env",
    "sudo sh -c bash <<< env",
    # tree-sitter drops `<<<` after another redirect or a compound body.
    "sh -c bash 2>&1 <<< env",
    "{ bash; } 2>&1 <<< env",
    "{ echo hi; bash; } <<< env",
    "if true; then bash; fi <<< env",
    "echo ok; { bash; } <<< env",
    # Other dumps the fed text can hold.
    "(bash) <<< 'set'",
    "(bash) <<< 'set -x; ls'",
    "sh -c bash <<< 'printenv'",
    # zsh prints a named parameter's value; the nested zsh is the reader.
    "{ zsh; } <<< 'typeset GITHUB_TOKEN'",
    # The same forms fed by a heredoc.
    "sh -c bash <<EOF\nenv\nEOF",
    "{ bash; } <<EOF\nenv\nEOF",
    "(bash) <<EOF\nenv\nEOF",
    "find . -exec sh -c bash \\; <<EOF\nenv\nEOF",
]

ALLOWED = [
    # Stdin reaches no shell.
    "sh -c 'cat' <<< env",
    "sh -c cat <<< env",
    "{ cat; } <<< env",
    "(cat) <<< env",
    "{ cat; } <<EOF\nenv\nEOF",
    "while read x; do :; done <<< env",
    "git log --oneline <<< env",
    # A shell reads the text, but the text dumps nothing.
    "sh -c bash <<< 'echo hi'",
    "{ bash; } <<< 'echo hi'",
    "bash <<< $'echo hi'",
    "sh -c bash <<< 'echo $HOME'",
    "{ bash; } <<'EOF'\necho hi\nEOF",
    # bash runs `typeset NAME` silently; only zsh prints the value.
    "{ bash; } <<< 'typeset GITHUB_TOKEN'",
    # `3<<<` feeds fd 3, not stdin.
    "sh -c bash 3<<< env",
    "{ bash; } 3<<< env",
    # The inner here-string feeds the inner bash, not the group's stdin.
    "{ bash <<< 'echo hi'; } <<< env",
    "{ cat <<< env; bash; } 2>&1",
]


@pytest.mark.parametrize("command", REFUSED)
def test_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize("command", ALLOWED)
def test_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    ("operand", "code"),
    [
        ("$'env'", "env"),
        (r"$'en\x76'", "env"),
        (r"$'echo \'hi\''", "echo 'hi'"),
        ("'echo hi'", "echo hi"),
    ],
)
def test_stdin_code_readings_decode_ansi_c(operand: str, code: str) -> None:
    assert code in stdin_code_readings(operand)


@pytest.mark.parametrize(
    "command",
    [
        # A later `< file` replaces the fed text as stdin.
        "{ bash; } <<< env < /dev/null",
        "sh -c bash <<< env < /dev/null",
        "sh -c bash <<EOF < /dev/null\nenv\nEOF",
        # Arguments tree-sitter keeps with the heredoc still make it data.
        "bash <<EOF -c cat\nenv\nEOF",
    ],
)
def test_replaced_or_data_stdin_is_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        # The fed text is the last stdin source, so it is still read.
        "{ bash; } < /dev/null <<< env",
        "sh -c bash < /dev/null <<< env",
        "{ bash; } <<< env < /dev/stdin",
    ],
)
def test_fed_text_after_a_file_is_refused(command: str) -> None:
    assert credential_output_reason(command) is not None
