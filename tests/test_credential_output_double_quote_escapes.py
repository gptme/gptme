"""Credential-output policy: backslash escapes inside `"..."` (gptme#6813).

Inside double quotes bash drops the backslash before `$`, a backtick, `"`, `\\`
and a newline. POSIX shlex only drops it before `"` and `\\`, so a nested
`-c` script read `\\$KEY` (escaped) where the inner shell gets `$KEY`.
"""

import pytest

from gptme.guards._bash_parse import _parse_bash
from gptme.guards._credential_output import credential_output_reason
from gptme.guards._credential_words import _hoisted_words, _split_words


@pytest.mark.parametrize(
    "command",
    [
        'bash -c "echo \\$API_KEY"',
        'bash -c "echo \\"\\$API_KEY\\""',
        'bash -c "echo \\${API_KEY}"',
        'bash -c "echo \\$(printenv API_KEY)"',
        'bash -c "echo \\`printenv API_KEY\\`"',
        # Five backslashes: the inner shell gets `echo \\$API_KEY`, an escaped
        # backslash followed by a live expansion.
        'bash -c "echo \\\\\\\\\\$API_KEY"',
        'sh -c "echo \\$API_KEY"',
        'fish -c "echo \\$API_KEY"',
        # Assignments before the command name are sliced off; offsets still hold.
        'X="\\$A" bash -c "echo \\$API_KEY"',
        # Words tree-sitter folds into a redirect go through `_hoisted_words`.
        'bash 2>&1 -c "echo \\$API_KEY"',
        'bash 2>&1 -c "echo \\`printenv API_KEY\\`"',
    ],
)
def test_escaped_expansion_in_nested_script_is_refused(command):
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # `\\$` is an escaped backslash: the inner shell gets `echo \$API_KEY`,
        # which prints the literal text.
        'bash -c "echo \\\\$API_KEY"',
        'bash -c "echo \\\\\\$API_KEY"',
        'bash 2>&1 -c "echo \\\\$API_KEY"',
        'bash -c "echo \\$HOME"',
        # The outer shell prints the literal `$API_KEY`.
        'echo "\\$API_KEY"',
        'printf "%s\\n" "\\$API_KEY"',
    ],
)
def test_literal_dollar_is_not_flagged(command):
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    ("command", "words"),
    [
        ('sh -c "echo \\"\\$1\\"" _ x', ["sh", "-c", 'echo "$1"', "_", "x"]),
        ('bash -c "a\\$b\\`c\\`"', ["bash", "-c", "a$b`c`"]),
        ('bash -c "a\\\\$b"', ["bash", "-c", "a\\$b"]),
        ('bash -c "a\\\\\\$b"', ["bash", "-c", "a\\$b"]),
        # Bash removes a backslash-newline inside double quotes entirely.
        ('bash -c "printenv API_\\\nKEY"', ["bash", "-c", "printenv API_KEY"]),
        # Other escapes keep their backslash, as in bash.
        ('bash -c "a\\zb"', ["bash", "-c", "a\\zb"]),
        # Single quotes and unquoted text are untouched.
        ("bash -c 'a\\$b'", ["bash", "-c", "a\\$b"]),
        # Inside `"..."`, `$'` does not start an ANSI-C string.
        ("bash -c \"$'a\\'b' \\$c\"", ["bash", "-c", "$'a\\'b' $c"]),
        # An ANSI-C word that sends `_split_words` to its fallback path.
        ("bash -c $'a\\'b' \"\\$c\"", ["bash", "-c", "a'b", "$c"]),
    ],
)
def test_split_words_follows_bash_double_quote_rules(command, words):
    node = _parse_bash(command.encode()).children[0]
    assert _split_words(node) == words


def test_hoisted_words_follow_bash_double_quote_rules():
    statement = _parse_bash(b'bash 2>&1 -c "echo \\$KEY \\\\$X"').children[0]
    redirects = [c for c in statement.children if c.type == "file_redirect"]
    assert _hoisted_words(redirects) == ["-c", "echo $KEY \\$X"]
