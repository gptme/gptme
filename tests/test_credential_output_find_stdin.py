"""A shell that `find` launches past a `-name -exec` operand, and literal `'$@'` (#5547).

Everything here is classified as source text; nothing is executed.
"""

from types import SimpleNamespace

import pytest

from gptme.guards._credential_output import _may_split, credential_output_reason

REFUSED = [
    # `-name` consumes the first `-exec`, so the shell is the second action and
    # reads the here-string or heredoc as its code.
    r"find . -maxdepth 0 -not -name -exec -exec bash \; <<< env",
    "find . -maxdepth 0 -not -name -exec -exec bash \\; <<'EOF'\nenv\nEOF",
    r"find . -maxdepth 0 -not -name -execdir -execdir sh \; <<< env",
    r"find . -path -ok -exec bash \; <<< printenv",
    r"sudo find . -maxdepth 0 -not -name -exec -exec bash \; <<< env",
    # Unchanged: the naive split already found this one.
    r"find . -maxdepth 0 -exec bash \; <<< env",
    # A double-quoted or bare `$@` can still expand to new find actions.
    r'find . -name "$@" -exec test -n "$API_KEY" \;',
    # The same, with `$(` split by a line continuation (prints the key in bash).
    'set -- x -o -exec echo y; find . -name "$\\\n(printf "\'")"$@""x\\\' -exec test -n "$API_KEY" \\;',
    r'find . -name $@ -exec test -n "$API_KEY" \;',
    r"""find . -name "it's $@" -exec test -n "$API_KEY" \;""",
    # A literal pattern still refuses when an action prints the secret.
    r"""find . -name '$@' -print -exec echo "$API_KEY" \;""",
]

ALLOWED = [
    # The shell takes its code from -c; the here-string is plain stdin data.
    r"find . -maxdepth 0 -not -name -exec -exec bash -c 'echo hi' \; <<< env",
    r"find . -name -exec -exec cat \; <<< env",
    r"find . -name '*.py' -exec grep foo {} \; <<< x",
    # Single quotes, ANSI-C quotes and a backslash keep `$@` a literal pattern.
    r"""find . -name '$@' -exec test -n "$API_KEY" \;""",
    r"""find . -name $'$@' -exec test -n "$API_KEY" \;""",
    r'find . -name \$@ -exec test -n "$API_KEY" \;',
]


# Words the regex quote pass misreads: bash leaves the `$@` below unquoted, so
# it can splice in find actions. The full guard also refuses these through other
# layers (they do not shlex-split), so `_may_split` is tested directly.
NESTED_QUOTE_WORDS = [
    r'''"$(printf "'")"$@"'"''',
    r'''"`printf "'"`"$@"'"''',
    r'''"${X:-"'"}"$@"'"''',
    # A line continuation hides `$(` and `${` from a plain regex; bash removes it.
    '"$\\\n(printf "\'")"$@"\'"',
    '"$\\\n{X:-"\'"}"$@"\'"',
    '"$\\\n@"',
]


@pytest.mark.parametrize("word", NESTED_QUOTE_WORDS)
def test_may_split_keeps_dollar_at_beside_nested_quotes(word: str) -> None:
    assert _may_split(SimpleNamespace(text=word.encode()))  # type: ignore[arg-type]


# An escaped backslash before a newline is not a line continuation: bash keeps
# both inside the ANSI-C quotes, then expands the unquoted `$@`.
ESCAPED_BACKSLASH_NEWLINE_WORDS = [
    "$'a\\\\\n'$@'x'",
    "$'a\\\\\\\\\n'$@'x'",
    # An odd run still ends in a continuation, so the `$@` after it is unquoted.
    "$'a\\\\\\\n'$@'x'",
]


@pytest.mark.parametrize("word", ESCAPED_BACKSLASH_NEWLINE_WORDS)
def test_may_split_keeps_dollar_at_after_escaped_backslash_newline(word: str) -> None:
    assert _may_split(SimpleNamespace(text=word.encode()))  # type: ignore[arg-type]


def test_may_split_still_reads_single_quoted_dollar_at_as_literal() -> None:
    assert not _may_split(SimpleNamespace(text=b"'$@'"))  # type: ignore[arg-type]


@pytest.mark.parametrize("command", REFUSED)
def test_refused(command: str) -> None:
    assert credential_output_reason(command)


@pytest.mark.parametrize("command", ALLOWED)
def test_allowed(command: str) -> None:
    assert credential_output_reason(command) is None
