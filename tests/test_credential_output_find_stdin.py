"""A shell that `find` launches past a `-name -exec` operand, and literal `'$@'` (#5547).

Everything here is classified as source text; nothing is executed.
"""

import pytest

from gptme.guards._credential_output import credential_output_reason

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


@pytest.mark.parametrize("command", REFUSED)
def test_refused(command: str) -> None:
    assert credential_output_reason(command)


@pytest.mark.parametrize("command", ALLOWED)
def test_allowed(command: str) -> None:
    assert credential_output_reason(command) is None
