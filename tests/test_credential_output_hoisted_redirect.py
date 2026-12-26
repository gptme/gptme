"""Words after a mid-command redirect, and BSD `find` value primaries (#5547).

tree-sitter-bash folds every word after `2>/dev/null` into the redirect, so the
echo/printf and `find` print checks used to miss them. Everything here is
classified as source text; nothing is executed.
"""

import pytest

from gptme.guards._credential_output import credential_output_reason

REFUSED = [
    r'find . 2>/dev/null -exec echo "$API_KEY" \;',
    r'find . >/dev/null -exec echo "$API_KEY" \;',
    r'find . 2>/dev/null -name "$API_KEY" -print',
    'echo 2>/dev/null "$API_KEY"',
    'printf 2>/dev/null %s "$API_KEY"',
    # A leading `!` wraps the command in negated_command; the hoisted words
    # must still reach the inner command.
    '! echo 2>/dev/null "$API_KEY"',
    r'! find . 2>/dev/null -exec echo "$API_KEY" \;',
    # macOS/BSD primaries that take an operand: it is data, not an action.
    r'find . -Bnewer -exec -exec echo "$API_KEY" \;',
    r'find . -flags -exec -exec echo "$API_KEY" \;',
    r'find . -Btime -exec -exec echo "$API_KEY" \;',
    r'find . -Bmin -exec -exec echo "$API_KEY" \;',
]

ALLOWED = [
    r"find . 2>/dev/null -exec echo ready \;",
    "find . 2>/dev/null -print",
    "echo 2>/dev/null ready",
    'ls 2>/dev/null "$API_KEY"',
    r"find . -Bnewer -exec -exec echo ready \;",
    r"find . -flags -exec -exec echo ready \;",
]


@pytest.mark.parametrize("command", REFUSED)
def test_refused(command: str) -> None:
    assert credential_output_reason(command)


@pytest.mark.parametrize("command", ALLOWED)
def test_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


# A child handed `{}` prints which paths matched, so the pattern leaks.
PATTERN_REFUSED = [
    # `test`/`[` complain with the matched path, so they print `{}` too.
    r'find . -name "$API_KEY" >/dev/null -exec test {} -gt 0 \;',
    r'find . -name "$API_KEY" -exec [ {} -gt 0 ] \;',
    # A child that prints once per match leaks the pattern without `{}`.
    r'find . -name "$API_KEY" -execdir pwd \;',
    r'find . -name "$API_KEY" -exec date \;',
    r'find . -name "$API_KEY" -exec ls -d {} \;',
    r'find . -name "$API_KEY" -exec cat {} +',
    # `:` is a builtin with no executable: find errors once per match.
    r'find . -name "$API_KEY" -exec : \;',
    # GNU coreutils `true`/`false` print for --version/--help once per match.
    r'find . -name "$API_KEY" -exec true --version \;',
    r'find . -name "$API_KEY" -exec false --help \;',
]

PATTERN_ALLOWED = [
    r"find . -name foo -exec ls -d {} \;",
    r'find . -exec ls -d {} \; -name "$API_KEY"',
    r'find . -name "*.py" -exec test -n "$API_KEY" \;',
    # Operand-free `true` stays quiet, so it is not a per-match output channel.
    r'find . -name "$API_KEY" -exec true \;',
]


@pytest.mark.parametrize("command", PATTERN_REFUSED)
def test_pattern_refused(command: str) -> None:
    assert credential_output_reason(command)


@pytest.mark.parametrize("command", PATTERN_ALLOWED)
def test_pattern_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize("close", ["<&-", "2>&-", "0<&-", "{fd}<&-", "2>&1<&-"])
@pytest.mark.parametrize(
    "command",
    [
        "timeout {} -k 1 5 env",
        "timeout -k {} 1 5 env",
        "nice {} -n 5 env",
        "sudo {} -u bob env",
        "xargs {} -n 1 env",
        "find . {} -exec env \\;",
        "bash {} -c env",
    ],
)
def test_closed_descriptor_does_not_hide_later_words(command: str, close: str) -> None:
    assert credential_output_reason(command.replace("{}", close, 1)) is not None


@pytest.mark.parametrize(
    "command",
    [
        "exec 3>&- 4<&-",
        "exec 9>&-; ls -l",
        "sleep 1 <&- >&- 2>&- &",
        "env 2>&- FOO=1 ls",
        "timeout <&- -k 1 5 ls",
        "echo '2>&- env'",
    ],
)
def test_closed_descriptor_alone_is_not_refused(command: str) -> None:
    assert credential_output_reason(command) is None
