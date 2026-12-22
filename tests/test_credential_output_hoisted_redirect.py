"""Words after a mid-command redirect, and BSD `find` value primaries (#5547).

tree-sitter-bash folds every word after `2>/dev/null` into the redirect, so the
echo/printf and `find` print checks used to miss them. Everything here is
classified as source text; nothing is executed.
"""

import pytest

from gptme.guards._credential_output import _shell_options, credential_output_reason
from gptme.guards._credential_shells import positional_scripts

REFUSED = [
    r'find . 2>/dev/null -exec echo "$API_KEY" \;',
    r'find . >/dev/null -exec echo "$API_KEY" \;',
    r'find . 2>/dev/null -name "$API_KEY" -print',
    'echo 2>/dev/null "$API_KEY"',
    'printf 2>/dev/null %s "$API_KEY"',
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


# The secret reaches a `-c` script as a positional parameter.
POSITIONAL_REFUSED = [
    """sh -c 'echo "$1"' _ "$API_KEY\"""",
    """bash -c 'printf %s "$0"' "$API_KEY\"""",
    """sh -c 'echo "${1}"' _ "$API_KEY\"""",
    """bash -c 'echo "$@"' _ ok "$API_KEY\"""",
    """sh -c 'echo "$2"' _ ok "prefix-$API_KEY\"""",
    r"""find . -exec sh -c 'echo "$1"' _ "$API_KEY" \;""",
    # A suffix must not turn the name into another variable ($API_KEYsuffix).
    """sh -c 'echo "$1suffix"' _ "$API_KEY\"""",
    # An option value equal to the script text must not shift the operands.
    """bash --rcfile 'echo "$1"' -c 'echo "$1"' _ "$API_KEY\"""",
    # A modifier on either side still expands the variable.
    """sh -c 'echo "$1"' _ "${API_KEY:-}\"""",
    # An escaped or quoted brace in a modifier is text: it must not end the
    # scan past the real `}` and fold the later `echo "$2"` into the modifier.
    r"""sh -c 'test -n "${1#\{}"; echo "$2"; : "}"' _ x "$API_KEY\"""",
    r"""sh -c 'test -n "${1:-"{"}"; echo "$2"; : "}"' _ x "$API_KEY\"""",
    r"""sh -c "test -n '${1#'{'}'; echo \"\$2\"; : '}'" _ x "$API_KEY\"""",
    """sh -c 'echo "$1"' _ "${API_KEY%%x}\"""",
    """sh -c 'echo "${1:-}"' _ "$API_KEY\"""",
    """sh -c 'echo "${1:0:8}"' _ "$API_KEY\"""",
    """sh -c 'echo "${1#p}"' _ "$API_KEY\"""",
    # A variable nested in a default is still passed in.
    """sh -c 'echo "$1"' _ "${UNSET:-$API_KEY}\"""",
    """sh -c 'echo "$1"' _ "${UNSET:+$API_KEY}\"""",
    # A script that renumbers or rebinds its positionals reads any operand.
    """sh -c 'shift; echo "$1"' _ ok "$API_KEY\"""",
    """sh -c 'set -- "$2"; echo "$1"' _ x "$API_KEY\"""",
    # `set` with a plain word rebinds too, also behind `if`/`!`; so does a function.
    """sh -c 'set "$2"; echo "$1"' _ ok "$API_KEY\"""",
    """sh -c 'set -e "$2"; echo "$1"' _ ok "$API_KEY\"""",
    """sh -c 'if true; then set "$2"; fi; echo "$1"' _ ok "$API_KEY\"""",
    """sh -c 'f() { echo "$1"; }; f "$2"' _ ok "$API_KEY\"""",
    """bash -c 'function f { echo "$1"; }; f "$2"' _ ok "$API_KEY\"""",
    # zsh `$argv` is the positional list; `command`/`builtin`/`eval` and a spaced
    # `f ( )` do not hide a rebind.
    """zsh -c 'echo $argv' _ "$API_KEY\"""",
    """zsh -c 'echo ${argv[1]}' _ x "$API_KEY\"""",
    """sh -c 'command shift; echo "$1"' _ ok "$API_KEY\"""",
    """sh -c 'builtin set -- "$2"; echo "$1"' _ ok "$API_KEY\"""",
    """sh -c 'f ( ) { echo "$1"; }; f "$2"' _ ok "$API_KEY\"""",
    # Modifier text must not turn into a comment that hides a later expansion.
    """sh -c 'echo ${1#prefix} "$2"' _ "$HOME" "$API_KEY\"""",
    """sh -c 'echo ${1%suffix} "$2"' _ "$HOME" "$API_KEY\"""",
    """sh -c 'echo ${1:-#x} "$2"' _ "$HOME" "$API_KEY\"""",
    # A positional nested in another positional's modifier is substituted too.
    """sh -c 'echo "${1:+$1}"' _ "$API_KEY\"""",
    """sh -c 'echo "${1:-$2}"' _ "" "$API_KEY\"""",
    """sh -c 'echo "${1:-${2}}"' _ "" "$API_KEY\"""",
]

POSITIONAL_ALLOWED = [
    """sh -c 'echo "$1"' _ ready""",
    """sh -c 'echo "$1"' _ "$HOME\"""",
    """sh -c 'test -n "$1"' _ "$API_KEY\"""",
    """sh -c 'echo "$2"' _ "$API_KEY" ok""",
    """sh -c 'echo $2' _ "$HOME" 'a; env' """,
    # Rebinding with no secret operand, and `set -e`, stay allowed.
    """sh -c 'shift; echo "$1"' _ ok ready""",
    """sh -c 'set -e; echo "$1"' _ ready""",
    """sh -c 'set -e; echo "$2"' _ "$API_KEY" ready""",
    # A word spelled `shift`/`set` that is not a command rebinds nothing.
    """sh -c 'echo shift; echo "$2"' _ "$API_KEY" ready""",
    """sh -c 'echo set -- argv; echo "$2"' _ "$API_KEY" ready""",
    # A length expansion prints a number, not the value.
    """sh -c 'echo "${#1}"' _ "$API_KEY\"""",
    # A presence check prints its alternate word, on either side.
    """sh -c 'echo "${1:+set}"' _ "$API_KEY\"""",
    """sh -c 'echo "$1"' _ "${API_KEY:+set}\"""",
    """sh -c 'echo "$1"' _ "${#API_KEY}\"""",
]


@pytest.mark.parametrize("command", POSITIONAL_REFUSED)
def test_positional_refused(command: str) -> None:
    assert credential_output_reason(command)


@pytest.mark.parametrize("command", POSITIONAL_ALLOWED)
def test_positional_allowed(command: str) -> None:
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
]

PATTERN_ALLOWED = [
    r"find . -name foo -exec ls -d {} \;",
    r'find . -exec ls -d {} \; -name "$API_KEY"',
    r'find . -name "*.py" -exec test -n "$API_KEY" \;',
]


@pytest.mark.parametrize("command", PATTERN_REFUSED)
def test_pattern_refused(command: str) -> None:
    assert credential_output_reason(command)


@pytest.mark.parametrize("command", PATTERN_ALLOWED)
def test_pattern_allowed(command: str) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    "script",
    [
        r'''test -n "${1#\{}"; echo "$2"; : "}"''',
        r'''test -n "${1:-"{"}"; echo "$2"; : "}"''',
        r"""test -n ${1#'{'}; echo "$2"; : '}'""",
    ],
)
def test_quoted_brace_in_modifier_keeps_later_command(script: str) -> None:
    """A quoted or escaped `{` must not end the modifier at a later `}`.

    Pinned on the rewritten script: the later `echo "$2"` has to survive with
    the secret in it, whatever else refuses the full command.
    """
    (rewritten,) = positional_scripts(
        "sh", ["-c", script, "_", "x", "$API_KEY"], _shell_options
    )
    assert 'echo "${API_KEY}"' in rewritten
