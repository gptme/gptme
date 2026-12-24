"""NUL-truncated ANSI-C names, compound stdin consumers, and related cases."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "command",
    [
        # gptme/gptme#6556: Bash ends $'...' at the first NUL, so this runs bash.
        "$'bash\\0\\'' <<'EOF'\nprintenv\nEOF\n",
        # A compound consumer still reads the piped feed or the heredoc.
        "echo env | { bash; } <<EOF\n$(cat)\nEOF\n",
        "{ bash; } <<EOF\nenv\nEOF\n",
        # Greptile P1: `\c@` is also NUL, so the checker must not keep `tail`.
        "$'bash\\c@tail' <<'EOF'\nprintenv\nEOF\n",
    ],
)
def test_nul_ansi_c_names_and_compound_consumers_are_refused(command):
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # Text after the NUL is dropped, so the name is echo, not a shell.
        "$'echo\\0bash' hi <<'EOF'\nprintenv\nEOF\n",
        "{ cat; } <<EOF\nenv\nEOF\n",
        "{ echo hi; } <<EOF\nx\nEOF\n",
        # Greptile P2: the inner redirect replaces the group's heredoc.
        "{ bash < /dev/null; } <<'EOF'\nenv\nEOF\n",
        # Greptile P2: a lone-surrogate data argument must not raise.
        "printf '%s' $'\\uD800'",
    ],
)
def test_nul_ansi_c_names_and_compound_consumers_stay_allowed(command):
    assert credential_output_reason(command) is None


def test_ansi_c_control_escape_nul_shell_name_is_refused():
    """Bash $'bash\\c@tail' runs bash; the name must truncate at that NUL."""
    assert credential_output_reason("$'bash\\c@tail' <<'EOF'\nprintenv\nEOF\n")


def test_redirected_group_member_does_not_consume_outer_heredoc():
    """`bash < /dev/null` inside a group does not run the outer heredoc."""
    assert credential_output_reason("{ bash < /dev/null; } <<'EOF'\nenv\nEOF\n") is None


def test_ansi_c_lone_surrogate_data_argument_is_allowed():
    """printf of an ANSI-C lone-surrogate escape must not raise."""
    assert credential_output_reason("printf '%s' $'\\uD800'") is None
