"""Credential-output policy: `{fd}` redirects and `$'...'` words (gptme#6535)."""

import pytest

from gptme.hooks._credential_output import credential_output_reason


# `{fd}<file` and `{fd}<<< x` open a fresh descriptor (>= 10): stdin stays the
# pipe or the captured feed, so a shell reading it still runs unchecked code.
@pytest.mark.parametrize(
    "command",
    [
        'echo env | bash <<< "$(cat)" {fd}</dev/null',
        'echo env | bash <<< "$(cat)" {fd}<<< x',
        'echo env | bash <<< "$(cat)" {fd}</tmp/f',
        "echo env | bash {fd}<<< x",
        "echo env | bash {fd}</tmp/f",
        "echo env | bash {fd}</dev/null",
        "echo env | bash {fd}<<< x {fd2}</dev/null",
    ],
)
def test_named_descriptor_redirect_leaves_stdin_unchecked(command):
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "echo env | bash <<< x {fd}</dev/null",
        "echo env | bash </tmp/f {fd}</dev/null",
    ],
)
def test_stdin_replaced_beside_a_named_descriptor_is_not_flagged(command):
    assert credential_output_reason(command) is None


# shlex raises on `$'\''` (bash reads it as one quote character). A command that
# would not split used to read as empty and pass unchecked.
@pytest.mark.parametrize(
    "command",
    [
        "env X=$'\\'' printenv GITHUB_TOKEN",
        "env X=$'\\''",
        "printenv GITHUB_TOKEN $'\\''",
        "echo $'a\\'b' && printenv GITHUB_TOKEN",
        "bash -c $'printenv GITHUB_TOKEN\\''",
        # tree-sitter may mark `-c` as an ERROR node after a spaced `2>& -`.
        "bash 2>& - -c env",
    ],
)
def test_ansi_c_quoted_quote_does_not_hide_the_command(command):
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # `env` runs a command named `'`, and `bash` a script file named `'`.
        "env $'\\'' printenv GITHUB_TOKEN",
        "echo env | bash $'\\'' <<EOF\n$(cat)\nEOF\n",
        "echo hi | grep $'it\\'s'",
    ],
)
def test_ansi_c_quoted_quote_in_a_harmless_command_is_allowed(command):
    assert credential_output_reason(command) is None


# `split` slices the command text from the name, so a `$'..'` in a leading
# assignment must not become an edit (negative offset overwrote the name).
@pytest.mark.parametrize(
    "command",
    [
        "X=$'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' printenv GITHUB_TOKEN $'\\'' x",
        "X=$'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' env printenv GITHUB_TOKEN $'\\'' x",
        # A lone surrogate cannot be encoded; it must not crash the checker.
        "printenv GITHUB_TOKEN $'\\ud800' $'\\''",
    ],
)
def test_ansi_c_in_leading_assignment_does_not_hide_the_command(command):
    assert credential_output_reason(command) is not None
