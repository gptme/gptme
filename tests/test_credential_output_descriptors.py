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


# Bash cuts a `$'..'` word at the first NUL, so `$'/dev/stdin\x00'` is
# `/dev/stdin`. The trailing `$'\''` forces the decode path.
@pytest.mark.parametrize(
    "nul",
    ["\\x00", "\\0", "\\000", "\\u0000", "\\U00000000", "\\c@"],
)
def test_ansi_c_nul_still_reads_the_stdin_path(nul):
    command = f"echo env | bash $'/dev/stdin{nul}ignored' $'\\''"
    assert credential_output_reason(command) is not None


def test_ansi_c_control_escape_decodes_as_bash_does():
    from gptme.hooks._credential_words import _decode_ansi_c

    assert _decode_ansi_c(r"a\cAb\ca\c?") == "a\x01b\x01\x7f"
    assert _decode_ansi_c(r"/dev/stdin\c@junk") == "/dev/stdin"


def test_ansi_c_control_escape_consumes_an_escaped_backslash():
    from gptme.hooks._credential_words import _decode_ansi_c

    # Bash reads `\c\\` as one 0x1c byte; the second backslash is not an escape.
    assert _decode_ansi_c(r"a\c\\b") == "a\x1cb"


@pytest.mark.parametrize("ch", ["À", "à", "Ā", "Ѐ", "é"])
def test_ansi_c_control_escape_before_non_ascii_does_not_hide_a_command(ch):
    # Bash masks only the first UTF-8 byte (`\\cÀ` is 03 80), so the script is
    # not empty and `env` runs. Masking the code point would fake a NUL.
    command = f"bash -c $'\\c{ch};env' $'\\''"
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize("tail", ["0;env", "x00;env"])
def test_ansi_c_escaped_backslash_after_control_does_not_hide_a_command(tail):
    # Bash makes the script 0x1c + tail, so `env` runs. A decoder that reads the
    # second backslash as an escape turns `\0`/`\x00` into NUL and truncates it.
    command = "bash -c $'\\c\\\\" + tail + "' $'\\''"
    assert credential_output_reason(command) is not None
