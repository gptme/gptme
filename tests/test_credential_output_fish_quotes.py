"""fish single-quote escapes: shlex and fish disagree on where a string ends."""

import shlex

import pytest

from gptme.hooks._credential_output import credential_output_reason


@pytest.mark.parametrize(
    "source",
    [
        # fish keeps reading after `\'` inside single quotes; shlex ends the
        # string there and reads a different command (the reviewer's exact inputs).
        "set n fish_trace; export 'x\\'=' $n=1 \\'; true $API_KEY",
        "function f -d 'x\\';' -a fish_trace -d \\'; true $API_KEY; end; f 1",
        "echo 1 | read 'x\\'' fish_trace \\'; true $API_KEY",
        # fish 3.4+ runs `$(...)` inside double quotes in the same process.
        "set n fish_trace; echo \"$(export 'x\\'=' $n=1 \\')\"; true $API_KEY",
        # A literal apostrophe before the substitution must not hide it.
        "set n fish_trace; echo \"it's $(export 'x\\'=' $n=1 \\')\"; true $API_KEY",
    ],
)
def test_fish_escaped_quote_inside_single_quotes_is_refused(source: str) -> None:
    assert credential_output_reason(f"fish -c {shlex.quote(source)}") is not None


@pytest.mark.parametrize(
    "source",
    [
        # An escaped quote outside any string, or a bash-style '\'' join, never
        # sits inside a fish single-quoted string.
        "echo it\\'s",
        "echo 'it'\\''s'",
        "set -l x 'a' 'b'; echo $x",
    ],
)
def test_fish_escaped_quote_outside_single_quotes_is_allowed(source: str) -> None:
    assert credential_output_reason(f"fish -c {shlex.quote(source)}") is None


@pytest.mark.parametrize(
    "source",
    [
        # fish drops a backslash-newline inside a word, so these name
        # fish_trace; shlex keeps the newline in the name (ai-review 836a3f31ecc7).
        "setenv fish_\\\ntrace 1; true $API_KEY",
        "setenv \\\nfish_trace 1; true $API_KEY",
        "export fish_\\\ntrace 1; true $API_KEY",
        "set -gx fish_\\\ntrace 1; true $API_KEY",
        "echo 1 | read fish_\\\ntrace; true $API_KEY",
    ],
)
def test_fish_line_continuation_inside_a_name_is_refused(source: str) -> None:
    assert credential_output_reason(f"fish -c {shlex.quote(source)}") is not None
