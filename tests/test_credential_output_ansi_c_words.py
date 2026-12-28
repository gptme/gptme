"""ANSI-C ($'...') and locale ($"...") word normalization (#6576)."""

import pytest

from gptme.guards._bash_parse import _parse_bash
from gptme.guards._credential_output import credential_output_reason
from gptme.guards._credential_words import _split_words


@pytest.mark.parametrize(
    "command",
    [
        # Issue #6576 repro: hex-escaped trace assignment and wrapper names.
        "env $'\\x66ish_trace=1' fish -c 'true $API_KEY'",
        "env $'\\x42ASH_XTRACEFD=2' bash -x -c 'true $API_KEY'",
        "$'\\x65nv' fish_trace=1 fish -c 'true $API_KEY'",
        "env $'\\x66ish_trace=1' $'\\x66ish' -c 'true $API_KEY'",
        # Octal, unicode, and NUL-terminated ANSI-C escapes.
        "env $'\\146ish_trace=1' fish -c 'true $API_KEY'",
        "env $'\\u0066ish_trace=1' fish -c 'true $API_KEY'",
        "env $'\\U00000066ish_trace=1' fish -c 'true $API_KEY'",
        "env $'fish_trace=1\\x00ignored' fish -c 'true $API_KEY'",
        "env $'fish_trace=1\\c@ignored' fish -c 'true $API_KEY'",
        # Escaped quotes and env assignment unwrapping.
        "env $'FOO=1' printenv",
        "env $'\\x46OO=1' printenv",
        "env X=$'a\\'b' $'\\x66ish_trace=1' fish -c 'true $API_KEY'",
        # Concatenated / partial ANSI-C and locale segments.
        "env f$'\\x69'sh_trace=1 fish -c 'true $API_KEY'",
        "env $'fish_'$'trace=1' fish -c 'true $API_KEY'",
        "env $'\\x66'$\"ish_trace=1\" fish -c 'true $API_KEY'",
        "$'\\x66ish_'$\"trace=1\" fish -c 'true $API_KEY'",
        # Locale $"..." strings.
        "env $\"fish_trace=1\" fish -c 'true $API_KEY'",
        '$"env" $"BASH_XTRACEFD=2" bash -x -c \'true $API_KEY\'',
        'env $"FOO=1" printenv',
        'env $"fi"$"sh_trace=1" fish -c \'true $API_KEY\'',
        # Hoisted redirects, stdin redirect targets, and here-strings.
        "env 2>/dev/null $'\\x66ish_trace=1' fish -c 'true $API_KEY'",
        "env 2>/dev/null $\"fish_trace=1\" fish -c 'true $API_KEY'",
        # Unsplittable hoisted operands (non-ASCII control escape) must fail closed.
        "env 2>&1 $'fish_trace=1\\cé' fish -c 'true $API_KEY'",
        "env 2>/dev/null $'BASH_XTRACEFD=2\\cé' bash -x -c 'true $API_KEY'",
        "echo env | bash 2>&1 $'foo\\cé'",
        "echo env | bash < $'/dev/std\\x69n'",
        'echo env | bash < $"/dev/stdin"',
        "echo env | bash < $\"/dev/\"$'\\x73tdin'",
        "bash <<< $'\\x65nv'",
        "bash 2>&1 <<< $'\\x65nv'",
        "$'\\x62ash' <<< env",
        # sudo wrapper and assignment/path decoding.
        "$'\\x73udo' FOO=1 env",
        "sudo $'\\x2fusr/bin/a=b/env'",
    ],
)
def test_ansi_c_and_locale_words_are_decoded_and_refused(command: str) -> None:
    assert credential_output_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        # Regular single/double quotes and locale $"..." do not decode \xNN escapes.
        "env '\\x66ish_trace=1' fish -c 'echo ok'",
        "env \"\\x66ish_trace=1\" fish -c 'echo ok'",
        "env $\"\\x66ish_trace=1\" fish -c 'echo ok'",
        # Literal $'...' or $"..." inside double quotes stays literal.
        "echo \"$'\\x66ish_trace=1'\"",
        'env "$\\"fish_trace=1\\"" fish -c \'echo ok\'',
        # Space between $ and "..." is a separate literal `$` argument.
        'echo $ "fish_trace=1"',
        # Data arguments to non-wrappers and harmless commands stay allowed.
        "grep $'\\x66ish_trace=1' config.fish",
        "echo $'\\x66ish_trace=1'",
        'echo $"BASH_XTRACEFD=2"',
        "echo $'\\x68ello\\nworld'",
        "printf '%s\\n' $\"hello\"",
        "env $'\\x46OO=1' echo ok",
        'env $"FOO=1" echo ok',
        # `$'a\'b'` is a non-assignment utility name, so `fish_trace=1` is its arg.
        "env $'a\\'b' $'\\x66ish_trace=1' fish -c 'true $API_KEY'",
        # ANSI-C quote inside double-quoted command substitution must not break split.
        "echo \"$(echo $'\\x22')\" true",
    ],
)
def test_literal_escapes_and_harmless_ansi_c_commands_stay_allowed(
    command: str,
) -> None:
    assert credential_output_reason(command) is None


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("env $'\\x66ish_trace=1' fish", ["env", "fish_trace=1", "fish"]),
        ("env f$'\\x69'sh_trace=1", ["env", "fish_trace=1"]),
        ('env $"foo"$"bar" $ "baz"', ["env", "foobar", "$", "baz"]),
        ('echo \'\\x66\' "\\x66" $"\\x66"', ["echo", "\\x66", "\\x66", "\\x66"]),
        ("env $'' $'a\\x00b'", ["env", "", "a"]),
    ],
)
def test_split_words_normalizes_ansi_c_and_locale_strings(
    command: str, expected: list[str]
) -> None:
    root = _parse_bash(command.encode())
    cmd = root.children[0]
    assert _split_words(cmd) == expected
