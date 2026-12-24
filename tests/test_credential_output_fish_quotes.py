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


@pytest.mark.parametrize(
    "source",
    [
        # gptme/gptme#6562: an empty export name and a dash-led setenv name.
        "export =-x; true $API_KEY",
        "setenv -S API_KEY",
        # A paren in an earlier argument's value must not hide a computed name
        # (ai-review 044574b4bcbf).
        "export A=(echo 1) (echo fish_trace)=1; true $API_KEY",
        "export A=$(echo 1) (echo fish_trace)=1; true $API_KEY",
        "export A='(' (echo fish_trace)=1; true $API_KEY",
        "export PATH=(echo /opt/bin) (echo fish_trace)=1; true $API_KEY",
    ],
)
def test_fish_export_setenv_followup_shapes_are_refused(source: str) -> None:
    assert credential_output_reason(f"fish -c {shlex.quote(source)}") is not None


@pytest.mark.parametrize(
    "source",
    [
        "export PATH=(echo /opt/bin)",
        "export A=(echo 1) B=2",
        "export FOO=1\necho (date)",
        "setenv FOO bar",
    ],
)
def test_fish_export_setenv_plain_values_stay_allowed(source: str) -> None:
    assert credential_output_reason(f"fish -c {shlex.quote(source)}") is None


def test_fish_function_header_scan_is_not_quadratic() -> None:
    # ai-review 75420aaddba1: slicing source[i:] at every word copied the rest
    # of the script each time. The end-to-end guard pays other costs (shlex),
    # so time the header walk itself.
    import time

    from gptme.hooks._credential_shells import _fish_function_headers

    source = "echo word; " * 160_000
    start = time.monotonic()
    assert _fish_function_headers(source) == []
    assert time.monotonic() - start < 2


@pytest.mark.parametrize(
    ("source", "computed"),
    [
        ("export (echo fish_trace)=1", True),
        ("export fish_(echo trace)=1", True),
        ("export A=(echo 1) (echo fish_trace)=1", True),
        ("export A='(' (echo fish_trace)=1", True),
        ("export A=(dirname (which python)) (echo fish_trace)=1", True),
        # ai-review: a nested substitution inside a value is not a name.
        ("export PATH=(dirname (which python))", False),
        ("export ROOT=(dirname (status filename)) B=1", False),
        ("export FOO=1\necho (date)", False),
        ("export FOO=1 && echo (date)", False),
        # An `export` inside a substitution is its own command.
        ("export A=(export (echo fish_trace)=1)", True),
        ('export A=(echo "export (x)=1")', True),
        ("export A=(export B=(x)) C=(y)", False),
    ],
)
def test_fish_export_computed_name_scan_tracks_value_parentheses(
    source: str, computed: bool
) -> None:
    from gptme.hooks._credential_shells import _fish_export_names_computed

    assert _fish_export_names_computed(source) is computed


def test_fish_export_scan_is_not_quadratic_over_repeated_export_words() -> None:
    # ai-review: every `export` word restarted a walk to the end of the command.
    import time

    from gptme.hooks._credential_shells import _fish_export_names_computed

    start = time.monotonic()
    assert _fish_export_names_computed("export a " * 20_000) is False
    assert time.monotonic() - start < 2


@pytest.mark.parametrize(
    "unit",
    [
        "export A=(x) ",  # greptile/ai-review: every pass sets nested
        "export A=(export B=(x)) ",
        'export A=("export B=(x)") ',
    ],
)
def test_fish_export_scan_is_not_quadratic_with_parenthesized_values(
    unit: str,
) -> None:
    import time

    from gptme.hooks._credential_shells import _fish_export_names_computed

    start = time.monotonic()
    # The nested shapes may fail closed; they must still return quickly.
    _fish_export_names_computed(unit * 20_000)
    assert time.monotonic() - start < 2
