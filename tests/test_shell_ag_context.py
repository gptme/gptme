"""ag's optional context arguments must not hide a secret-file operand."""

import pytest

from gptme.tools.shell_validation import is_allowlisted


@pytest.mark.parametrize(
    "option", ["-A", "-B", "-C", "-nA", "--after", "--before", "--context"]
)
@pytest.mark.parametrize("pattern", [".", "KEY"])
def test_ag_optional_context_does_not_consume_pattern(option, pattern):
    assert not is_allowlisted(f"ag {option} {pattern} .env")


@pytest.mark.parametrize("option", ["-A", "-B", "-C"])
def test_ag_short_context_consumes_separate_numeric_value(option):
    assert not is_allowlisted(f"ag {option} 2 . .env")
    assert is_allowlisted(f"ag {option} 2 .env notes.txt")


@pytest.mark.parametrize("option", ["--after", "--before", "--context"])
def test_ag_long_context_never_consumes_separate_value(option):
    # Unlike -C 2, --context 2 searches for the pattern '2'.
    assert not is_allowlisted(f"ag {option} 2 .env")
    assert is_allowlisted(f"ag {option} .env notes.txt")


@pytest.mark.parametrize(
    "option", ["-A2", "-B2", "-C2", "--after=2", "--before=2", "--context=2"]
)
def test_ag_attached_context_keeps_pattern_and_path_distinct(option):
    assert not is_allowlisted(f"ag {option} . .env")
    assert is_allowlisted(f"ag {option} .env notes.txt")
