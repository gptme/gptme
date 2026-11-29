"""Tests for wrapping top-level OR in gh issue/pr list --search queries."""

from unittest.mock import MagicMock, patch

import pytest

from gptme.tools.gh import execute_gh


@pytest.mark.parametrize(
    ("args", "expected_cmd"),
    [
        (
            ["issue", "list", "--search", "elicit OR codecov", "--state", "all"],
            [
                "gh",
                "issue",
                "list",
                "--search",
                "(elicit OR codecov)",
                "--state",
                "all",
            ],
        ),
        (
            ["pr", "list", "-S", "foo OR bar"],
            ["gh", "pr", "list", "-S", "(foo OR bar)"],
        ),
        (
            ["issue", "list", "--search=a OR b"],
            ["gh", "issue", "list", "--search=(a OR b)"],
        ),
        (
            ["pr", "list", "-Sa OR b"],
            ["gh", "pr", "list", "-S(a OR b)"],
        ),
        (
            ["issue", "-R", "o/r", "list", "--search", "(a) OR (b)"],
            ["gh", "issue", "-R", "o/r", "list", "--search", "((a) OR (b))"],
        ),
        (
            ["pr", "list", "-S=a OR b"],
            ["gh", "pr", "list", "-S=(a OR b)"],
        ),
        (
            ["issue", "list", "--search", '"a\\"b" OR c'],
            ["gh", "issue", "list", "--search", '("a\\"b" OR c)'],
        ),
    ],
)
@patch("gptme.tools.gh.subprocess.run")
def test_list_search_wraps_top_level_or_to_preserve_repo_scope(
    mock_run, args, expected_cmd
):
    """Top-level OR in --search must be parenthesized so repo:X binds over both sides."""
    mock_run.return_value = MagicMock(stdout="[]", stderr="", returncode=0)
    list(execute_gh(None, args, None))
    mock_run.assert_called_once()
    assert mock_run.call_args.args[0] == expected_cmd


@patch("gptme.tools.gh.subprocess.run")
def test_list_search_code_form_wraps_top_level_or(mock_run):
    """Code-string invocation also wraps top-level OR in --search."""
    mock_run.return_value = MagicMock(stdout="[]", stderr="", returncode=0)
    list(execute_gh('gh issue list --search "elicit OR codecov"', None, None))
    mock_run.assert_called_once()
    assert mock_run.call_args.args[0] == [
        "gh",
        "issue",
        "list",
        "--search",
        "(elicit OR codecov)",
    ]


@pytest.mark.parametrize(
    "args",
    [
        ["issue", "list", "--search", "(elicit OR codecov)"],
        ["issue", "list", "--search", '"elicit OR codecov"'],
        ["issue", "list", "--search", "elicit or codecov"],
        ["issue", "list", "--search", "DOOR OR_FLAG"],
        ["pr", "list", "--search", "label:bug is:open"],
        ["search", "issues", "--match", "title", "elicit OR codecov"],
        ["issue", "list", "--", "--search", "elicit OR codecov"],
        ["issue", "list", "--json", "number", "--template", "-Sa OR b"],
        ["pr", "list", "-q", "-Sa OR b", "-t", "--search=a OR b"],
    ],
)
@patch("gptme.tools.gh.subprocess.run")
def test_list_search_leaves_non_escaping_queries_untouched(mock_run, args):
    """Grouped, quoted, lowercase, or unrelated commands keep exact arguments."""
    mock_run.return_value = MagicMock(stdout="[]", stderr="", returncode=0)
    list(execute_gh(None, args, None))
    mock_run.assert_called_once()
    assert mock_run.call_args.args[0] == ["gh", *args]
