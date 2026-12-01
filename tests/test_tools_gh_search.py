"""Test GitHub CLI search query handling."""

import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from gptme.tools import ToolUse
from gptme.tools.gh import execute_gh, tool


@patch("gptme.tools.gh.subprocess.run")
def test_list_search_keeps_or_in_repo(mock_run: MagicMock) -> None:
    command = 'issue list --search "elicit OR codecov" --state all --json url'
    transcript = "@gh(call-list): " + json.dumps({"command": command})
    (call,) = ToolUse.iter_from_content(transcript, tool_format_override="tool")
    mock_run.return_value = subprocess.CompletedProcess([], 0, stdout="[]", stderr="")

    with patch("gptme.tools.get_tool", return_value=tool):
        (result,) = call.execute()

    assert mock_run.call_args.args[0] == [
        "gh",
        "issue",
        "list",
        "--search",
        "( elicit OR codecov )",
        "--state",
        "all",
        "--json",
        "url",
    ]
    assert result.content == "[]"
    assert result.call_id == "call-list"


@pytest.mark.parametrize(
    ("code", "argv"),
    [
        (
            'gh -R o/r pr ls -S="is:closed OR label:bug" --limit 5',
            [
                "-R",
                "o/r",
                "pr",
                "ls",
                "-S=( is:closed OR label:bug )",
                "--limit",
                "5",
            ],
        ),
        (
            'gh pr list -S"label:bug OR label:help"',
            ["pr", "list", "-S( label:bug OR label:help )"],
        ),
        (
            'gh issue --repo=o/r list --search="(a OR b) OR c"',
            ["issue", "--repo=o/r", "list", "--search=( (a OR b) OR c )"],
        ),
        (
            "gh pr list --search ' label:\"x OR y\"  AND (a OR b) '",
            ["pr", "list", "--search", ' label:"x OR y"  AND (a OR b) '],
        ),
        (
            'gh issue list --search "error in:title"',
            ["issue", "list", "--search", "error in:title"],
        ),
        (
            'gh issue list --template "--search=a OR b" --json title',
            ["issue", "list", "--template", "--search=a OR b", "--json", "title"],
        ),
        (
            'gh search issues "a OR b" --repo o/r',
            ["search", "issues", "a OR b", "--repo", "o/r"],
        ),
    ],
)
@patch("gptme.tools.gh.subprocess.run")
def test_list_search_body_passthrough(
    mock_run: MagicMock, code: str, argv: list[str]
) -> None:
    mock_run.return_value = subprocess.CompletedProcess([], 0, stdout="ok", stderr="")
    (result,) = execute_gh(code, [], None)

    assert mock_run.call_args.args[0] == ["gh", *argv]
    assert result.content == "ok"
