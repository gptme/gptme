"""How the gh tool reads its arguments, from a parsed block and from a direct call."""

import shutil
from unittest.mock import patch

import pytest

from gptme.tools import ToolUse, init_tools
from gptme.tools.gh import execute_gh

pytestmark = pytest.mark.skipif(shutil.which("gh") is None, reason="needs gh CLI")


@pytest.mark.parametrize(
    ("text", "tool_format", "expected"),
    [
        (
            '```gh issue comment 5 --repo o/r --body "Fixed it"\n```',
            "markdown",
            ["issue", "comment", "5", "--repo", "o/r", "--body", "Fixed it"],
        ),
        (
            "```gh api repos/o/r/pulls --jq '.[].title'\n```",
            "markdown",
            ["api", "repos/o/r/pulls", "--jq", ".[].title"],
        ),
        (
            '<tool-use>\n<gh args="api repos/o/r/pulls">\n</gh>\n</tool-use>',
            "xml",
            ["api", "repos/o/r/pulls"],
        ),
    ],
)
def test_arguments_are_read_like_a_shell_command(text, tool_format, expected):
    init_tools(["gh"])
    [use] = ToolUse.iter_from_content(text, tool_format)
    with patch("gptme.tools.gh._passthrough_gh", return_value=iter(())) as run:
        list(use.execute())
    assert run.call_args.args[0] == expected


@pytest.mark.parametrize(
    "args",
    [
        ["issue", "comment", "5", "--body", 'say "hi" twice'],
        ["issue", "comment", "5", "--body", "don't"],
        ["api", "repos/o/r/pulls", "--jq", '.[]."foo-bar"'],
    ],
)
@pytest.mark.parametrize("as_tool_use", [False, True])
def test_arguments_that_are_already_split_stay_as_they_are(args, as_tool_use):
    init_tools(["gh"])
    with patch("gptme.tools.gh._passthrough_gh", return_value=iter(())) as run:
        if as_tool_use:
            list(ToolUse("gh", args, None).execute())
        else:
            list(execute_gh(None, args, None))
    assert run.call_args.args[0] == args


@pytest.mark.parametrize(
    ("text", "tool_format"),
    [
        ('```gh issue close 5 --comment "Fixed\n```', "markdown"),
        (
            '<tool-use>\n<gh args="issue close 5 --comment \'Fixed">\n</gh>\n</tool-use>',
            "xml",
        ),
    ],
)
def test_an_unclosed_quote_in_the_arguments_is_reported(text, tool_format):
    init_tools(["gh"])
    [use] = ToolUse.iter_from_content(text, tool_format)
    with patch("gptme.tools.gh._passthrough_gh") as run:
        msgs = list(use.execute())
    assert any("Error parsing command" in msg.content for msg in msgs)
    run.assert_not_called()
