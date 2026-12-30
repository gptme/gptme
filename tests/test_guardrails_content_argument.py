"""A command in ``content`` counts where the tool runs it, not where it is data.

The examples are shared with the previews (gptme/gptme#7862), which show both
kinds of call the same way.
"""

import json
from pathlib import Path

import pytest

from gptme.hooks.guardrails import _tool_block_reason
from gptme.tools.base import ToolUse
from gptme.tools.watch import _command_from_watch_content

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "tool_content_previews.json").read_text(
        encoding="utf-8"
    )
)["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_guard_reads_content_by_what_the_tool_does_with_it(case):
    tool_use = ToolUse(case["tool"], None, None, case["kwargs"])
    # every command in the examples reads a secret file
    assert bool(_tool_block_reason(tool_use, None, None)) == bool(case["runs"])
    if case["tool"] == "watch":
        content = case["kwargs"]["content"]
        assert _command_from_watch_content(content) == case["runs"]
