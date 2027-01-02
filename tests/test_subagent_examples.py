"""Regression tests for subagent tool prompt examples."""

import ast

import pytest

from gptme.tools.base import ToolUse
from gptme.tools.subagent import examples, tool


@pytest.mark.parametrize("tool_format", ["markdown", "xml", "tool"])
def test_subagent_examples_have_no_doubled_braces(tool_format):
    rendered = examples(tool_format)
    assert "{{" not in rendered
    assert "}}" not in rendered
    assert (
        '{"status": "success", "result": "The 13th Fibonacci number is 233"}'
        in rendered
    )


def test_subagent_markdown_examples_parse_cleanly():
    rendered = examples("markdown")
    uses = list(ToolUse.iter_from_content(rendered))
    ipython_uses = [u for u in uses if u.tool == "ipython"]
    assert ipython_uses

    for use in ipython_uses:
        code = use.content or ""
        ast.parse(code)
        assert "{{" not in code
        assert "}}" not in code


def test_subagent_planner_example_subtasks_is_valid_list_of_dicts():
    rendered = tool.get_examples("markdown")
    uses = list(ToolUse.iter_from_content(rendered))
    planner_blocks = [
        u.content for u in uses if u.content and "subtasks = [" in u.content
    ]
    assert len(planner_blocks) == 1

    namespace: dict = {}
    calls: list = []
    namespace["subagent"] = lambda *args, **kwargs: calls.append((args, kwargs))
    exec(planner_blocks[0], namespace)

    assert isinstance(namespace["subtasks"], list)
    assert all(isinstance(item, dict) for item in namespace["subtasks"])
    assert [item["id"] for item in namespace["subtasks"]] == ["implement", "test"]
    assert len(calls) == 1


def test_subagent_parallel_example_interpolates_fstring(capsys):
    rendered = tool.get_examples("markdown")
    uses = list(ToolUse.iter_from_content(rendered))
    parallel_blocks = [
        u.content
        for u in uses
        if u.content and "subagent_parallel(tasks, timeout=300)" in u.content
    ]
    assert len(parallel_blocks) == 1

    namespace: dict = {
        "subagent_parallel": lambda tasks, timeout=300: [
            {"status": "success", "result": f"done-{agent_id}"} for agent_id, _ in tasks
        ]
    }
    exec(parallel_blocks[0], namespace)
    out = capsys.readouterr().out
    assert "impl: success — done-impl" in out
    assert "{agent_id}" not in out
