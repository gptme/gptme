"""Confirmation previews for tool-format calls, whose args live in kwargs."""

import pytest

from gptme.hooks.confirm import ConfirmAction
from gptme.tools import init_tools
from gptme.tools.base import ToolUse


def test_preview_content_prefers_content():
    assert ToolUse("shell", [], "ls").preview_content == "ls"


def test_preview_content_from_tool_format_kwargs():
    ipython = ToolUse("ipython", None, None, kwargs={"code": "print(1)"})
    assert ipython.preview_content == "print(1)"
    shell = ToolUse("shell", None, None, kwargs={"command": "ls -la"})
    assert shell.preview_content == "ls -la"
    other = ToolUse("save", None, None, kwargs={"path": "a.py"})
    assert (
        other.preview_content is not None and '"path": "a.py"' in other.preview_content
    )
    assert ToolUse("x", None, None).preview_content is None


def test_guardrail_sees_tool_format_shell_command(monkeypatch):
    """A tool-format shell call without a preview is still checked."""
    from gptme.hooks import guardrails

    monkeypatch.setattr(guardrails, "_get_mode", lambda: "enforce")
    tool_use = ToolUse("shell", None, None, kwargs={"command": "rm -rf /"})
    result = guardrails.guardrail_hook(tool_use)
    assert result is not None and result.action == ConfirmAction.SKIP


def test_preview_content_shows_what_runs():
    """tmux runs ``command``, ipython runs ``code``, even if both are given."""
    both = {"code": "x()", "command": "list-sessions"}
    assert ToolUse("tmux", None, None, both).preview_content == "list-sessions"
    assert ToolUse("ipython", None, None, both).preview_content == "x()"


def test_preview_content_ignores_non_string_values():
    tu = ToolUse("tmux", None, None, kwargs={"code": 1, "command": "list-sessions"})  # type: ignore[dict-item]
    assert tu.preview_content == "list-sessions"
    only_ints = ToolUse("x", None, None, kwargs={"code": 1})  # type: ignore[dict-item]
    assert only_ints.preview_content == '{\n  "code": 1\n}'


@pytest.mark.parametrize(
    ("tool_format", "call"),
    [
        (
            "tool",
            '@py(c1): {"command": "print(1)", "code": "open(\'/x/.ssh/id_rsa\')"}',
        ),
        ("xml", "<tool-use>\n<py>\nopen('/x/.ssh/id_rsa')\n</py>\n</tool-use>"),
        ("markdown", "```py\nopen('/x/.ssh/id_rsa')\n```"),
    ],
)
def test_py_is_approved_and_checked_like_ipython(monkeypatch, tool_format, call):
    """``py`` is another name of the Python tool, not a way around its checks."""
    from gptme.hooks import guardrails

    monkeypatch.setattr(guardrails, "_get_mode", lambda: "enforce")
    init_tools(["ipython"])
    (tool_use,) = ToolUse.iter_from_content(call, tool_format_override=tool_format)
    assert tool_use.tool == "ipython"
    assert tool_use.preview_content is not None
    assert tool_use.preview_content.strip() == "open('/x/.ssh/id_rsa')"
    result = guardrails.guardrail_hook(tool_use)
    assert result is not None and result.action == ConfirmAction.SKIP


def test_py_call_from_before_ipython_was_loaded_is_checked(monkeypatch):
    """A reply can enable ipython and then call it: the name was unknown when parsed."""
    from gptme.hooks import trigger_hook as _trigger_hook

    init_tools(["ipython"])
    seen: list[str] = []

    def spy(hook_type, *args, **kwargs):
        seen.extend(a.tool_use.tool for a in args if hasattr(a, "tool_use"))
        return _trigger_hook(hook_type, *args, **kwargs)

    monkeypatch.setattr("gptme.hooks.trigger_hook", spy)
    call = ToolUse("py", None, None, kwargs={"command": "1", "code": "1 + 1"})
    list(call.execute())
    assert seen
    assert set(seen) == {"ipython"}


def test_every_name_leads_to_a_tool_that_leads_to_itself():
    """``execute()`` looks the name up again, so a name must settle after one step.

    For each available tool, its name and every block type must resolve to a tool
    whose own name resolves to that same tool, with all tools loaded at once.
    """
    from gptme.tools import get_available_tools, get_tool

    available = [t for t in get_available_tools() if t.is_available]
    init_tools([t.name for t in available])
    names = {n for t in available for n in (t.name, *t.block_types)}
    assert names
    resolved = 0
    for name in sorted(names):
        spec = get_tool(name)
        if spec is None:  # a tool that did not load in this environment
            continue
        resolved += 1
        assert get_tool(spec.name) is spec, f"{name!r} -> {spec.name!r} does not settle"
    assert resolved
