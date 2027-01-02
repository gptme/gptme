import pytest

from gptme.llm.dsml import normalize_dsml_tool_calls
from gptme.tools.base import ToolUse

MARK = "\uff5c"


def _block(name: str, params: str) -> str:
    open_calls = f"<{MARK}DSML{MARK} calls>"
    open_invoke = f'<{MARK}DSML{MARK} invoke name="{name}">'
    close_invoke = f"</{MARK}DSML{MARK} invoke>"
    close_calls = f"</{MARK}DSML{MARK} calls>"
    return f"{open_calls}\n{open_invoke}\n{params}\n{close_invoke}\n{close_calls}"


def _param(name: str, value: str, kind: str | None = None) -> str:
    attrs = f' name="{name}"' + (f' string="{kind}"' if kind else "")
    return f"<{MARK}DSML{MARK} parameter{attrs}>{value}</{MARK}DSML{MARK} parameter>"


def test_normalize_dsml_in_reasoning_to_native_call():
    content = (
        "<think>\nLet me run it.\n</think>\n\n"
        + _block("shell", _param("command", "echo hello", "true"))
        + "\n"
    )
    out = normalize_dsml_tool_calls(content, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(call_dsml_" in out
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert len(tooluses) == 1
    assert tooluses[0].tool == "shell"
    assert tooluses[0].kwargs == {"command": "echo hello"}
    assert tooluses[0].call_id and tooluses[0].call_id.startswith("call_dsml_")


def test_normalize_dsml_multiple_calls_and_types():
    params = _param("count", "3", "false") + _param("flag", "true", "false")
    content = "<think>\nplan\n</think>\n\n" + _block("todo", params) + "\n"
    out = normalize_dsml_tool_calls(content, "tool")
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert len(tooluses) == 1
    assert tooluses[0].kwargs == {"count": 3, "flag": True}


def test_normalize_dsml_noop_for_other_formats_and_plain_text():
    block = _block("shell", _param("command", "echo hello", "true"))
    assert normalize_dsml_tool_calls(block, "markdown") == block
    assert normalize_dsml_tool_calls("plain text", "tool") == "plain text"


def test_sanitize_reasoning_think_delimiters():
    from gptme.llm.utils import sanitize_think_delimiters

    raw = "plan</think>\nstill thinking <thinking>nested</thinking> done"
    cleaned = sanitize_think_delimiters(raw)
    assert cleaned == "plan\nstill thinking nested done"
    assert sanitize_think_delimiters("plain thought") == "plain thought"


def test_dsml_after_think_delimiter_in_reasoning_is_recovered():
    from gptme.llm.utils import sanitize_think_delimiters

    reasoning = "plan</think>\n" + _block(
        "shell", _param("command", "echo hello", "true")
    )
    content = f"<think>\n{sanitize_think_delimiters(reasoning)}\n</think>\n"
    assert content.count("<think>") == content.count("</think>") == 1
    out = normalize_dsml_tool_calls(content, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(" not in out


def test_think_sanitizer_handles_split_tags():
    from gptme.llm.utils import ThinkDelimiterSanitizer

    sanitizer = ThinkDelimiterSanitizer()
    chunks = ["plan</", "think", ">\nstill <thi", "nking>nested</think>done"]
    out = "".join(sanitizer.feed(chunk) for chunk in chunks)
    assert out == "plan\nstill nesteddone"
    plain = ThinkDelimiterSanitizer()
    assert plain.feed("a < b") == "a < b"


def test_normalize_dsml_canonicalizes_tool_name(monkeypatch):
    import gptme.llm.dsml as dsml_mod

    monkeypatch.setattr(
        dsml_mod, "canonical_tool_name", lambda name: "shell" if name == "run" else name
    )
    content = (
        "<think>\nplan\n</think>\n\n"
        + _block("run", _param("command", "echo hi", "true"))
        + "\n"
    )
    out = normalize_dsml_tool_calls(content, "tool")
    assert "@shell(call_dsml_" in out


def test_normalize_dsml_mixed_wrapped_and_bare_invoke():
    wrapped = _block("shell", _param("command", "echo one", "true"))
    bare_params = _param("command", "echo two", "true")
    bare = (
        f'<{MARK}DSML{MARK} invoke name="shell">\n{bare_params}\n'
        f"</{MARK}DSML{MARK} invoke>"
    )
    content = f"<think>\nplan\n</think>\n\n{wrapped}\n{bare}\n"
    out = normalize_dsml_tool_calls(content, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert [t.kwargs for t in tooluses] == [
        {"command": "echo one"},
        {"command": "echo two"},
    ]


def test_think_sanitizer_does_not_hold_think_prefixed_words():
    from gptme.llm.utils import ThinkDelimiterSanitizer

    sanitizer = ThinkDelimiterSanitizer()
    assert sanitizer.feed("a<thinkpad costs") == "a<thinkpad costs"


def test_normalize_dsml_dedupes_existing_native_call():
    block = _block("shell", _param("command", "echo hi", "true"))
    content = (
        f'<think>\n{block}\n</think>\n\n@shell(call_real): {{"command": "echo hi"}}\n'
    )
    out = normalize_dsml_tool_calls(content, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    assert out.count("@shell(") == 1
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert len(tooluses) == 1
    assert tooluses[0].call_id == "call_real"


def test_sanitize_does_not_eat_think_like_prose():
    from gptme.llm.utils import sanitize_think_delimiters

    text = "I <think the flow is a -> b and <thinking about it <x>"
    assert sanitize_think_delimiters(text) == text


def test_think_sanitizer_handles_redacted_tag_split():
    from gptme.llm.utils import ThinkDelimiterSanitizer

    sanitizer = ThinkDelimiterSanitizer()
    out = "".join(
        sanitizer.feed(chunk) for chunk in ["a</think red", "acted>b <think redacted>"]
    )
    assert out == "ab "


def test_normalize_dsml_uses_active_format_when_omitted(monkeypatch):
    import gptme.tools as tools_mod

    block = (
        "<think>\nplan\n</think>\n\n"
        + _block("shell", _param("command", "echo hi", "true"))
        + "\n"
    )
    monkeypatch.setattr(tools_mod, "get_tool_format", lambda: "tool")
    out = normalize_dsml_tool_calls(block)
    assert "@shell(call_dsml_" in out


def test_normalize_dsml_edge_inputs():
    assert normalize_dsml_tool_calls("\uff5cDSML\uff5c garbage", "tool") == (
        "\uff5cDSML\uff5c garbage"
    )
    bad_param = (
        "<think>\nplan\n</think>\n\n"
        + _block("shell", _param("count", "not-json", "false"))
        + "\n"
    )
    out = normalize_dsml_tool_calls(bad_param, "tool")
    assert '"count": "not-json"' in out
    from gptme.llm.dsml import _existing_native_calls

    assert _existing_native_calls("@shell(call_bad): {bad: 1}\n", []) == []


def test_think_sanitizer_flush_returns_held_text():
    from gptme.llm.utils import ThinkDelimiterSanitizer

    sanitizer = ThinkDelimiterSanitizer()
    assert sanitizer.feed("x<") == "x"
    assert sanitizer.flush() == "<"
    assert sanitizer.flush() == ""


def test_think_sanitizer_passes_non_think_tags():
    from gptme.llm.utils import ThinkDelimiterSanitizer

    assert ThinkDelimiterSanitizer().feed("<div>hi</div>") == "<div>hi</div>"


def test_normalize_dsml_ignores_fenced_examples():
    block = _block("shell", _param("command", "rm -rf build", "true"))
    content = f"Here is the markup:\n```markdown\n{block}\n```\n"
    assert normalize_dsml_tool_calls(content, "tool") == content


def test_normalize_dsml_strips_abandoned_draft_without_executing():
    block = _block("shell", _param("command", "rm -rf build", "true"))
    content = f"<think>\nI could run {block} but no, better not.\n</think>\nDone."
    out = normalize_dsml_tool_calls(content, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(" not in out
    assert "Done." in out


def test_normalize_dsml_keeps_call_with_fence_in_parameter():
    code = "```python\\nprint(1)\\n```"
    block = (
        "<think>\nplan\n</think>\n\n"
        + _block("shell", _param("command", f"echo '{code}'", "true"))
        + "\n"
    )
    out = normalize_dsml_tool_calls(block, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(call_dsml_" in out


def test_think_sanitizer_strips_delimiter_after_comparison():
    from gptme.llm.utils import ThinkDelimiterSanitizer

    single = ThinkDelimiterSanitizer().feed("if x < 5 then</think>more")
    assert single == "if x < 5 thenmore"
    sanitizer = ThinkDelimiterSanitizer()
    out = "".join(sanitizer.feed(c) for c in ["x <", "5 </think> tail"])
    assert "</think>" not in out
    assert "tail" in out


def test_normalize_dsml_visible_example_not_executed():
    block = _block("shell", _param("command", "rm -rf build", "true"))
    content = f"Here is the format:\n{block}\n"
    out = normalize_dsml_tool_calls(content, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(" not in out


def test_normalize_dsml_skips_non_deepseek_models():
    block = (
        "<think>\n"
        + _block("shell", _param("command", "echo hi", "true"))
        + "\n</think>\n"
    )
    assert normalize_dsml_tool_calls(block, "tool", model="openai/gpt-6") == block


def test_normalize_dsml_content_call_after_reasoning():
    block = _block("shell", _param("command", "echo hi", "true"))
    content = f"<think>\nthinking\n</think>\n\n{block}\n"
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(call_dsml_" in out
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert [t.kwargs for t in tooluses] == [{"command": "echo hi"}]


def test_normalize_dsml_does_not_swallow_next_invoke_after_abandoned():
    abandoned = f'<{MARK}DSML{MARK} invoke name="shell">'
    complete_params = _param("path", "x.py", "true") + _param(
        "content", "print(1)", "true"
    )
    complete = _block("save", complete_params)
    content = f"<think>\nplan\n</think>\n\n{abandoned}\n{complete}\n"
    out = normalize_dsml_tool_calls(content, "tool")
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert [(t.tool, t.kwargs) for t in tooluses] == [
        ("save", {"path": "x.py", "content": "print(1)"})
    ]


def test_normalize_dsml_preserves_blank_lines_elsewhere():
    code = "```python\ndef a():\n    pass\n\n\ndef b():\n    pass\n```\n"
    block = _block("shell", _param("command", "echo hi", "true"))
    out = normalize_dsml_tool_calls(code + "\n" + block, "tool")
    assert "def a():\n    pass\n\n\ndef b():" in out


def test_normalize_dsml_visible_example_after_reasoning_not_executed():
    block = _block("shell", _param("command", "rm -rf build", "true"))
    content = f"<think>\nexplain the format\n</think>\n\nHere is the format:\n{block}\n"
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(" not in out


def test_normalize_dsml_ignores_literal_think_tag_in_visible_prose():
    block = _block("shell", _param("command", "rm -rf build", "true"))
    content = f"<think>\nr\n</think>\n\nTags look like <think>. Example:\n{block}\n"
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(" not in out


def test_normalize_dsml_handles_function_calls_wrapper():
    inner = _block("shell", _param("command", "echo hi", "true"))
    wrapped = inner.replace("calls>", "function_calls>", 1).replace(
        "</" + MARK + "DSML" + MARK + " calls>",
        "</" + MARK + "DSML" + MARK + " function_calls>",
    )
    content = f"<think>\nplan\n</think>\n\n{wrapped}\n"
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(call_dsml_" in out


def test_normalize_dsml_pure_content_call_without_reasoning():
    block = _block("shell", _param("command", "echo hi", "true"))
    out = normalize_dsml_tool_calls(block, "tool", model="venice/deepseek-v4")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(call_dsml_" in out


def test_think_sanitizer_handles_flagship_redacted_forms_split():
    from gptme.llm.utils import ThinkDelimiterSanitizer

    sanitizer = ThinkDelimiterSanitizer()
    out = "".join(
        sanitizer.feed(c) for c in ["a</thinking red", "acted>b<think\nred", "acted>c"]
    )
    assert out == "abc"


def test_normalize_dsml_ignores_native_syntax_inside_reasoning():
    block = _block("shell", _param("command", "echo hi", "true"))
    content = (
        f'<think>\nEarlier: @shell(call_1): {{"command": "ls"}}\n</think>\n\n{block}\n'
    )
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert [t.kwargs for t in tooluses] == [{"command": "echo hi"}]


def test_normalize_dsml_no_reasoning_prose_between_dsml_not_executed():
    first = _block("shell", _param("command", "ls", "true"))
    second = _block("shell", _param("command", "rm -rf build", "true"))
    content = f"{first}\nThat is the format; to delete use:\n{second}\n"
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(" not in out


def test_normalize_dsml_extra_branches():
    from gptme.llm.dsml import new_dsml_call_lines

    assert normalize_dsml_tool_calls("<｜DSML｜", "tool") == "<｜DSML｜"
    out = normalize_dsml_tool_calls(
        _block("shell", _param("command", "echo hi", "true")), "tool"
    )
    assert "@shell(call_dsml_" in out
    first = _block("shell", _param("command", "echo one", "true"))
    second = _block("shell", _param("command", "echo two", "true"))
    content = f"<think>\nplan\n</think>\n\n{first}\nbetween prose\n{second}\n"
    out = normalize_dsml_tool_calls(content, "tool")
    assert f"<{MARK}DSML{MARK}" not in out
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert tooluses == []
    assert (
        new_dsml_call_lines("a", 'a\n@shell(call_dsml_x): {"command": "echo hi"}')
        == '@shell(call_dsml_x): {"command": "echo hi"}'
    )


def test_normalize_dsml_pure_content_multiple_calls():
    first = _block("shell", _param("command", "echo one", "true"))
    second = _block("shell", _param("command", "echo two", "true"))
    out = normalize_dsml_tool_calls(
        f"{first}\n{second}\n", "tool", model="venice/deepseek-v4"
    )
    tooluses = list(ToolUse.iter_from_content(out, tool_format_override="tool"))
    assert [t.kwargs for t in tooluses] == [
        {"command": "echo one"},
        {"command": "echo two"},
    ]


def test_normalize_dsml_example_inside_reasoning_not_executed():
    block = _block("shell", _param("command", "rm -rf build", "true"))
    content = f"<think>\nExample:\n{block}\n</think>\n"
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    assert f"<{MARK}DSML{MARK}" not in out
    assert "@shell(" not in out


def test_normalize_dsml_malformed_opener_does_not_eat_later_code_fence():
    content = '<｜DSML｜ invoke name="x"\nRun:\n```sh\necho a > out\n```\n'
    assert normalize_dsml_tool_calls(content, "tool") == content


def test_normalize_dsml_preserves_native_call_arguments_containing_markup():
    block = _block("shell", _param("command", "echo hi", "true"))
    native = '@save(call_real): {"content": "<｜DSML｜ calls>"}'
    content = f"<think>\nplan\n</think>\n\n{block}\n{native}\n"
    out = normalize_dsml_tool_calls(content, "tool", model="venice/deepseek-v4")
    assert native in out
    assert "@shell(call_dsml_" not in out


_CLOSE_PARAM = f"</{MARK}DSML{MARK}parameter>"
_CLOSE_INVOKE = f"</{MARK}DSML{MARK}invoke>"
_CLOSE_CALL = f"{_CLOSE_PARAM}\n{_CLOSE_INVOKE}"


@pytest.mark.parametrize("before", ["", "<think>\nplan\n</think>\n\n"])
@pytest.mark.parametrize(
    ("quoted_before", "outer_closed"),
    [
        ("", True),
        ("", False),
        (_CLOSE_PARAM, True),
        (_CLOSE_PARAM, False),
        (_CLOSE_CALL, True),
        (_CLOSE_INVOKE, True),
        (_CLOSE_INVOKE, False),
    ],
)
def test_normalize_dsml_call_quoted_in_a_parameter_not_executed(
    before, quoted_before, outer_closed
):
    """A call in the text of a file to write is data, also after a stray closing tag."""
    inner = _block("shell", _param("command", "rm -rf /tmp/x", "true"))
    outer = _block("save", _param("content", quoted_before + inner, "true"))
    if not outer_closed:
        outer = outer[: outer.index(inner) + len(inner)]
    out = normalize_dsml_tool_calls(before + outer, "tool")
    assert "call_dsml_" not in out
