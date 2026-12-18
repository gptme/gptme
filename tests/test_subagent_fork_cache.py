"""A fork must send its parent's exact tool schema (gptme/gptme#6482).

Providers cache tools ahead of the messages, so a single extra tool in the fork
makes its first request pay full price for the whole copied history.
"""

import importlib
import threading
from types import SimpleNamespace

import pytest

from gptme.message import Message
from gptme.tools import (
    ToolUse,
    clear_tools,
    get_native_tools,
    get_tools,
    init_tools,
    load_tool,
    set_tool_format,
)
from gptme.tools.subagent import execution
from gptme.tools.subagent.hooks import _get_complete_instruction

SIGNALS = {"complete", "clarify", "progress", "yield"}


@pytest.fixture(autouse=True)
def _isolated_tools():
    clear_tools()
    yield
    clear_tools()


def _run_child(monkeypatch, tmp_path, schema, allowlist, **kwargs):
    """Run a real fork child up to chat() and report what it would send."""
    seen: dict = {}

    def fake_chat(prompt_msgs, initial_msgs, **chat_kwargs):
        set_tool_format(chat_kwargs["tool_format"])
        seen["tool_format"] = chat_kwargs["tool_format"]
        seen["native"] = [t.name for t in get_native_tools()]
        seen["loaded"] = {t.name for t in get_tools()}
        seen["instruction"] = initial_msgs[-1].content if initial_msgs else None
        seen["parsed"] = [
            (use.tool, use.is_runnable)
            for use in ToolUse.iter_from_content(
                "```complete\ndone\n```\n\n```progress\nhalfway\n```\n"
            )
        ]

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "chat", fake_chat)
    errors: list[BaseException] = []

    def run():
        try:
            execution._create_subagent_thread(
                prompt="do it",
                logdir=tmp_path / "child",
                model=None,
                context_mode="fork",
                context_include=None,
                workspace=tmp_path,
                fork_messages=[Message("system", "identity"), Message("user", "hi")],
                parent_tool_allowlist=allowlist,
                fork_tool_schema=schema,
                **kwargs,
            )
        except BaseException as e:
            errors.append(e)

    (tmp_path / "child").mkdir(exist_ok=True)
    thread = threading.Thread(target=run)
    thread.start()
    thread.join(60)
    assert not thread.is_alive()
    if errors:
        raise errors[0]
    return seen


@pytest.mark.parametrize(
    "allowlist", [["shell", "save"], ["shell", "save", "complete"]]
)
def test_fork_sends_parent_schema(monkeypatch, tmp_path, allowlist):
    init_tools(allowlist)
    parent = [t.name for t in get_native_tools()]
    schema = execution.ForkToolSchema("tool", parent)

    seen = _run_child(monkeypatch, tmp_path, schema, allowlist)

    assert seen["native"] == parent
    # The signals are still loaded and callable, as fenced text.
    assert seen["loaded"] >= SIGNALS
    assert seen["parsed"] == [("complete", True), ("progress", True)]
    assert "```complete\n" in seen["instruction"]
    assert "missing from your native tool list" in seen["instruction"]


def test_fork_keeps_parent_tool_order(monkeypatch, tmp_path):
    init_tools(["shell", "save"])
    parent = [t.name for t in get_native_tools()][::-1]
    schema = execution.ForkToolSchema("tool", parent)
    seen = _run_child(monkeypatch, tmp_path, schema, ["shell", "save"])
    assert seen["native"] == parent


def test_fork_loads_parent_tool_only_within_allowlist(monkeypatch, tmp_path):
    """A tool loaded mid-session follows the fork, unless the boundary excludes it."""
    init_tools(["shell"])
    load_tool("save")
    schema = execution.ForkToolSchema("tool", [t.name for t in get_native_tools()])
    assert "save" in schema.native_tools

    excluded = _run_child(monkeypatch, tmp_path, schema, ["shell"])
    assert excluded["native"] == ["shell"]
    assert "save" not in excluded["loaded"]

    unrestricted = _run_child(monkeypatch, tmp_path, schema, None)
    assert unrestricted["native"] == schema.native_tools


def test_profile_restriction_wins_over_cache_reuse(monkeypatch, tmp_path):
    init_tools(["shell", "save", "read"])
    schema = execution.ForkToolSchema("tool", [t.name for t in get_native_tools()])
    seen = _run_child(
        monkeypatch,
        tmp_path,
        schema,
        ["shell", "save", "read"],
        profile_name="explorer",
    )
    assert "read" in seen["native"]
    assert not {"shell", "save"} & seen["loaded"]


def test_fork_inherits_parent_markdown_format(monkeypatch, tmp_path):
    monkeypatch.setattr(execution, "_child_tool_format", lambda _model: "tool")
    schema = execution.ForkToolSchema("markdown", ["shell"])
    seen = _run_child(monkeypatch, tmp_path, schema, ["shell"])
    assert seen["tool_format"] == "markdown"
    assert "missing from your native tool list" not in seen["instruction"]


def test_schema_captured_only_for_parent_model(monkeypatch):
    init_tools(["shell"])
    set_tool_format("tool")
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model",
        lambda: SimpleNamespace(full="openai/gpt-4o"),
    )
    assert execution._capture_fork_tool_schema(
        "openai/gpt-4o"
    ) == execution.ForkToolSchema("tool", ["shell"])
    assert execution._capture_fork_tool_schema("openai/gpt-4o-mini") is None
    assert execution._capture_fork_tool_schema(None) is None


def test_text_signal_instruction_renders_every_signal_as_text():
    instruction = _get_complete_instruction(
        "parent", tool_format="tool", text_signals=True
    )
    for name in SIGNALS:
        assert f"```{name}\n" in instruction
    assert "as a native tool call" not in instruction
