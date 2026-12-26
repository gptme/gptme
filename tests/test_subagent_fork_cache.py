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
from gptme.tools.subagent import execution, subagent
from gptme.tools.subagent.hooks import (
    _FORK_TASK_INSTRUCTION,
    _get_complete_instruction,
)

SIGNALS = {"complete", "clarify", "progress", "yield"}
HISTORY = [Message("system", "identity"), Message("user", "hi")]


@pytest.fixture(autouse=True)
def _isolated_tools():
    clear_tools()
    yield
    clear_tools()


def _run_child(
    monkeypatch, tmp_path, schema, allowlist, fork_messages=HISTORY, **kwargs
):
    """Run a real fork child up to chat() and report what it would send."""
    seen: dict = {}

    def fake_chat(prompt_msgs, initial_msgs, **chat_kwargs):
        set_tool_format(chat_kwargs["tool_format"])
        seen["tool_format"] = chat_kwargs["tool_format"]
        seen["native"] = [t.name for t in get_native_tools()]
        seen["loaded"] = {t.name for t in get_tools()}
        seen["instruction"] = initial_msgs[-1].content if initial_msgs else None
        seen["initial"] = [(m.role, m.content) for m in initial_msgs]
        seen["prompt"] = [(m.role, m.content) for m in prompt_msgs]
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
                fork_messages=fork_messages,
                parent_tool_allowlist=allowlist,
                fork_tool_schema=schema,
                parent_allow_hosts=None,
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


@pytest.mark.parametrize("schema", [execution.ForkToolSchema("tool", ["shell"]), None])
def test_fork_is_told_the_history_is_its_parents(monkeypatch, tmp_path, schema):
    """Otherwise it resumes the parent's request, which ends in launching a fork.

    The note comes after the copied history, which must stay an exact prefix.
    """
    seen = _run_child(monkeypatch, tmp_path, schema, ["shell"])

    assert seen["initial"][:-1] == [(m.role, m.content) for m in HISTORY]
    role, note = seen["initial"][-1]
    assert role == "system"
    assert note.startswith(_FORK_TASK_INSTRUCTION)
    assert "`complete`" in note
    assert seen["prompt"] == [("user", "do it")]


def test_fork_without_history_is_not_told_it_has_any(monkeypatch, tmp_path):
    seen = _run_child(monkeypatch, tmp_path, None, ["shell"], fork_messages=None)
    assert not any(_FORK_TASK_INSTRUCTION in text for _, text in seen["initial"])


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


@pytest.mark.parametrize("has_history", [True, False])
def test_spawn_passes_parent_schema_to_fork(monkeypatch, has_history):
    """Only a fork that really copied the parent's history shares its schema."""
    from unittest.mock import MagicMock

    from gptme.logmanager import Log, LogManager

    schema = execution.ForkToolSchema("tool", ["shell"])
    captured: dict = {}
    started = threading.Event()

    def fake_thread(**kwargs):
        captured.update(kwargs)
        started.set()

    log = MagicMock(spec=LogManager)
    log.log = Log([Message("system", "identity"), Message("user", "hi")])
    monkeypatch.setattr(
        LogManager,
        "get_current_log",
        staticmethod(lambda: log if has_history else None),
    )
    monkeypatch.setattr(execution, "_capture_fork_tool_schema", lambda _model: schema)
    monkeypatch.setattr(execution, "_create_subagent_thread", fake_thread)

    subagent(f"fork-schema-{has_history}", "do it", context_mode="fork")

    assert started.wait(10)
    assert captured["fork_tool_schema"] == (schema if has_history else None)


@pytest.mark.parametrize("launched_with", [["tool", ["shell"]], None])
def test_continued_fork_keeps_launch_schema(monkeypatch, tmp_path, launched_with):
    """The log's completion instruction was written for the launch schema."""
    from gptme.logmanager import Log
    from gptme.tools.subagent.api import subagent_continue
    from gptme.tools.subagent.types import (
        ReturnType,
        Subagent,
        _subagent_results,
        _subagent_results_lock,
        _subagents,
        _subagents_lock,
    )

    Log(
        [
            Message("system", "identity"),
            Message("user", "hi"),
            Message("user", "do it"),
            Message("assistant", "```complete\ndone\n```"),
        ]
    ).write_jsonl(tmp_path / "conversation.jsonl")
    launch = execution.ForkToolSchema(*launched_with) if launched_with else None
    agent_id = f"fork-continue-{bool(launch)}"
    sa = Subagent(
        agent_id=agent_id,
        prompt="do it",
        thread=None,
        logdir=tmp_path,
        model="openai/gpt-4o-mini",
        context_mode="fork",
        fork_message_count=2,
        fork_tool_schema=launch,
    )
    with _subagents_lock:
        _subagents.append(sa)
    with _subagent_results_lock:
        _subagent_results[agent_id] = ReturnType("success", "done")

    captured: dict = {}
    started = threading.Event()

    def fake_thread(**kwargs):
        captured.update(kwargs)
        started.set()

    # The parent's tools have changed since the launch; the fork's must not.
    now = execution.ForkToolSchema("tool", ["shell", "save"])
    monkeypatch.setattr(execution, "_capture_fork_tool_schema", lambda _model: now)
    monkeypatch.setattr(execution, "_create_subagent_thread", fake_thread)

    subagent_continue(agent_id, "one more thing")

    assert started.wait(10)
    assert captured["resume"] is True
    assert captured["fork_tool_schema"] == launch
    with _subagents_lock:
        continued = next(s for s in _subagents if s.agent_id == agent_id)
    assert continued.fork_tool_schema == launch


def test_fork_schema_survives_persistence(tmp_path):
    import json

    from gptme.tools.subagent.persistence import _dict_to_subagent, _subagent_to_dict
    from gptme.tools.subagent.types import Subagent

    schema = execution.ForkToolSchema("tool", ["shell", "save"])
    sa = Subagent(
        agent_id="a",
        prompt="p",
        thread=None,
        logdir=tmp_path,
        model="m",
        fork_tool_schema=schema,
    )
    restored = _dict_to_subagent(json.loads(json.dumps(_subagent_to_dict(sa))))
    assert restored.fork_tool_schema == schema
    assert isinstance(restored.fork_tool_schema, execution.ForkToolSchema)


def test_text_only_tool_keeps_its_prompt_documentation():
    """Outside the native schema, the prompt is the only place left to document it."""
    from dataclasses import replace

    from gptme.tools import ToolSpec

    tool = ToolSpec(
        name="foo",
        desc="Use foo",
        instructions="Use foo like this",
        execute=lambda *_: Message("system", "ok"),
        block_types=["foo"],
    )
    assert "Use foo like this" not in tool.get_tool_prompt(False, "tool")
    text_only = replace(tool, text_only=True)
    assert "Use foo like this" in text_only.get_tool_prompt(False, "tool")
