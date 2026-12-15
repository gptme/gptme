"""Event routing with real tool dispatch and no sound hardware."""

from pathlib import Path

import pytest

from gptme.logmanager import LogManager
from gptme.tools import ToolUse, set_tools, with_direct_function_calls
from gptme.tools import python as python_tool
from gptme.tools.subagent import ReturnType, Subagent, api, hooks, tool
from gptme.util import sound


@pytest.fixture
def played(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    names: list[str] = []

    def record(path: Path, block: bool) -> None:
        names.append(path.stem if path.is_file() and not block else "invalid")

    monkeypatch.setenv("GPTME_TOOL_SOUNDS", "true")
    monkeypatch.setattr(sound, "is_audio_available", lambda: True)
    monkeypatch.setattr(sound, "play_sound_file", record)
    return names


def test_distinct_tool_groups() -> None:
    groups = {
        "page_turn": ("read", "chats", "rag", "recall"),
        "seashell_click": ("shell", "tmux"),
        "camera_shutter": ("screenshot", "vision"),
        "file_write": (
            "save",
            "append",
            "patch",
            "patch_many",
            "hashline_edit",
            "morph",
            "memory",
        ),
        "drilling": ("ipython", "python", "py"),
        "sawing": ("browser", "gh", "computer"),
        "dispatch": ("subagent",),
    }
    for cue, tools in groups.items():
        assert (sound.media_path / f"{cue}.wav").is_file()
        for name in tools:
            assert sound.get_tool_sound_for_tool(name) == cue
    assert sound.get_tool_sound_for_tool("unknown") is None


def test_opt_in_and_audio_failures(
    monkeypatch: pytest.MonkeyPatch, played: list[str]
) -> None:
    monkeypatch.setenv("GPTME_TOOL_SOUNDS", "false")
    sound.play_tool_start("read")
    monkeypatch.setenv("GPTME_TOOL_SOUNDS", "true")
    sound.play_tool_start("read")

    def unavailable() -> bool:
        raise OSError("no device")

    monkeypatch.setattr(sound, "is_audio_available", unavailable)
    sound.play_tool_start("read")
    assert played == ["page_turn"]


def test_ipython_helpers_use_their_own_sound_once(
    monkeypatch: pytest.MonkeyPatch, played: list[str]
) -> None:
    set_tools([python_tool.tool])
    monkeypatch.setattr(
        python_tool,
        "registered_function_tools",
        {"screenshot": "screenshot", "subagent_wait": "subagent"},
    )
    # Stop at the kernel boundary. No Python actually runs.
    monkeypatch.setattr(python_tool, "_resolve_kernel_backend", lambda: True)
    monkeypatch.setattr(python_tool, "_execute_python_kernel", lambda code: iter(()))
    for code in ("screenshot()", "1 + 1", "subagent_wait('worker')"):
        list(ToolUse("ipython", [], code).execute())
    assert played == ["camera_shutter", "drilling"]


def test_dispatch_and_result_are_each_signalled_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, played: list[str]
) -> None:
    set_tools(with_direct_function_calls([tool]))
    monkeypatch.setattr(api._exec, "_create_subagent_thread", lambda **kwargs: None)
    monkeypatch.setattr(
        Subagent, "_read_log", lambda self: ReturnType("success", "done")
    )
    with LogManager.preserve_current(), LogManager(logdir=tmp_path) as parent:
        for code in (
            "subagent('worker', 'test')",
            "subagent_wait('worker')",
            "subagent_status('worker')",
            "subagent_cancel('worker')",  # already finished
        ):
            list(ToolUse("subagent", [], code).execute())
        assert played == ["dispatch"]
        assert list(hooks._subagent_completion_hook(parent))
        assert not list(hooks._subagent_completion_hook(parent))
        assert played == ["dispatch", "success"]


def test_only_delivered_outcomes_are_audible(tmp_path: Path, played: list[str]) -> None:
    for status in ("timeout", "failure", "clarification_needed", "cancelled"):
        hooks.notify_completion("worker", status, "", parent_logdir=tmp_path)
    assert not hooks.take_queued_completions(tmp_path, branch="other")
    assert not played
    assert len(hooks.take_queued_completions(tmp_path)) == 4
    assert played == ["timeout", "error"]


def test_only_explicit_cancellation_is_audible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, played: list[str]
) -> None:
    set_tools(with_direct_function_calls([tool]))
    monkeypatch.setattr(Subagent, "is_running", lambda self: True)
    with LogManager.preserve_current(), LogManager(logdir=tmp_path) as parent:
        for name in ("explicit", "cleanup"):
            api._subagents.append(
                Subagent(
                    name,
                    "task",
                    None,
                    tmp_path / name,
                    None,
                    parent_logdir=parent.logdir,
                )
            )
        list(ToolUse("subagent", [], "subagent_cancel('explicit')").execute())
        assert played == ["cancel"]
        list(hooks._session_end_subagent_cleanup(parent))
        assert api.subagent_status("cleanup")["status"] == "cancelled"
        assert played == ["cancel"]
