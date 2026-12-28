"""Event routing with real tool dispatch and no sound hardware."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from gptme.logmanager import LogManager
from gptme.tools import ToolUse, set_tools, with_direct_function_calls
from gptme.tools import python as python_tool
from gptme.tools.subagent import ReturnType, Status, Subagent, api, hooks, tool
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


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("screenshot()", ["camera_shutter"]),
        ("plugin_lookup()", ["drilling"]),
        ("plugin_lookup()\n1 + 1", ["drilling"]),
        ("1 + 1", ["drilling"]),
        ("subagent_wait('worker')", []),
    ],
)
def test_ipython_cell_plays_one_cue_unless_delegated_to_subagent(
    monkeypatch: pytest.MonkeyPatch, played: list[str], code: str, expected: list[str]
) -> None:
    set_tools([python_tool.tool])
    monkeypatch.setattr(
        python_tool,
        "registered_function_tools",
        {
            "screenshot": "screenshot",
            "plugin_lookup": "example_plugin",
            "subagent_wait": "subagent",
        },
    )
    # Stop at the kernel boundary. No Python actually runs.
    monkeypatch.setattr(python_tool, "_resolve_kernel_backend", lambda: True)
    monkeypatch.setattr(python_tool, "_execute_python_kernel", lambda code: iter(()))
    list(ToolUse("ipython", [], code).execute())
    assert played == expected


@contextmanager
def _subagent_session(tmp_path: Path) -> Iterator[LogManager]:
    """Keep these simulated runs local, even before conftest's worker cleanup."""
    # API, hooks and Subagent methods hold aliases to the same containers.
    # Restore them in place so every reader sees the original state.
    with api._subagents_lock, api._subagent_results_lock:
        agents = api._subagents.copy()
        shadowed = api._shadowed_subagents.copy()
        results = api._subagent_results.copy()
        api._subagents.clear()
        api._shadowed_subagents.clear()
        api._subagent_results.clear()
    try:
        with LogManager.preserve_current(), LogManager(logdir=tmp_path) as parent:
            yield parent
    finally:
        # If dispatch failed before subagent_wait, finish the stub worker
        # before it can publish a result into the restored cache.
        with api._subagents_lock:
            runs = api._subagents.copy()
        for run in runs:
            if run.thread and run.thread.is_alive():
                run.thread.join(timeout=5)
        with api._subagents_lock, api._subagent_results_lock:
            api._subagents[:] = agents
            api._shadowed_subagents[:] = shadowed
            api._subagent_results.clear()
            api._subagent_results.update(results)


def test_subagent_session_restores_state_on_error(tmp_path: Path) -> None:
    """Reusing an ID must leave the previous run and its cached result intact."""
    with _subagent_session(tmp_path / "first"):
        previous = Subagent("worker", "first", None, tmp_path / "worker", None)
        result = ReturnType("success", "done")
        with api._subagents_lock, api._subagent_results_lock:
            api._subagents.append(previous)
            api._subagent_results["worker"] = result

        with (
            pytest.raises(RuntimeError, match="interrupted"),
            _subagent_session(tmp_path / "second"),
        ):
            with api._subagents_lock, api._subagent_results_lock:
                assert not hooks._subagents and not hooks._subagent_results
                api._subagents.append(Subagent("worker", "new", None, tmp_path, None))
                api._subagent_results["worker"] = ReturnType("cancelled", "")
            raise RuntimeError("interrupted")

        assert hooks._subagents == [previous]
        assert hooks._subagent_results == {"worker": result}


def test_dispatch_and_result_are_each_signalled_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, played: list[str]
) -> None:
    set_tools(with_direct_function_calls([tool]))
    monkeypatch.setattr(api._exec, "_create_subagent_thread", lambda **kwargs: None)
    monkeypatch.setattr(
        Subagent, "_read_log", lambda self: ReturnType("success", "done")
    )
    with _subagent_session(tmp_path) as parent:
        for code in (
            "subagent('worker', 'test')",
            "subagent_wait('worker')",
            "subagent_status('worker')",
            "subagent_cancel('worker')",  # already finished
        ):
            list(ToolUse("subagent", [], code).execute())
        (run,) = api._subagents
        assert run.thread is not None
        run.thread.join(timeout=5)
        # The wait delivered the result, so no notice repeats it. It still makes
        # the one sound the notice would have made.
        assert not list(hooks._subagent_completion_hook(parent))
        assert played == ["dispatch", "success"]


def test_only_delivered_outcomes_are_audible(tmp_path: Path, played: list[str]) -> None:
    for status in ("timeout", "failure", "clarification_needed", "cancelled"):
        hooks.notify_completion("worker", status, "", parent_logdir=tmp_path)
    assert not hooks.take_queued_completions(tmp_path, branch="other")
    assert not played
    assert len(hooks.take_queued_completions(tmp_path)) == 4
    assert played == ["timeout", "error"]


@pytest.fixture
def server_wake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Let the server record events without starting a model step."""
    pytest.importorskip("flask")
    from gptme.server.session_models import ConversationSession, SessionManager

    session = ConversationSession(id="test", conversation_id=tmp_path.name)
    monkeypatch.setattr("gptme.dirs.get_logs_dir", lambda: tmp_path.parent)
    monkeypatch.setattr(
        SessionManager, "get_sessions_for_conversation", Mock(return_value=[session])
    )
    wake = Mock(return_value=True)
    monkeypatch.setattr(SessionManager, "request_watch_wake", wake)
    return wake


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("success", ["success"]),
        ("failure", ["error"]),
        ("budget_exceeded", ["error"]),
        ("timeout", ["timeout"]),
        ("cancelled", []),
        ("clarification_needed", []),
    ],
)
def test_server_wake_plays_outcome_once(
    tmp_path: Path,
    server_wake: Mock,
    played: list[str],
    status: Status,
    expected: list[str],
) -> None:
    hooks.notify_completion("worker", status, "result", parent_logdir=tmp_path)
    server_wake.assert_called_once()
    assert played == expected
    assert not hooks.take_queued_completions(tmp_path)
    assert played == expected


def test_server_decline_and_failure_stay_quiet_until_delivery(
    tmp_path: Path, server_wake: Mock, played: list[str]
) -> None:
    from gptme.server.session_models import SessionManager

    server_wake.side_effect = [False, False, OSError("offline"), True]
    hooks.notify_completion("one", "failure", "failed", parent_logdir=tmp_path)
    SessionManager.retry_deferred_watch_wakes(tmp_path.name)
    hooks.notify_completion("two", "timeout", "expired", parent_logdir=tmp_path)
    assert played == []
    # Only the first wake is accepted. The second result stays queued.
    SessionManager.retry_deferred_watch_wakes(tmp_path.name)
    assert played == ["error"]
    assert hooks.take_queued_completions(tmp_path) == [
        ("two", "timeout", "expired", "main")
    ]
    assert played == ["error", "timeout"]


def test_server_retry_exception_preserves_pending_result(
    tmp_path: Path, server_wake: Mock, played: list[str]
) -> None:
    from gptme.server.session_models import SessionManager

    server_wake.side_effect = [False, OSError("offline")]
    hooks.notify_completion("worker", "success", "done", parent_logdir=tmp_path)
    with pytest.raises(OSError, match="offline"):
        SessionManager.retry_deferred_watch_wakes(tmp_path.name)
    assert played == []
    assert len(hooks.take_queued_completions(tmp_path)) == 1
    assert played == ["success"]


def test_only_explicit_cancellation_is_audible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, played: list[str]
) -> None:
    set_tools(with_direct_function_calls([tool]))
    monkeypatch.setattr(Subagent, "is_running", lambda self: True)
    with _subagent_session(tmp_path) as parent:
        with api._subagents_lock:
            api._subagents.extend(
                Subagent(
                    name,
                    "task",
                    None,
                    tmp_path / name,
                    None,
                    parent_logdir=parent.logdir,
                )
                for name in ("explicit", "cleanup")
            )
        list(ToolUse("subagent", [], "subagent_cancel('explicit')").execute())
        assert played == ["cancel"]
        list(hooks._session_end_subagent_cleanup(parent))
        assert api.subagent_status("cleanup")["status"] == "cancelled"
        assert played == ["cancel"]
