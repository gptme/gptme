"""TUI retry boundaries discard previews, not committed conversation state."""

import asyncio
import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("textual")

from rich.console import Console
from textual.widgets import Static

from gptme.lessons.skill_events import (
    read_skill_events,
    record_skill_phase,
    start_skill_invocation,
)
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import AssistantMessage, GptmeApp, StreamingMessage


def retry_notice() -> Any:
    # Match the shared recovery API without depending on constructor defaults.
    return SimpleNamespace(
        attempt=2,
        max_attempts=3,
        error=RuntimeError("provider unavailable"),
        delay=0.1,
        partial_output=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("inline", [False, True])
async def test_retry_resets_only_uncommitted_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inline: bool
) -> None:
    committed = [
        Message("user", "Check the file"),
        Message("assistant", "```shell\necho kept\n```"),
        Message("system", "```stdout\nkept result\n```"),
    ]
    manager = LogManager(committed, logdir=tmp_path / "conversation", lock=False)
    app = GptmeApp(manager, workspace=tmp_path, inline=inline)
    console = Console(record=True, width=120)
    notices: list[str] = []
    show_info = app._show_info

    def capture_info(text: str, error: bool = False) -> None:
        notices.append(text)
        show_info(text, error)

    monkeypatch.setattr(app, "_show_info", capture_info)
    monkeypatch.setattr(app, "_print_above", lambda *items: console.print(*items))
    async with app.run_test() as pilot:
        await pilot.pause()
        app._enqueue_prompt("steer the next step")
        queued = Message("user", "confirmed queued prompt")
        app.prompt_queue.append(queued)
        app._confirmed_urls[id(queued)] = []
        queued_widgets = list(app._queued_widgets)
        committed_widgets = list(app.query(AssistantMessage))
        app._begin_stream()
        app._on_stream_token("<think>failed reasoning")
        app._set_stream_thinking(True)
        failed_widget = app._stream_widget
        # Leave a final chunk pending as a StreamPending event would do.
        with app._stream_lock:
            app._stream_pending.append(" failed tail")
            app._stream_flush_scheduled = True

        app._on_retry(retry_notice())
        # An already-posted flush must not resurrect the failed attempt.
        app._flush_stream()
        await pilot.pause()
        assert not app._stream_pending
        assert not app._stream_flush_scheduled
        assert app._stream_text == ""
        assert manager.log.messages == committed
        assert app.prompt_queue == ["steer the next step", queued]
        assert app._confirmed_urls == {id(queued): []}
        assert app._queued_widgets == queued_widgets
        assert list(app.query(AssistantMessage)) == committed_widgets
        assert notices and "retry" in notices[-1].lower()
        assert "2/3" in notices[-1]
        assert "RuntimeError" in notices[-1]
        assert "provider unavailable" not in notices[-1]
        if inline:
            assert "failed preview" in console.export_text().lower()
            assert "Generating" in str(app.query_one("#live", Static).render())
        else:
            assert failed_widget not in list(app.query(StreamingMessage))
            assert app._stream_widget is not None
            assert app._stream_widget._buffer == ""
            assert "Thinking" not in str(app._stream_widget._body.render())
        app._on_stream_token("Fresh answer")
        app._on_step_message(Message("assistant", "Fresh answer"))
        await app.wait_rendered()
        await pilot.pause()
        if not inline:
            assert app.query(AssistantMessage).last().content == "Fresh answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["success", "exhaustion", "interrupt"])
async def test_generation_binds_retry_notifications_and_preserves_terminal_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    manager = LogManager([], logdir=tmp_path / "conversation", lock=False)
    invocation_id = start_skill_invocation(
        manager.logdir, "demo", tmp_path / "SKILL.md"
    )
    assert invocation_id
    record_skill_phase(manager.logdir, invocation_id, "queued")
    manager.append(Message("user", "run skill"))
    app = GptmeApp(manager, workspace=tmp_path)
    app._active_skill_invocation_id = invocation_id
    callbacks: list[Any] = []
    observed: list[Any] = []
    monkeypatch.delenv("GPTME_MAX_STEPS", raising=False)
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)

    @contextmanager
    def notifications(callback: Any) -> Iterator[None]:
        callbacks.append(callback)
        try:
            yield
        finally:
            callbacks.pop()

    # A deterministic provider boundary: no sleep, network, or core retry policy.
    monkeypatch.setattr(
        "gptme.tui.app.recovery_notifications", notifications, raising=False
    )
    original_retry = getattr(app, "_on_retry", None)

    def on_retry(notice: Any) -> None:
        observed.append(notice)
        assert original_retry is not None
        original_retry(notice)
        assert app._stream_widget is not None
        assert app._stream_widget._buffer == ""
        assert not app._stream_pending
        assert app.prompt_queue == ["/help"]

    monkeypatch.setattr(app, "_on_retry", on_retry, raising=False)
    tool_call = Message("assistant", "Already executed tool")
    tool_result = Message("system", "Already committed result")

    def fake_step(*args: Any, **kwargs: Any) -> Iterator[Message]:
        assert len(callbacks) == 1, "Recovery must be bound during step iteration"
        yield tool_call
        yield tool_result
        kwargs["on_token"]("failed partial response")
        kwargs["on_thinking"](True)
        callbacks[-1](retry_notice())
        assert manager.log.messages[-2:] == [tool_call, tool_result]
        if ending == "exhaustion":
            raise RuntimeError("retry budget exhausted")
        if ending == "interrupt":
            raise KeyboardInterrupt
        kwargs["on_token"]("Recovered answer")
        yield Message("assistant", "Recovered answer")

    monkeypatch.setattr("gptme.tui.app.step", fake_step)
    async with app.run_test() as pilot:
        app._enqueue_prompt("/help")
        # Run exactly the worker body, avoiding queue dispatch after the turn.
        await asyncio.to_thread(app._generation_body)
        await app.wait_rendered()
        await pilot.pause()
        assert len(observed) == 1
        assert not callbacks, "The recovery callback must not leak past step()"
        assert app.prompt_queue == ["/help"]
        assert tool_call in manager.log.messages
        assert tool_result in manager.log.messages
        events = read_skill_events(manager.logdir)
        expected = {
            "success": "completed",
            "exhaustion": "failed",
            "interrupt": "abandoned",
        }
        assert events[-1].phase == expected[ending]
        if ending != "success":
            assert not any(event.phase == "completed" for event in events)
        if ending == "exhaustion":
            assert events[-1].error_type == "RuntimeError"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_backoff", [False, True])
async def test_real_recovery_exhaustion_or_backoff_cancel_never_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_backoff: bool
) -> None:
    import requests

    from gptme.llm import recovery

    manager = LogManager([], logdir=tmp_path / "conversation", lock=False)
    invocation_id = start_skill_invocation(
        manager.logdir, "demo", tmp_path / "SKILL.md"
    )
    assert invocation_id
    record_skill_phase(manager.logdir, invocation_id, "queued")
    app = GptmeApp(manager, workspace=tmp_path)
    app._active_skill_invocation_id = invocation_id
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    monkeypatch.setattr(recovery, "get_max_retries", lambda: 2)
    monkeypatch.setattr(recovery, "retry_delay_for_error", lambda *a: 0.0)
    attempts = 0
    notices: list[Any] = []
    on_retry = app._on_retry

    def capture_retry(notice: Any) -> None:
        notices.append(notice)
        on_retry(notice)

    def backoff(*args: Any) -> bool:
        if cancel_backoff:
            # action_interrupt injects this into the step worker during backoff.
            raise KeyboardInterrupt
        return False

    monkeypatch.setattr(app, "_on_retry", capture_retry)
    monkeypatch.setattr(recovery, "backoff_wait", backoff)

    def fake_step(*args: Any, **kwargs: Any) -> Iterator[Message]:
        def generate() -> Message:
            nonlocal attempts
            attempts += 1
            kwargs["on_token"](f"failed attempt {attempts}")
            error = requests.Timeout("transient timeout")
            error._gptme_from_llm_reply = True  # type: ignore[attr-defined]
            error._gptme_llm_reply_output_emitted = True  # type: ignore[attr-defined]
            raise error

        yield recovery.recover_generation(generate)

    monkeypatch.setattr("gptme.tui.app.step", fake_step)
    async with app.run_test():
        await asyncio.to_thread(app._generation_body)
        assert attempts == (1 if cancel_backoff else 2)
        assert len(notices) == 1
        assert not any(msg.role == "assistant" for msg in manager.log.messages)
        if cancel_backoff:
            from gptme.constants import INTERRUPT_CONTENT

            assert manager.log.messages[-1].content == INTERRUPT_CONTENT
        else:
            assert not manager.log.messages
        terminal = read_skill_events(manager.logdir)[-1]
        assert terminal.phase == ("abandoned" if cancel_backoff else "failed")
        assert terminal.error_type == (None if cancel_backoff else "Timeout")


@pytest.mark.asyncio
async def test_final_error_names_the_unreachable_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx2
    import openai

    manager = LogManager([], logdir=tmp_path / "conversation", lock=False)
    app = GptmeApp(manager, workspace=tmp_path)
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    shown: list[str] = []
    monkeypatch.setattr(app, "_show_info", lambda text, *a, **kw: shown.append(text))

    def fake_step(*args: Any, **kwargs: Any) -> Iterator[Message]:
        error = openai.APIConnectionError(
            request=httpx2.Request("POST", "http://127.0.0.1:11434/v1")
        )
        error.__cause__ = httpx2.ConnectError("[Errno 111] Connection refused")
        raise error

    monkeypatch.setattr("gptme.tui.app.step", fake_step)
    async with app.run_test():
        await asyncio.to_thread(app._generation_body)
    errors = [text for text in shown if text.startswith("Error: ")]
    assert len(errors) == 1
    assert "http://127.0.0.1:11434" in errors[0]
    assert "Connection refused" in errors[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [False, True])
async def test_cancel_after_persisting_reply_pairs_native_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answered: bool
) -> None:
    """Cancellation in the before-tools UI callback bypasses execute_msg's handler."""
    from gptme.constants import INTERRUPT_CONTENT
    from gptme.tools import init_tools
    from gptme.tools.base import set_tool_format

    init_tools(allowlist=["shell"])
    set_tool_format("tool")
    manager = LogManager(
        [Message("user", "work")], logdir=tmp_path / "conversation", lock=False
    )
    app = GptmeApp(manager, workspace=tmp_path, tool_format="tool")
    reply = Message(
        "assistant",
        '@shell(call_1): {"command": "pwd"}\n@shell(call_2): {"command": "pwd"}',
        metadata={"tool_format": "tool"},
    )
    # gptme.chat is lazily exported as the chat() function, so a dotted-string
    # target can resolve to the function instead of the module.
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "reply", lambda *a, **kw: reply
    )
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    monkeypatch.delenv("GPTME_MAX_STEPS", raising=False)
    displayed: list[Message] = []

    call_from_thread = app.call_from_thread

    def cancel_before_execution(callback: Any, *args: Any, **kwargs: Any) -> Any:
        if callback == app._on_before_tool_execution:
            assert manager.log[-1].content == reply.content
            if answered:
                # Results already committed before an interrupt must not be duplicated.
                for call_id in ("call_1", "call_2"):
                    manager.append(Message("system", "completed", call_id=call_id))
            # Inject into the worker, not the UI event handler: this is the
            # same boundary action_interrupt can reach while waiting for UI.
            raise KeyboardInterrupt
        return call_from_thread(callback, *args, **kwargs)

    monkeypatch.setattr(app, "call_from_thread", cancel_before_execution)
    monkeypatch.setattr(app, "_on_step_message", displayed.append)
    async with app.run_test():
        await asyncio.to_thread(app._generation_body)
        assert not app._in_step
        assert app._terminal_outcome == "idle"
        assert [m.content for m in displayed if m.role == "assistant"] == [
            reply.content
        ]
        assert [m.call_id for m in manager.log if m.call_id] == ["call_1", "call_2"]
        assert sum(m.content == INTERRUPT_CONTENT for m in manager.log) == 1
        assert displayed[-1].content == INTERRUPT_CONTENT
        if not answered:
            assert [m.call_id for m in displayed if m.call_id] == ["call_1", "call_2"]
        manager.append(Message("user", "continue"))
        reloaded = LogManager.load(manager.logdir, lock=False)
        assert [m.call_id for m in reloaded.log if m.call_id] == ["call_1", "call_2"]
        assert reloaded.log[-1].content == "continue"


@pytest.mark.parametrize("answered", [False, True])
def test_tui_resume_pairs_crashed_tool_call_before_accepting_prompt(
    tmp_path: Path, answered: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Repair saved native calls before a new user prompt hides the trailing step."""
    messages = [
        Message("user", "work"),
        Message(
            "assistant",
            '@shell(call_1): {"command": "sleep 99"}',
            metadata={"tool_format": "tool"},
        ),
    ]
    if answered:
        messages.append(Message("system", "completed", call_id="call_1"))
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)

    capsys.readouterr()
    GptmeApp(manager, workspace=tmp_path, tool_format="tool")
    # Construction precedes on_mount's stdout redirection. Recovery belongs
    # in the transcript/UI, not as stray output on the raw terminal.
    assert capsys.readouterr().out == ""

    results = [m for m in manager.log if m.call_id == "call_1"]
    assert len(results) == 1
    assert results[0].role == "system"
    if answered:
        assert len(manager.log) == 3
        assert results[0].content == "completed"
    else:
        from gptme.constants import INTERRUPT_CONTENT

        assert "interrupted" in results[0].content
        assert manager.log[-1].content == INTERRUPT_CONTENT
        reloaded = LogManager.load(manager.logdir, lock=False)
        assert reloaded.log[-2].call_id == "call_1"
        assert reloaded.log[-1].content == INTERRUPT_CONTENT
        # Reopening the same conversation must not synthesize duplicate results.
        GptmeApp(reloaded, workspace=tmp_path, tool_format="tool")
        assert len(reloaded.log) == 4


@pytest.mark.asyncio
async def test_tool_internal_interrupt_returns_tui_to_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The executor's caught interrupt must stop the TUI without a step cap."""
    from gptme.chat import _should_prompt_for_input
    from gptme.constants import INTERRUPT_CONTENT
    from gptme.tools import ToolUse, init_tools
    from gptme.tools.base import set_tool_format

    init_tools(allowlist=["shell"])
    set_tool_format("tool")
    manager = LogManager(
        [Message("user", "work")], logdir=tmp_path / "conversation", lock=False
    )
    app = GptmeApp(manager, workspace=tmp_path, tool_format="tool")
    reply = Message(
        "assistant",
        '@shell(call_1): {"command": "sleep 99"}\n@shell(call_2): {"command": "pwd"}',
        metadata={"tool_format": "tool"},
    )
    replies = 0

    def reply_once(*args: Any, **kwargs: Any) -> Message:
        nonlocal replies
        replies += 1
        assert replies == 1, "Tool interruption must not generate another reply"
        return reply

    def interrupted_tool(self: ToolUse, **kwargs: Any) -> Iterator[Message]:
        raise KeyboardInterrupt
        yield

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "reply", reply_once)
    monkeypatch.setattr(ToolUse, "execute", interrupted_tool)
    monkeypatch.setattr("gptme.tui.app.trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr("gptme.tui.app.maybe_start_auto_naming", lambda *a: None)
    monkeypatch.setattr(app, "_restore_terminal", lambda: None)
    monkeypatch.delenv("GPTME_MAX_STEPS", raising=False)
    async with app.run_test():
        await asyncio.to_thread(app._generation_body)
        assert replies == 1
        assert app._terminal_outcome == "idle"
        assert _should_prompt_for_input(manager.log)
        assert [m.call_id for m in manager.log if m.call_id] == ["call_1", "call_2"]
        assert manager.log[-1].content == INTERRUPT_CONTENT
        assert manager.log[-1].call_id is None
        assert _should_prompt_for_input(LogManager.load(manager.logdir, lock=False).log)
