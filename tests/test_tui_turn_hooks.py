"""The TUI compacts, runs end-of-turn hooks and shows command output as `gptme` does."""

import asyncio
import importlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from pathlib import Path
from threading import Event

import pytest

pytest.importorskip("textual")

from click.testing import CliRunner
from textual.screen import Screen

from gptme.chat import _should_prompt_for_input
from gptme.config import setup_config_from_cli
from gptme.constants import DECLINED_CONTENT
from gptme.hooks import HookType, register_hook, unregister_hook
from gptme.init import init
from gptme.llm.models import set_default_model
from gptme.logmanager import LogManager
from gptme.message import Message, get_output_format, set_output_format
from gptme.tools import init_tools
from gptme.tools.complete import SessionCompleteException
from gptme.tui import app as tui_app
from gptme.tui.app import (
    AssistantMessage,
    ChatInput,
    GptmeApp,
    UserMessage,
)


@pytest.fixture
def make_app(tmp_path, monkeypatch):
    # the auto-naming thread would outlive a test that ends right after a turn
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"),
        "try_auto_name",
        lambda *args, **kwargs: None,
    )
    init(
        "mock/echo", interactive=True, tool_allowlist=["shell"], tool_format="markdown"
    )
    set_default_model("mock/echo")
    init_tools(["shell"])
    before = get_output_format()
    set_output_format("quiet")
    yield lambda msgs=(): GptmeApp(
        LogManager(list(msgs), logdir=tmp_path / "conv", lock=False),
        tool_format="markdown",
        workspace=tmp_path,
    )
    set_output_format(before)


@pytest.fixture
def hook():
    added = []

    def add(kind: HookType, func):
        register_hook(f"test.{kind.name}", kind, func)
        added.append((f"test.{kind.name}", kind))

    yield add
    for name, kind in added:
        unregister_hook(name, kind)


async def _until(pilot, condition):
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)
        await pilot.pause()


async def _send(app, pilot, text: str) -> None:
    app.query_one("#input", ChatInput).text = text
    await pilot.press("enter")


def _screen(app: GptmeApp) -> str:
    return "\n".join(
        "".join(segment.text for segment in strip)
        for strip in app.screen._compositor.render_strips()
    )


def _replies(app: GptmeApp) -> list[str]:
    return [m.content for m in app.manager.log if m.role == "assistant"]


@pytest.mark.asyncio
async def test_hooks_run_and_their_messages_show(make_app, hook):
    calls = []

    def say(kind):
        def run(manager, **kwargs):
            calls.append(kind)
            # like a hook that only informs: nothing for the model to answer
            yield Message("system", f"from {kind}", metadata={"context_only": True})

        return run

    for kind in (HookType.TURN_PRE, HookType.STEP_POST, HookType.TURN_POST):
        hook(kind, say(kind.name))
    app = make_app()
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: not app.generating and _replies(app))
        await pilot.pause()
        screen = _screen(app)
    assert calls == ["TURN_PRE", "STEP_POST", "TURN_POST"]
    for kind in calls:
        assert f"from {kind}" in screen
    assert len(_replies(app)) == 1


@pytest.mark.asyncio
async def test_model_gets_to_fix_failed_checks(make_app, hook):
    failures = iter(["2 checks failed"])

    def check(manager, **kwargs):
        for failure in failures:
            yield Message("system", failure)

    hook(HookType.TURN_POST, check)
    app = make_app()
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: not app.generating and _replies(app))
    roles = [m.role for m in app.manager.log]
    assert roles == ["user", "assistant", "system", "assistant"]


@pytest.mark.asyncio
async def test_ctrl_c_stops_a_slow_hook(make_app, hook):
    started = []

    def slow(manager, **kwargs):
        started.append(1)
        for _ in range(500):
            time.sleep(0.01)
        yield Message("system", "never")

    hook(HookType.TURN_POST, slow)
    app = make_app()
    async with app.run_test() as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: started)
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: not app.generating)
        assert app.state == "idle"
    assert started == [1]
    assert app.manager.log[-1].content == "Interrupted by user"


@pytest.mark.asyncio
async def test_ctrl_c_in_a_step_hook_skips_compaction(make_app, hook, monkeypatch):
    """One Ctrl+C: no compaction, which can call the model, but the checks run."""
    started, compacted, posts = [], [], []

    def slow(manager, **kwargs):
        started.append(1)
        for _ in range(500):
            time.sleep(0.01)
        yield from ()

    def check(manager, interrupted=False):
        posts.append(interrupted)
        yield Message("system", "1 check failed")

    hook(HookType.STEP_POST, slow)
    hook(HookType.TURN_POST, check)

    def compact(manager):
        compacted.append(1)
        return False

    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "_run_post_tool_compaction", compact
    )
    app = make_app()
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: started)
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: not app.generating)
        assert app.state == "idle"
        assert "1 check failed" in _screen(app)
    assert not compacted
    assert posts == [True]
    assert len(_replies(app)) == 1  # the failed check doesn't start the model again
    assert [m.content for m in app.manager.log][-2:] == [
        "Interrupted by user",
        "1 check failed",
    ]


@pytest.mark.parametrize(
    "when", ["before the step", "after its last message", "after a look-alike result"]
)
@pytest.mark.asyncio
async def test_ctrl_c_between_steps_is_saved(make_app, hook, monkeypatch, when):
    """Nothing runs that it could stop, but a resume must not go on by itself."""
    app = make_app()
    posts = []

    def interrupt(manager, **kwargs):
        if when == "before the step":
            app._interrupt_event.set()
        yield from ()

    def check(manager, interrupted=False):
        posts.append(interrupted)
        yield Message("system", "1 check failed")

    def one_tool(*args, **kwargs):
        yield Message("assistant", "```shell\necho hi\n```")
        if when == "after a look-alike result":
            # a native tool's result with the marker's text is not the marker
            yield Message("system", "Interrupted by user", call_id="c1")
        else:
            yield Message("system", "hi")
        app._interrupt_event.set()

    hook(HookType.STEP_PRE, interrupt)
    hook(HookType.TURN_POST, check)
    monkeypatch.setattr("gptme.tui.app.step", one_tool)
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: posts and not app.generating)
        assert "Interrupted by user" in _screen(app)
    assert posts == [True]
    assert [m.content for m in app.manager.log][-2:] == [
        "Interrupted by user",
        "1 check failed",
    ]
    assert _should_prompt_for_input(app.manager.log, app.manager)


@pytest.mark.parametrize("when", ["step", "step hook", "between steps"])
@pytest.mark.asyncio
async def test_second_ctrl_c_before_checks_does_not_get_lost(
    make_app, hook, monkeypatch, when
):
    """The worker is showing the first stop; another key must skip the checks."""
    app = make_app()
    started, showing_marker, release = Event(), Event(), Event()
    posts = []
    call_from_thread = app.call_from_thread

    def hold_marker(callback, *args, **kwargs):
        if (
            callback == app._on_step_message
            and args[0].content == "Interrupted by user"
        ):
            showing_marker.set()
            assert release.wait(20), "test did not release marker rendering"
        return call_from_thread(callback, *args, **kwargs)

    def slow(*args, **kwargs):
        started.set()
        for _ in range(500):
            time.sleep(0.01)
        yield from ()

    def interrupt_between_steps(manager, **kwargs):
        app.call_from_thread(app.action_interrupt)
        yield from ()

    def check(manager, **kwargs):
        posts.append(1)
        yield from ()

    monkeypatch.setattr(app, "call_from_thread", hold_marker)
    if when == "step":
        monkeypatch.setattr("gptme.tui.app.step", slow)
    elif when == "step hook":
        hook(HookType.STEP_POST, slow)
    else:
        hook(HookType.STEP_PRE, interrupt_between_steps)
    hook(HookType.TURN_POST, check)
    async with app.run_test() as pilot:
        try:
            await _send(app, pilot, "hello")
            if when != "between steps":
                await _until(pilot, started.is_set)
                await pilot.press("ctrl+c")
            await _until(pilot, showing_marker.is_set)
            await pilot.press("ctrl+c")
        finally:
            release.set()
        await _until(pilot, lambda: not app.generating)
        assert app.state == "idle"
        assert posts == []
        assert [m.content for m in app.manager.log].count("Interrupted by user") == 1
        assert _should_prompt_for_input(app.manager.log, app.manager)

        # A new user turn resets the count: its first Ctrl+C still runs checks.
        unregister_hook("test.STEP_PRE", HookType.STEP_PRE)
        unregister_hook("test.STEP_POST", HookType.STEP_POST)
        monkeypatch.setattr("gptme.tui.app.step", slow)
        started.clear()
        await _send(app, pilot, "next turn")
        await _until(pilot, started.is_set)
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: not app.generating)
        assert posts == [1]
        assert [m.content for m in app.manager.log].count("Interrupted by user") == 2
        assert app.state == "idle"


@pytest.mark.asyncio
async def test_slow_first_ctrl_c_does_not_stop_the_checks(make_app, hook, monkeypatch):
    """The checks may start while the app still handles the key that ended the turn."""
    # the marker is there already, so the worker doesn't wait for the app to show it
    app = make_app([Message("user", "hi"), Message("system", "Interrupted by user")])
    waiting, checking = Event(), Event()
    finished = []
    set_state = app._set_state

    def slow_set_state(state, *args, **kwargs):
        if state == "interrupting…":
            assert checking.wait(10), "the checks didn't start"
        return set_state(state, *args, **kwargs)

    def wait_for_key(manager, **kwargs):
        waiting.set()
        assert app._interrupt_event.wait(10)
        yield from ()

    def check(manager, **kwargs):
        checking.set()
        for _ in range(50):
            time.sleep(0.01)
        finished.append(1)
        yield from ()

    monkeypatch.setattr(app, "_set_state", slow_set_state)
    hook(HookType.STEP_PRE, wait_for_key)
    hook(HookType.TURN_POST, check)
    async with app.run_test() as pilot:
        app._start_generation()
        await _until(pilot, waiting.is_set)
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: not app.generating)
        assert app.state == "idle"
    assert finished == [1]


@pytest.mark.asyncio
async def test_second_ctrl_c_stops_the_checks(make_app, hook, monkeypatch):
    started = []
    step_started = Event()

    def slow(manager, **kwargs):
        started.append(1)
        for _ in range(500):
            time.sleep(0.01)
        yield Message("system", "never")

    def interrupted_step(*args, **kwargs):
        step_started.set()
        for _ in range(500):
            time.sleep(0.01)
        yield from ()

    hook(HookType.TURN_POST, slow)
    monkeypatch.setattr("gptme.tui.app.step", interrupted_step)
    app = make_app()
    async with app.run_test() as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, step_started.is_set)
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: started)
        began = time.monotonic()
        await pilot.press("ctrl+c")
        await _until(pilot, lambda: not app.generating)
        assert time.monotonic() - began < 4
        assert app.state == "idle"
    assert started == [1]
    contents = [m.content for m in app.manager.log]
    assert "never" not in contents
    assert contents.count("Interrupted by user") == 1
    saved = (app.manager.logdir / "conversation.jsonl").read_text(encoding="utf-8")
    assert saved.count('"content": "Interrupted by user"') == 1


@pytest.mark.asyncio
async def test_inline_prints_what_a_compaction_adds(make_app, hook, monkeypatch):
    def compact(manager, **kwargs):
        if not manager.current_view:
            manager.create_view("short", [Message("assistant", "the summary")])
            manager.switch_view("short")
            yield Message("system", "compacted it", metadata={"context_only": True})

    hook(HookType.TURN_POST, compact)
    app = make_app()
    app.inline = True
    shown = []
    show = app._show_message

    def record(msg):
        shown.append(msg.content)
        show(msg)

    monkeypatch.setattr(app, "_show_message", record)
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: not app.generating and app.manager.current_view)
    assert shown.count("compacted it") == 1
    assert "the summary" not in shown


@pytest.mark.asyncio
async def test_long_conversation_is_compacted(make_app, monkeypatch, hook):
    """With the real compaction: the model writes a summary, then a view replaces the log."""
    monkeypatch.setattr(
        "gptme.tools.autocompact.hook.get_context_budget", lambda *a, **k: 3000
    )
    history = [
        Message(role, f"{i} " + "some words " * 500)
        for i in range(20)
        for role in ("user", "assistant")
    ]
    app = make_app([Message("system", "You are a bot"), *history])
    started, release = Event(), Event()

    def pause_after_compaction(manager, **kwargs):
        assert manager.current_view
        started.set()
        assert release.wait(20), "test did not release the end-of-turn hook"
        yield from ()

    hook(HookType.TURN_POST, pause_after_compaction)
    async with app.run_test(size=(100, 40)) as pilot:
        try:
            await _send(app, pilot, "hello")
            await _until(pilot, started.is_set)
            assert app.generating  # inspect before _generation_done can rebuild
            await pilot.pause()
            shown = [w.content for w in app.query(AssistantMessage)]
            assert len(app.manager.log) < len(history)
            assert len(shown) < 20  # the screen follows the compacted log live
        finally:
            release.set()
            await _until(pilot, lambda: not app.generating)


@pytest.fixture
def compact_after_tool(make_app, hook):
    """An app whose next prompt switches to a compacted view once ``go`` is set."""
    go = Event()

    def switch(manager, **kwargs):
        if not manager.current_view:
            assert go.wait(20), "test did not release the hook"
            view = [Message("system", "You are a bot")] + [
                Message("assistant", f"compacted {i}\n\n- a\n- b") for i in range(30)
            ]
            manager.create_view("short", view)
            manager.switch_view("short")
        yield from ()

    hook(HookType.STEP_POST, switch)
    history = [
        Message(role, f"original {i}\n\n" + "some words " * 100)
        for i in range(20)
        for role in ("user", "assistant")
    ]
    yield make_app([Message("system", "You are a bot"), *history]), go
    go.set()


def _shown(app: GptmeApp, text: str) -> list[str]:
    return [w.content for w in app.query(AssistantMessage) if text in w.content]


@pytest.mark.asyncio
async def test_compaction_leaves_the_history_you_are_reading(compact_after_tool):
    """Scrolled up, the chat stays as it is until you are back at the end."""
    app, go = compact_after_tool
    async with app.run_test(size=(100, 40)) as pilot:
        chat = app.query_one("#chat")
        await _until(pilot, lambda: chat.is_anchored and chat.scroll_y > 100)
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: app.generating)
        chat.scroll_to(y=100, animate=False, immediate=True)
        await pilot.pause()
        before = _screen(app).splitlines()[:20]
        assert "some words" in "".join(before)
        go.set()
        await _until(pilot, lambda: not app.generating)
        await pilot.pause()
        assert app.manager.current_view == "short"
        assert chat.scroll_y == 100
        assert _screen(app).splitlines()[:20] == before

        chat.scroll_end(animate=False, immediate=True)
        await _until(pilot, lambda: _shown(app, "compacted"))
        assert not _shown(app, "original")


@pytest.mark.asyncio
async def test_compaction_drawn_after_scrolling_back_is_not_drawn_twice(
    compact_after_tool, hook, monkeypatch
):
    """Scrolled up at the step, back at the end by the turn's hooks: one draw."""
    app, go = compact_after_tool
    at_turn_end, release = Event(), Event()

    def hold(manager, **kwargs):
        at_turn_end.set()
        assert release.wait(20), "test did not release the end-of-turn hook"
        yield from ()

    hook(HookType.TURN_POST, hold)
    rebuilds = 0
    real_rebuild = GptmeApp._rebuild_chat

    def rebuild(self):
        nonlocal rebuilds
        rebuilds += 1
        real_rebuild(self)

    monkeypatch.setattr(GptmeApp, "_rebuild_chat", rebuild)
    async with app.run_test(size=(100, 40)) as pilot:
        chat = app.query_one("#chat")
        await _until(pilot, lambda: chat.is_anchored and chat.scroll_y > 100)
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: app.generating)
        chat.scroll_to(y=100, animate=False, immediate=True)
        await pilot.pause()
        go.set()
        try:
            await _until(pilot, at_turn_end.is_set)  # the step's redraw waited
            assert app._rebuild_pending
            chat.scroll_end(animate=False, immediate=True)
            await pilot.pause()
        finally:
            release.set()
        await _until(pilot, lambda: not app.generating)
        await _until(pilot, lambda: len(_shown(app, "compacted")) == 30)
        assert not app._rebuild_pending
        assert rebuilds == 0


@pytest.mark.asyncio
async def test_earlier_messages_line_stays_above_queued_prompts(
    compact_after_tool, hook, monkeypatch
):
    """A compacted chat longer than the limit keeps its "not shown" line on top."""
    monkeypatch.setattr(tui_app, "MAX_INITIAL_MESSAGES", 10)
    app, go = compact_after_tool
    at_turn_end, release = Event(), Event()

    def hold(manager, **kwargs):
        at_turn_end.set()
        assert release.wait(20), "test did not release the end-of-turn hook"
        yield from ()

    hook(HookType.TURN_POST, hold)
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: app.generating)
        await _send(app, pilot, "queued while it compacts")
        await _until(pilot, lambda: app._queued_widgets)
        go.set()
        try:
            await _until(pilot, at_turn_end.is_set)
            await _until(pilot, lambda: len(_shown(app, "compacted")) == 10)
            children = list(app.query_one("#chat").children)
            notice = next(
                i
                for i, w in enumerate(children)
                if "earlier messages not shown" in str(w.render())
            )
            queued = children.index(app._queued_widgets[0])
            shown = [
                i for i, w in enumerate(children) if isinstance(w, AssistantMessage)
            ]
            assert notice < min(shown)
            assert queued > max(shown)
        finally:
            release.set()
        await _until(pilot, lambda: not app.generating and not app.prompt_queue)
        await _until(
            pilot,
            lambda: (
                not app.generating
                and any("queued while" in m.content for m in app.manager.log)
            ),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_compaction_inside_a_step_is_shown(make_app, monkeypatch, fails):
    """A step compacts by itself to recover from a context overflow."""
    real = tui_app.step

    def compacting_step(log, *args, **kwargs):
        app.manager.create_view("short", [Message("assistant", "compacted")])
        app.manager.switch_view("short")
        if fails:
            raise RuntimeError("provider down")
        yield from real(log, *args, **kwargs)

    monkeypatch.setattr(tui_app, "step", compacting_step)
    app = make_app([Message("user", "hi"), Message("assistant", "original")])
    async with app.run_test(size=(100, 40)) as pilot:
        await _until(pilot, lambda: _shown(app, "original"))
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: _shown(app, "compacted") and not app.generating)
        assert not _shown(app, "original")
        if fails:
            await _until(pilot, lambda: "provider down" in _screen(app))


@pytest.mark.asyncio
async def test_step_limit_with_failed_checks_is_not_done(make_app, monkeypatch, hook):
    monkeypatch.setenv("GPTME_MAX_STEPS", "1")

    def checks(manager, **kwargs):
        yield Message("system", "2 checks failed")

    hook(HookType.TURN_POST, checks)
    app = make_app()
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: _replies(app) and not app.generating)
        assert app.manager.log[-1].content == "2 checks failed"
        assert app._terminal_outcome == "idle"


@pytest.mark.asyncio
async def test_step_limit_during_compaction_is_not_done(make_app, monkeypatch):
    """The limit stops the turn before the summary that compaction asked for."""
    monkeypatch.setattr(
        "gptme.tools.autocompact.hook.get_context_budget", lambda *a, **k: 3000
    )
    monkeypatch.setenv("GPTME_MAX_STEPS", "1")
    history = [
        Message(role, f"{i} " + "some words " * 500)
        for i in range(20)
        for role in ("user", "assistant")
    ]
    app = make_app([Message("system", "You are a bot"), *history])
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: len(_replies(app)) > 20 and not app.generating)
        asked = app.manager.log[-1].metadata or {}
        assert "compaction_checkpoint_view" in asked
        assert app._terminal_outcome == "idle"


@pytest.mark.asyncio
async def test_typing_shows_while_a_compacted_chat_is_drawn(
    compact_after_tool, monkeypatch
):
    """The chat is drawn in parts, the screen after each, and queued prompts stay."""
    app, go = compact_after_tool
    paints = 0
    drawn = []
    real_paint, real_render = Screen._compositor_refresh, GptmeApp._render_messages

    def paint(self):
        nonlocal paints
        paints += 1
        real_paint(self)

    def render(self, msgs):
        if self.generating:
            drawn.append((len(msgs), paints, len(_shown(self, "compacted"))))
        return real_render(self, msgs)

    monkeypatch.setattr(Screen, "_compositor_refresh", paint)
    monkeypatch.setattr(GptmeApp, "_render_messages", render)
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: app.generating)
        await _send(app, pilot, "queued while it compacts")
        await _until(pilot, lambda: app._queued_widgets)
        go.set()
        await _until(pilot, lambda: not app.generating and not app.prompt_queue)
        assert len(drawn) > 3
        assert all(count <= 5 for count, _, _ in drawn)
        painted = [count for _, count, _ in drawn]
        assert all(a < b for a, b in zip(painted, painted[1:])), painted
        assert [shown for _, _, shown in drawn] == sorted(s for _, _, s in drawn)
        assert len(_shown(app, "compacted")) == 30
        assert not _shown(app, "original")
        prompts = [w for w in app.query(UserMessage) if "queued while" in w.content]
        assert len(prompts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/summarize", "/replay last", "/replay all"])
async def test_command_output_is_shown(make_app, monkeypatch, command):
    monkeypatch.setattr(
        "gptme.llm.summarize", lambda msgs: Message("system", "THE OUTPUT")
    )
    monkeypatch.setattr(
        "gptme.tools.execute_msg", lambda msg: [Message("system", "THE OUTPUT")]
    )
    app = make_app([Message("user", "x"), Message("assistant", "```shell\nls\n```")])
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, command)
        await _until(pilot, lambda: not app.generating)
        await pilot.pause(0.1)
        assert "THE OUTPUT" in _screen(app)
        assert app._chat_ctx.run(get_output_format) == "quiet"


@pytest.mark.parametrize("command", ["/summarize", "/replay last", "/replay all"])
@pytest.mark.parametrize("output_format", ["quiet", "text"])
def test_command_output_respects_thread_output_format(
    make_app, monkeypatch, capsys, command, output_format
):
    """Use the subagent caller's user-command path in its own quiet context."""
    from gptme.commands import execute_cmd

    monkeypatch.setattr(
        "gptme.llm.summarize", lambda msgs: Message("system", "THE OUTPUT")
    )
    monkeypatch.setattr(
        "gptme.tools.execute_msg", lambda msg: [Message("system", "THE OUTPUT")]
    )
    manager = make_app(
        [Message("user", "x"), Message("assistant", "```shell\nls\n```")]
    ).manager
    msg = Message("user", command)
    manager.append(msg)
    capsys.readouterr()

    def run():
        set_output_format(output_format)
        assert execute_cmd(msg, manager)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(copy_context().run, run).result()
    assert ("THE OUTPUT" in capsys.readouterr().out) == (output_format == "text")
    assert get_output_format() == "quiet"  # child did not change the parent


@pytest.mark.parametrize("fork", [True, False])
def test_exit_names_the_conversation_you_are_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fork: bool
) -> None:
    from gptme.tui import main as tui_main

    logs = tmp_path / "logs"
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs))
    monkeypatch.chdir(tmp_path)
    setup_config_from_cli(
        workspace=tmp_path, logdir=logs / "conv", model="openai/gpt-4o"
    )
    (logs / "conv/conversation.jsonl").write_text('{"role":"user","content":"hello"}\n')
    for name in ("init", "init_logging", "set_output_format"):
        monkeypatch.setattr(tui_main, name, lambda *args, **kwargs: None)
    finished = []
    monkeypatch.setattr(
        tui_main, "_finish_session", lambda app, name: finished.append(name)
    )
    monkeypatch.setattr(tui_main, "_quiet_sigint_during_shutdown", nullcontext)
    monkeypatch.setattr(
        GptmeApp, "run", lambda self, **kw: fork and self.manager.fork("forked")
    )
    result = CliRunner().invoke(tui_main.main, ["--resume", "conv"])
    assert result.exit_code == 0, result.output
    name = "forked" if fork else "conv"
    assert finished == [name]  # /restart reopens this one
    assert f"gptme-tui -n {name} " in result.output
    assert os.path.isdir(logs / name)


@pytest.mark.asyncio
async def test_checks_run_after_a_declined_tool(make_app, hook, monkeypatch):
    calls = []

    def check(manager, **kwargs):
        calls.append("post")
        yield from ()

    hook(HookType.TURN_POST, check)
    monkeypatch.setattr(
        "gptme.tui.app.step",
        lambda *args, **kwargs: iter([Message("system", DECLINED_CONTENT)]),
    )
    app = make_app()
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "run a tool")
        await _until(pilot, lambda: not app.generating and len(app.manager.log) == 2)
    assert calls == ["post"]


@pytest.mark.asyncio
async def test_a_hook_that_ends_the_session_runs_once(make_app, hook):
    calls = []

    def end(manager, **kwargs):
        calls.append("post")
        raise SessionCompleteException("done")
        yield

    hook(HookType.TURN_POST, end)
    app = make_app()
    async with app.run_test(size=(100, 40)) as pilot:
        await _send(app, pilot, "hello")
        await _until(pilot, lambda: not app.generating and _replies(app))
        await pilot.pause()
        assert "Session marked complete." in _screen(app)
    assert calls == ["post"]
