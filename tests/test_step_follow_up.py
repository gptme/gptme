"""StepFollowUp: compaction between steps, and the CLI and TUI ending turns alike."""

import asyncio
import importlib
import threading
import time
from collections.abc import Callable

import pytest

from gptme.constants import DECLINED_CONTENT, INTERRUPT_CONTENT
from gptme.hooks import HookType, register_hook, unregister_hook
from gptme.init import init
from gptme.llm.models import set_default_model
from gptme.logmanager import LogManager
from gptme.message import Message, get_output_format, set_output_format
from gptme.step_follow_up import StepFollowUp
from gptme.tools import init_tools
from gptme.tools.autocompact.hook import autocompact_hook
from gptme.util.interrupt import raise_in_thread

# `gptme.chat` is also a function, exported by the package
chat = importlib.import_module("gptme.chat")

CALL = "```shell\necho hi\n```"


@pytest.fixture
def make_manager(tmp_path, monkeypatch):
    monkeypatch.setattr("gptme.chat.try_auto_name", lambda *args, **kwargs: None)
    init(
        "mock/echo", interactive=True, tool_allowlist=["shell"], tool_format="markdown"
    )
    set_default_model("mock/echo")
    init_tools(["shell"])
    before = get_output_format()
    set_output_format("quiet")
    yield lambda msgs=(), name="conv": LogManager(
        list(msgs), logdir=tmp_path / name, lock=False
    )
    set_output_format(before)


def _checkpoint_request(pending: bool) -> Message:
    return Message(
        "user",
        "summarize",
        metadata={
            "compaction_checkpoint_view": "",
            "compaction_checkpoint_needs_continuation": pending,
        },
    )


@pytest.mark.parametrize(("reply", "expected"), [("done", False), (CALL, True)])
def test_goes_on_while_a_tool_was_called(make_manager, monkeypatch, reply, expected):
    monkeypatch.setattr("gptme.chat._run_post_tool_compaction", lambda m: False)
    manager = make_manager([Message("user", "hi"), Message("assistant", reply)])
    follow_up = StepFollowUp()
    follow_up.before_step(manager)
    follow_up.after_step(manager)
    assert not follow_up.compacting
    assert follow_up.goes_on(manager) is expected


@pytest.mark.parametrize("pending", [True, False])
def test_compaction_keeps_the_decision_from_before_it(
    make_manager, monkeypatch, pending
):
    def compact(manager):
        view = [Message("assistant", "the summary")]
        manager.create_view("short", view)
        manager.switch_view("short")
        return True

    monkeypatch.setattr("gptme.chat._run_post_tool_compaction", compact)
    msgs = [Message("user", "hi"), Message("assistant", CALL if pending else "done")]
    if pending:
        msgs.append(Message("system", "hi"))  # the result the model has yet to see
    manager = make_manager(msgs)
    follow_up = StepFollowUp()
    follow_up.after_step(manager)
    assert follow_up.compacting
    assert follow_up.goes_on(manager) is pending


@pytest.mark.parametrize("pending", [True, False])
@pytest.mark.parametrize("restarted", [True, False])
def test_checkpoint_turn_resumes_only_unfinished_work(
    make_manager, monkeypatch, pending, restarted
):
    def request(manager):
        manager.append(_checkpoint_request(pending))
        return False

    monkeypatch.setattr("gptme.chat._run_post_tool_compaction", request)
    manager = make_manager([Message("user", "hi"), Message("assistant", "done")])
    follow_up = StepFollowUp()
    follow_up.after_step(manager)
    assert follow_up.compacting
    assert follow_up.goes_on(manager)  # the model has to write the checkpoint

    if restarted:  # the request is in the log, so a new process picks it up
        follow_up = StepFollowUp()
    follow_up.before_step(manager)
    manager.append(Message("assistant", "the checkpoint"))
    monkeypatch.setattr("gptme.chat._run_post_tool_compaction", lambda m: True)
    follow_up.after_step(manager)
    assert follow_up.goes_on(manager) is pending


def test_no_compaction_after_an_interrupt(make_manager, monkeypatch):
    """It can call the model, which is what the user just stopped."""
    monkeypatch.setattr(
        "gptme.tools.autocompact.hook.get_default_model",
        lambda: pytest.fail("looked at the conversation"),
    )
    assert list(autocompact_hook(make_manager(), interrupted=True)) == []


def test_ctrl_c_does_not_split_installing_a_view(make_manager, monkeypatch):
    """Ctrl+C while the view is written waits until the view is in use."""
    monkeypatch.setattr(
        "gptme.tools.autocompact.hook.get_context_budget", lambda *a, **k: 3000
    )
    output = "\n".join(f"line {i} of a long output" for i in range(4000))
    manager = make_manager(
        [
            Message("system", "You are a bot"),
            Message("user", "hi"),
            Message("assistant", CALL),
            Message("system", output),
            *(
                Message(role, f"{i} some words")
                for i in range(10)
                for role in ("user", "assistant")
            ),
        ]
    )
    create_view = manager.create_view
    caught = []

    def interrupted_create(name, log):
        raise_in_thread(threading.get_ident(), KeyboardInterrupt)
        create_view(name, log)

    monkeypatch.setattr(manager, "create_view", interrupted_create)

    def run():
        try:
            list(autocompact_hook(manager))
        except KeyboardInterrupt:
            caught.append(True)

    from contextvars import copy_context

    thread = threading.Thread(target=copy_context().run, args=(run,))
    thread.start()
    thread.join(20)
    assert caught
    assert manager.current_view
    assert (manager.logdir / "views" / f"{manager.current_view}.jsonl").exists()


def _reply(*contents, interrupt=lambda: None):
    """A step() for each call in turn: messages to yield, or an error to raise.

    ``interrupt`` does what else a Ctrl+C does, just before it is raised.
    """
    steps = iter(contents)

    def step(*args, **kwargs):
        for item in next(steps):
            if isinstance(item, BaseException):
                interrupt()
                raise item
            yield item

    return step


SCENARIOS: dict[str, Callable[[], list[list[Message | BaseException]]]] = {
    "answer": lambda: [[Message("assistant", "done")]],
    "tool, then answer": lambda: [
        [Message("assistant", CALL), Message("system", "hi")],
        [Message("assistant", "done")],
    ],
    "declined": lambda: [
        [Message("assistant", CALL), Message("system", DECLINED_CONTENT)]
    ],
    "no reply": lambda: [[]],
    "ctrl+c": lambda: [[KeyboardInterrupt()]],
    "ctrl+c after a tool": lambda: [
        [Message("assistant", CALL), Message("system", "hi")],
        [KeyboardInterrupt()],
    ],
}


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_cli_and_tui_run_the_same_hooks(make_manager, monkeypatch, scenario):
    pytest.importorskip("textual")
    from gptme.tui.app import ChatInput, GptmeApp

    calls: list[str] = []
    kinds = (HookType.STEP_PRE, HookType.STEP_POST, HookType.TURN_POST)

    def record(kind):
        def run(manager, **kwargs):
            calls.append(kind.name)
            yield from ()

        return run

    for kind in kinds:
        register_hook(f"test.{kind.name}", kind, record(kind))
    try:
        manager = make_manager([Message("user", "hi")], "cli")
        monkeypatch.setattr(chat, "step", _reply(*SCENARIOS[scenario]()))
        chat._process_message_conversation(manager, True, "markdown", "mock/echo")
        cli, cli_log = calls[:], [(m.role, m.content) for m in manager.log]
        calls.clear()

        app = GptmeApp(make_manager(name="tui"), tool_format="markdown")
        monkeypatch.setattr(
            "gptme.tui.app.step",
            _reply(*SCENARIOS[scenario](), interrupt=app._interrupt_event.set),
        )

        async def drive():
            async with app.run_test() as pilot:
                app.query_one("#input", ChatInput).text = "hi"
                await pilot.press("enter")
                deadline = time.monotonic() + 20
                while app.generating or "TURN_POST" not in calls:
                    assert time.monotonic() < deadline, f"timed out: {calls}"
                    await asyncio.sleep(0.02)
                    await pilot.pause()

        asyncio.run(drive())
    finally:
        for kind in kinds:
            unregister_hook(f"test.{kind.name}", kind)
    assert calls == cli
    assert [(m.role, m.content) for m in app.manager.log] == cli_log
    assert (cli_log[-1][1] == INTERRUPT_CONTENT) == scenario.startswith("ctrl+c")
