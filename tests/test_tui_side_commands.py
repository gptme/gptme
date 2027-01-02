"""Commands that run beside a turn in the TUI (gptme/gptme#7707)."""

import json
import sys
import threading
from collections import OrderedDict
from contextvars import copy_context
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx2
import openai
import pytest

pytest.importorskip("textual")

from textual.widgets import Static

from gptme.commands.side import SIDE_COMMANDS, run_side_command
from gptme.llm.models import get_model
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.base import ToolUse
from gptme.tui.app import (
    AssistantMessage,
    ChatInput,
    GptmeApp,
    InfoMessage,
    SystemMessage,
    _RunningTool,
)

if TYPE_CHECKING:
    from textual.widget import Widget

LOG = [
    Message("system", "You are a helpful assistant."),
    Message("user", "Refactor parser.py"),
    Message("assistant", 'On it.\n@shell(call-1): {"command": "sleep 60"}'),
]


@pytest.fixture()
def manager(tmp_path):
    manager = LogManager(list(LOG), logdir=tmp_path / "conv", lock=False)
    manager.write()
    return manager


def infos(app: GptmeApp) -> str:
    return "\n".join(str(w.render()) for w in app.query(InfoMessage))


async def submit(app, pilot, text: str) -> None:
    app.query_one("#input", ChatInput).text = text
    await pilot.press("enter")
    await pilot.pause()


async def wait_for(pilot, condition) -> None:
    for _ in range(200):
        if condition():
            return
        await pilot.pause(0.02)
    raise AssertionError("timed out")


@pytest.mark.parametrize("name", sorted(SIDE_COMMANDS))
def test_side_command_only_reads_the_log(manager, name, capsys):
    before_file = manager.logfile.read_bytes()
    stdout = sys.stdout
    with (
        patch("gptme.llm.models.get_default_model", return_value=None),
        patch("gptme.tools.has_tool", return_value=True),
    ):
        assert run_side_command(f"/{name}", manager).strip()
    assert [m.content for m in manager.log] == [m.content for m in LOG]
    assert manager.logfile.read_bytes() == before_file
    assert sys.stdout is stdout
    assert capsys.readouterr().out == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("/context", "Token Usage by Role"),
        ("/help", "/undo"),
        ("/tokens", "No cost data available"),
    ],
)
async def test_command_runs_while_generating(tmp_path, manager, command, expected):
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.generating = True
        state = app.state
        app._flow_prev = "step"  # a tool call waits for its result
        await submit(app, pilot, command)
        await wait_for(pilot, lambda: expected in infos(app))
        assert app.generating  # the turn goes on
        assert app.state == state
        assert app._flow_prev == "step"
        # the next step is below the output: it shows the agent's name again
        after, later = Static(), Static()
        app._place_in_turn(after, "step")
        app._place_in_turn(later, "step")
        assert not after.has_class("turn-step")
        assert later.has_class("turn-step")
        assert not app.prompt_queue
        assert len(manager.log) == len(LOG)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["placeholder", "unmatched_result"])
async def test_new_tool_line_after_side_answer_is_separate(
    tmp_path: Path, manager: LogManager, kind: str
) -> None:
    app = GptmeApp(manager, workspace=tmp_path, tool_format="tool")
    async with app.run_test() as pilot:
        await app.wait_rendered()
        app._begin_stream()
        app._on_stream_token('Working.\n@shell(next): {"command": "echo next"}')
        app._show_beside_turn("/btw why?\n\nHere is why.", False)
        app._on_tool_start(
            _RunningTool.from_tool_use(ToolUse("shell", [], "echo next"))
        )
        line: Widget | None
        if kind == "placeholder":
            line = app._tool_placeholder
        else:
            app._show_message(
                Message("system", "Unmatched result", metadata={"tool_call": 9})
            )
            line = app.query(SystemMessage).last()
        await app.wait_rendered()
        await pilot.pause()
        assert line is not None
        assert line.parent is app.query_one("#chat")
        assert not line.has_class("turn-result")
        if kind == "placeholder":
            assert line.query_one(".role").display
        assert line.region.y >= app.query(InfoMessage).last().region.bottom

        # A real result still belongs to the call above the side answer.
        step = app.query(AssistantMessage).last()
        app._show_message(Message("system", "Matched result", call_id="next"))
        await app.wait_rendered()
        result = next(
            result
            for result in app.query(SystemMessage)
            if result.content == "Matched result"
        )
        assert result.parent is step.result_slots[0]
        assert result.has_class("turn-result")
        app._begin_stream()
        assert app._stream_widget is not None
        assert not app._stream_widget.has_class("turn-step")


@pytest.mark.asyncio
async def test_btw_answers_while_the_turn_appends(tmp_path, manager):
    """The usual path would take back the turn's newest message instead."""
    app = GptmeApp(manager, workspace=tmp_path)
    asked, answer = threading.Event(), threading.Event()
    sent: list[Message] = []

    def reply(msgs, *args, **kwargs):
        sent.extend(msgs)
        asked.set()
        assert answer.wait(10)
        return Message("assistant", "It is **parser.py**.")

    async with app.run_test() as pilot:
        await pilot.pause()
        app.generating = True
        with (
            patch(
                "gptme.llm.models.get_default_model",
                return_value=get_model("openai/gpt-4o"),
            ),
            patch("gptme.llm.reply", side_effect=reply),
        ):
            await submit(app, pilot, "/btw which\nfile?")
            await wait_for(pilot, asked.is_set)
            manager.append(Message("system", "tool result", quiet=True))
            answer.set()
            await wait_for(pilot, lambda: "It is **parser.py**." in infos(app))
        assert sent[-1].content.endswith("Side question: which\nfile?")
        assert "/btw which" in infos(app)
        assert [m.content for m in manager.log] == [
            *(m.content for m in LOG),
            "tool result",
        ]


@pytest.mark.parametrize("attempts", [1, 2])
@pytest.mark.parametrize("expired", [False, True])
def test_btw_has_its_own_request_allowance(
    manager: LogManager, monkeypatch: pytest.MonkeyPatch, attempts: int, expired: bool
) -> None:
    from gptme.llm import recovery

    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", str(attempts))
    monkeypatch.setattr(
        "gptme.llm.models.get_default_model", lambda: get_model("openai/gpt-4o")
    )
    budgets: list[recovery.RecoveryBudget] = []

    def send() -> Message:
        recovery.reserve_recovery_request()
        budget = recovery.get_recovery_budget()
        assert budget is not None
        budgets.append(budget)
        return Message("assistant", "Independent answer")

    def reply(*args: object, **kwargs: object) -> Message:
        return recovery.recover_generation(send)

    monkeypatch.setattr("gptme.llm.reply", reply)

    def main_request() -> str:
        recovery.reserve_recovery_request()
        main = recovery.get_recovery_budget()
        assert main is not None
        if expired:
            main.deadline = 0  # a continuously streaming reply can outlive it
        # The TUI copies the live turn's context for the side thread.
        answer = copy_context().run(run_side_command, "/btw why?", manager)
        assert recovery.get_recovery_budget() is main
        assert main.requests == 1
        assert budgets[0] is not main
        assert budgets[0].requests == budgets[0].attempts == 1
        if expired:
            assert budgets[0].deadline > main.deadline
        return answer

    assert recovery.recover_generation(main_request) == "Independent answer"


@pytest.mark.asyncio
async def test_failed_side_command_is_reported(tmp_path, manager):
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.generating = True
        with patch("gptme.tui.app.run_side_command", side_effect=OSError("offline")):
            await submit(app, pilot, "/btw hi")
            await wait_for(pilot, lambda: "Command failed: offline" in infos(app))


@pytest.mark.asyncio
async def test_refused_key_in_a_command_is_explained(tmp_path, manager):
    refused = openai.AuthenticationError(
        "User not found",
        response=httpx2.Response(401, request=httpx2.Request("POST", "http://x")),
        body=None,
    )
    model = get_model("openrouter/some/model")
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        with (
            patch("gptme.llm.get_default_model_summary", return_value=model),
            patch("gptme.llm._chat_complete", side_effect=refused),
        ):
            await submit(app, pilot, "/summarize")
            await wait_for(
                pilot,
                lambda: "Command failed: openrouter rejected the API key" in infos(app),
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/undo", "/exit"])
async def test_other_commands_still_wait(tmp_path, manager, command):
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.generating = True
        await submit(app, pilot, command)
        assert f"{command} can't run while the agent is working" in infos(app)
        assert "/btw" in infos(app)
        assert len(manager.log) == len(LOG)


@pytest.mark.asyncio
async def test_feedback_gives_a_link_during_a_turn(tmp_path, manager, monkeypatch):
    monkeypatch.setenv("GPTME_FEEDBACK_POSTHOG_KEY", "phc_test")
    monkeypatch.setattr("gptme.tools.has_tool", lambda name: True)
    monkeypatch.setattr("gptme.dirs.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("gptme.tools.feedback._offered", OrderedDict())
    monkeypatch.setattr("gptme.tools.feedback._step_offered", OrderedDict())
    sent: list[int] = []
    monkeypatch.setattr(
        "gptme.tools.feedback.PostHogSink.send", lambda self, payload: sent.append(1)
    )
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.generating = True
        app._set_state("awaiting confirmation")  # the turn has its own dialog
        await submit(app, pilot, "/feedback title: Too slow\nIt takes a minute.")
        await wait_for(pilot, lambda: "github.com/gptme/gptme/issues/new" in infos(app))
        assert "nothing was sent" in infos(app)
        assert not sent
        assert len(app.screen_stack) == 1
        assert app.state == "awaiting confirmation"
        assert len(manager.log) == len(LOG)


def test_btw_during_a_tool_call_sends_no_unanswered_native_call(manager):
    """Providers refuse a native call without its result; this one has none yet."""
    from gptme.llm import llm_anthropic, llm_openai
    from gptme.tools import get_tool, init_tools

    init_tools(["shell"])
    shell = get_tool("shell")
    assert shell
    with (
        patch(
            "gptme.llm.models.get_default_model",
            return_value=get_model("openai/gpt-4o"),
        ),
        patch("gptme.llm.reply", return_value=Message("assistant", "ok")) as reply,
    ):
        run_side_command("/btw why?", manager)
    msgs, tools = reply.call_args.args[0], reply.call_args.kwargs["tools"]

    def payloads(tools) -> str:
        return json.dumps(
            [
                llm_anthropic._prepare_messages_for_api(msgs, tools)[0],
                llm_openai._prepare_messages_for_api(msgs, "openai/gpt-4o", tools)[0],
            ]
        )

    assert "sleep 60" in payloads(tools)
    assert '"tool_use"' not in payloads(tools)
    assert '"tool_calls"' not in payloads(tools)
    # the same log does hold such a call for a request that offers tools
    assert '"tool_use"' in payloads([shell])
    assert '"tool_calls"' in payloads([shell])
