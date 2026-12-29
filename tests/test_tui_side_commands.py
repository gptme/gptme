"""Commands that run beside a turn in the TUI (gptme/gptme#7707)."""

import sys
import threading
from collections import OrderedDict
from unittest.mock import patch

import pytest

pytest.importorskip("textual")

from textual.widgets import Static

from gptme.commands.side import SIDE_COMMANDS, run_side_command
from gptme.hooks.elicitation import ElicitationRequest, ElicitationResponse
from gptme.llm.models import get_model
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tui.app import ChatInput, ElicitScreen, GptmeApp, InfoMessage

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
        await submit(app, pilot, command)
        await wait_for(pilot, lambda: expected in infos(app))
        assert app.generating  # the turn goes on
        assert app.state == state
        assert not app.prompt_queue
        assert len(manager.log) == len(LOG)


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
async def test_command_that_changes_the_log_still_waits(tmp_path, manager):
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.generating = True
        await submit(app, pilot, "/undo")
        assert "/undo can't run while the agent is working" in infos(app)
        assert "/btw" in infos(app)
        assert len(manager.log) == len(LOG)


@pytest.mark.asyncio
async def test_exit_while_generating(tmp_path, manager):
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.generating = True
        with patch.object(app, "exit") as leave:
            await submit(app, pilot, "/exit")
            leave.assert_called_once()
        app._quitting = False


@pytest.mark.asyncio
async def test_feedback_asks_before_it_sends_during_a_turn(
    tmp_path, manager, monkeypatch
):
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
        await wait_for(pilot, lambda: isinstance(app.screen, ElicitScreen))
        assert not sent
        assert app.state == "awaiting confirmation"
        app.screen.dismiss(ElicitationResponse.cancel())
        await wait_for(pilot, lambda: "the user declined" in infos(app))
        assert not sent
        assert app.state == "awaiting confirmation"
        assert app.generating
        assert len(manager.log) == len(LOG)


@pytest.mark.asyncio
async def test_two_dialogs_behind_a_child_view_are_both_shown(tmp_path, manager):
    """One slot lost the first of them, and the turn waited for it forever."""
    app = GptmeApp(manager, workspace=tmp_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        app._child_view = Static()
        answers: list[ElicitationResponse] = []

        def ask(prompt: str) -> None:
            request = ElicitationRequest(type="text", prompt=prompt)
            answers.append(app._ask_elicit(request))

        threads = [threading.Thread(target=ask, args=(p,)) for p in ("one", "two")]
        for thread in threads:
            thread.start()
        await wait_for(pilot, lambda: len(app._pending_parent_confirm) == 2)
        with patch.object(app, "_save_child_draft"), patch.object(Static, "remove"):
            app.close_child()
        for left in (1, 0):
            await wait_for(pilot, lambda: isinstance(app.screen, ElicitScreen))
            app.screen.dismiss(ElicitationResponse.cancel())
            await wait_for(pilot, lambda n=2 - left: len(answers) == n)
        assert not any(thread.is_alive() for thread in threads)
