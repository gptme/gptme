"""An editor chat compacts and runs the hooks after a step and a turn, as `gptme` does."""

from __future__ import annotations

import asyncio
import importlib
import threading
import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("acp")

from acp.schema import TextContentBlock
from test_acp_stdio import Editor
from test_acp_stdio import agent as editor_agent

from gptme.acp.agent import GptmeAgent, _import_acp
from gptme.hooks import HookType, register_hook, unregister_hook
from gptme.llm.models import get_default_model
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.complete import SessionCompleteException

if TYPE_CHECKING:
    from pathlib import Path

SAVE = "```save scratch.txt\nhello\n```"


class Chat:
    """One ACP session with a real log and scripted replies."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _import_acp()
        init_tools(["save"])
        self.agent = GptmeAgent()
        self.agent._conn = MagicMock()
        self.agent._conn.session_update = AsyncMock()
        self.agent._session_commands_advertised.add("s1")
        self.agent._session_models["s1"] = "mock/echo"
        self.log = LogManager(
            [Message("system", "You are a bot")], logdir=tmp_path / "chat", lock=False
        )
        self.agent._registry.create("s1", log=self.log)
        self.replies: list[str] = []
        self.seen: list[list[str]] = []  # what the model got, per step

        def step(log, on_token=None, **kwargs):
            self.seen.append([msg.content for msg in log])
            reply = self.replies.pop(0)
            on_token(reply)
            yield Message("assistant", reply)
            if reply == SAVE:
                yield Message("system", "Saved", metadata={"tool_call": 0})

        monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", step)

    async def send(self, text: str = "go") -> str:
        result = await self.agent.prompt(
            prompt=[{"type": "text", "text": text}], session_id="s1"
        )
        return result.stop_reason

    @property
    def shown(self) -> str:
        """The text in the editor."""
        updates = [
            call.kwargs["update"]
            for call in self.agent._conn.session_update.call_args_list
        ]
        return "".join(
            update.content.text
            for update in updates
            if update.session_update == "agent_message_chunk"
        )

    @property
    def saved(self) -> list[str]:
        return [msg.content for msg in self.log.log][1:]


@pytest.fixture
def chat(tmp_path, monkeypatch):
    return Chat(tmp_path, monkeypatch)


@pytest.fixture
def hook():
    names: list[tuple[str, HookType]] = []

    def add(kind, func):
        names.append((f"acp-test-{len(names)}", kind))
        register_hook(names[-1][0], kind, func)

    yield add
    for name, kind in names:
        unregister_hook(name, kind)


def test_step_hooks_see_the_step_in_the_log(chat, hook):
    """Compaction reads the log, so a tool result must be in it before the next step."""
    last = []

    def after_step(manager):
        last.append(manager.log[-1].content)
        yield Message("system", f"note {len(last)}")

    hook(HookType.STEP_POST, after_step)
    chat.replies = [SAVE, "Done."]

    assert asyncio.run(chat.send()) == "end_turn"

    assert last == ["Saved", "Done."]
    assert chat.saved == ["go", SAVE, "Saved", "note 1", "Done.", "note 2"]
    assert chat.seen[1][-3:] == [SAVE, "Saved", "note 1"]
    assert chat.shown.index("note 1") < chat.shown.index("Done.")
    assert chat.shown.index("Done.") < chat.shown.index("note 2")


def test_model_gets_to_fix_failed_checks(chat, hook):
    results = ["Checks failed", None]

    def check(manager, **kwargs):
        if result := results.pop(0):
            yield Message("system", result)

    hook(HookType.TURN_POST, check)
    chat.replies = ["Done.", "Fixed."]

    assert asyncio.run(chat.send()) == "end_turn"

    assert not results
    assert chat.saved == ["go", "Done.", "Checks failed", "Fixed."]
    assert chat.shown == "Done.\n\nChecks failed\n\nFixed."


def test_step_limit_runs_the_checks_but_no_further_step(chat, hook, monkeypatch):
    monkeypatch.setenv("GPTME_MAX_STEPS", "1")
    runs = []

    def check(manager, **kwargs):
        runs.append(1)
        yield Message("system", "Checks failed")

    hook(HookType.TURN_POST, check)
    chat.replies = [SAVE]

    assert asyncio.run(chat.send()) == "max_turn_requests"

    assert runs == [1]
    assert chat.saved[-2:] == [
        "Stopped: reached max steps limit (1)",
        "Checks failed",
    ]


def test_stop_ends_a_slow_check(chat, hook):
    started, stopped = threading.Event(), threading.Event()

    def check(manager, **kwargs):
        started.set()
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            stopped.set()
        yield Message("system", "Checks passed")

    hook(HookType.TURN_POST, check)
    chat.replies = ["Done."]

    async def scenario():
        turn = asyncio.create_task(chat.send())
        assert await asyncio.to_thread(started.wait, 10), "the check never ran"
        assert chat.shown == "Done."  # not held back until the checks end
        await chat.agent.cancel(session_id="s1")
        assert await asyncio.wait_for(turn, 5) == "cancelled"

    asyncio.run(scenario())
    assert stopped.wait(5)
    assert chat.saved == ["go", "Done.", "Interrupted by user"]


def test_hook_that_outlives_stop_leaves_the_interrupt_last(chat, hook, monkeypatch):
    """Else reopening the chat would go on with the work by itself."""
    monkeypatch.setattr("gptme.acp.agent._CANCEL_GRACE_S", 0.1)
    started, release = threading.Event(), threading.Event()

    def check(manager, **kwargs):
        started.set()
        while not release.is_set():
            try:
                release.wait(10)
            except KeyboardInterrupt:
                pass
        manager.append(Message("system", "late note"))
        yield from ()

    hook(HookType.TURN_POST, check)
    chat.replies = ["Done."]

    async def scenario():
        turn = asyncio.create_task(chat.send())
        assert await asyncio.to_thread(started.wait, 10), "the check never ran"
        await chat.agent.cancel(session_id="s1")
        assert await asyncio.wait_for(turn, 5) == "cancelled"
        assert chat.saved == ["go", "Done."]  # the hook may be writing
        release.set()
        async with asyncio.timeout(5):
            while chat.agent._session_is_finishing("s1"):
                await asyncio.sleep(0.01)

    asyncio.run(scenario())
    assert chat.saved == ["go", "Done.", "late note", "Interrupted by user"]


@pytest.mark.parametrize("model", ["mock/echo", "openai/gpt-4o"])
def test_context_length_applies_to_every_model(chat, monkeypatch, model):
    """Also to one picked in the editor or set by the project."""
    monkeypatch.setenv("GPTME_CONTEXT_LENGTH", "12000")
    windows = []

    def step(log, **kwargs):
        used = get_default_model()
        assert used
        windows.append(used.context)
        yield Message("assistant", "ok")

    monkeypatch.setattr(importlib.import_module("gptme.chat"), "step", step)
    chat.agent._session_models["s1"] = model

    asyncio.run(chat.send())

    assert windows == [12000]


def test_complete_tool_is_not_an_error(chat, hook):
    """It ends the turn with an exception, which was shown as a failed turn."""
    checks = []

    def complete(manager):
        if manager.log[-1].content == "Saved":
            raise SessionCompleteException("Session completed via complete tool")
        yield from ()

    def check(manager, **kwargs):
        checks.append(1)
        yield from ()

    hook(HookType.STEP_PRE, complete)
    hook(HookType.TURN_POST, check)
    chat.replies = [SAVE]

    assert asyncio.run(chat.send()) == "end_turn"

    assert checks == [1]
    assert "Error" not in chat.shown


def test_summary_request_is_not_shown(chat, hook):
    """Compaction asks the model for a summary with a long prompt in the user's name."""
    pending = [
        Message(
            "user",
            "Write a checkpoint",
            metadata={"compaction_checkpoint_view": "other"},
        )
    ]

    def compact(manager, **kwargs):
        while pending:
            yield pending.pop()

    hook(HookType.TURN_POST, compact)
    chat.replies = ["Done.", "Summary."]

    assert asyncio.run(chat.send()) == "end_turn"

    assert chat.seen[1][-1] == "Write a checkpoint"
    assert "Write a checkpoint" not in chat.shown
    assert "Done.\n\nSummarizing the conversation" in chat.shown


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_long_chat_is_compacted(tmp_path):
    """The real program with a small window, as for a local model."""

    async def scenario():
        async with editor_agent(
            tmp_path, Editor(), GPTME_CONTEXT_LENGTH="12000"
        ) as conn:
            session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
            for i in range(4):
                text = f"message {i}: " + f"word{i} " * 1500
                result = await conn.prompt(
                    session_id=session.session_id,
                    prompt=[TextContentBlock(type="text", text=text)],
                )
                assert result.stop_reason == "end_turn"
            return session.session_id

    session_id = asyncio.run(scenario())
    views = tmp_path / "logs" / session_id / "views"
    assert sorted(views.glob("*.jsonl")), "the chat was never compacted"


def test_stop_does_not_cut_a_write_to_the_log(chat, hook, monkeypatch):
    """Stop lands as a hook's note is written: the write ends, then the turn does."""
    written = []
    real_append = chat.log.append

    def append(msg, *args, **kwargs):
        if msg.content == "note":
            chat.agent._active_turns["s1"].cancel()  # Stop, in the middle of it
            time.sleep(0.01)  # where a KeyboardInterrupt would have landed
            written.append(msg.content)
        return real_append(msg, *args, **kwargs)

    monkeypatch.setattr(chat.log, "append", append)
    hook(HookType.STEP_POST, lambda manager: iter([Message("system", "note")]))
    chat.replies = ["Done."]

    assert asyncio.run(chat.send()) == "cancelled"

    assert written == ["note"]
    assert chat.saved == ["go", "Done.", "note", "Interrupted by user"]


def test_step_limit_is_shown_after_a_compaction(chat, hook, monkeypatch):
    """Compaction moves the chat to a new log, where hook output is not copied from."""
    monkeypatch.setenv("GPTME_MAX_STEPS", "1")
    hook(HookType.STEP_POST, lambda manager: iter([Message("system", "note")]))

    def compact(self, manager):
        manager.create_view("compacted", [Message("system", "You are a bot")])
        manager.switch_view("compacted")

    monkeypatch.setattr("gptme.step_follow_up.StepFollowUp.after_step", compact)
    chat.replies = ["Done."]

    assert asyncio.run(chat.send()) == "max_turn_requests"

    assert "note" in chat.shown
    assert "Stopped: reached max steps limit (1)" in chat.shown
