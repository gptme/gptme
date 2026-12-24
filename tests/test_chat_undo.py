"""After /undo the chat waits for the user, like the TUI does."""

import importlib

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import init_tools

TURN = [
    Message("system", "instructions"),
    Message("user", "write a line"),
    Message("assistant", "```shell\necho hi >> out.txt\n```"),
    Message("system", "Ran command: `echo hi >> out.txt`"),
    Message("assistant", "Done."),
]


@pytest.mark.parametrize(
    ("typed", "asked_with"),
    [
        # what is last now: a tool result, a tool call, the user's own message
        (["/undo"], []),
        (["/undo 2"], []),
        (["/undo 3"], []),
        # a command in between is not a reason to answer either
        (["/undo", "/log"], []),
        (["/undo 3", "/undo"], []),
        # the user's next message is answered, once
        (["/undo 3", "write two lines"], ["write two lines"]),
        (["/undo", "/log", "go on"], ["go on"]),
    ],
)
def test_undo_waits_for_the_user(tmp_path, monkeypatch, typed, asked_with):
    init_tools(allowlist=["shell"])
    chat = importlib.import_module("gptme.chat")
    manager = LogManager(list(TURN), logdir=tmp_path / "log", lock=False)
    inputs = list(typed)
    asked = []

    def prompt():
        if inputs:
            return inputs.pop(0)
        raise EOFError

    def reply(manager, *args, **kwargs):
        asked.append(manager.log[-1].content)
        manager.append(Message("assistant", "a new answer"))
        return False

    monkeypatch.setattr(chat, "prompt_user", prompt)
    monkeypatch.setattr(chat, "_process_message_conversation", reply)
    monkeypatch.setattr(chat, "trigger_hook", lambda *args, **kwargs: [])

    chat._run_chat_loop(manager, [], stream=False, interactive=True)

    assert inputs == []
    assert asked == asked_with


def test_unanswered_message_is_still_answered_on_resume(tmp_path):
    """Only /undo waits: a session that died before the answer gets it."""
    chat = importlib.import_module("gptme.chat")
    manager = LogManager(TURN[:2], logdir=tmp_path / "log", lock=False)
    assert not chat._should_prompt_for_input(manager.log, manager)
