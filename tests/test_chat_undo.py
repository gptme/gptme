"""After /undo the chat waits for the user, like the TUI does."""

import importlib

import pytest

from gptme.commands import execute_cmd, handle_cmd
from gptme.logmanager import Log, LogManager
from gptme.message import Message
from gptme.tools import init_tools

# What a running subagent leaves at the prompt
NOTICE = Message("system", "still working", metadata={"idle_notification": True})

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
        # nor is a notice, neither at Ctrl-D nor at the next command
        (["/undo 3", NOTICE], []),
        (["/undo 3", NOTICE, "/log"], []),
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
        while inputs:
            item = inputs.pop(0)
            if isinstance(item, str):
                return item
            manager.append(item)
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


def test_finished_subagent_does_not_answer_after_undo(tmp_path, monkeypatch):
    """A child that ends is shown at the prompt, but only wakes the model without /undo."""
    init_tools(allowlist=["shell"])
    chat = importlib.import_module("gptme.chat")
    hooks = importlib.import_module("gptme.tools.subagent.hooks")
    monkeypatch.setattr(
        hooks,
        "take_queued_completions",
        lambda *args, **kwargs: [("child", "success", "found it", None)],
    )
    manager = LogManager(list(TURN), logdir=tmp_path / "log", lock=False)
    token = chat._idle_autowake_blocked.set(False)
    try:
        assert chat._deliver_idle_notifications(manager)
        manager.edit(Log(list(TURN)))

        list(handle_cmd("/undo 3", _with_command(manager, "/undo 3")))
        assert not chat._deliver_idle_notifications(manager)
        assert "found it" in manager.log[-1].content

        # the user's next message ends the wait
        manager.append(Message("user", "go on"))
        assert chat._deliver_idle_notifications(manager)
    finally:
        chat._idle_autowake_blocked.reset(token)


def test_undo_does_not_wait_after_resume(tmp_path):
    """The wait belongs to the session: a resumed one answers an open message."""
    init_tools(allowlist=["shell"])
    chat = importlib.import_module("gptme.chat")
    logdir = tmp_path / "log"
    manager = LogManager(list(TURN), logdir=logdir, lock=False)
    list(handle_cmd("/undo 3", _with_command(manager, "/undo 3")))
    assert chat._should_prompt_for_input(manager.log, manager)

    resumed = LogManager.load(logdir, lock=False)
    assert [m.content for m in resumed.log] == [m.content for m in TURN[:2]]
    assert not chat._should_prompt_for_input(resumed.log, resumed)


def test_undo_is_over_once_answered(tmp_path, monkeypatch):
    """Editing the log back to what an earlier /undo left is a new decision."""
    init_tools(allowlist=["shell"])
    chat = importlib.import_module("gptme.chat")
    manager = LogManager(list(TURN), logdir=tmp_path / "log", lock=False)
    list(handle_cmd("/undo 3", _with_command(manager, "/undo 3")))
    assert chat._should_prompt_for_input(manager.log, manager)

    manager.append(Message("user", "more"))
    manager.append(Message("assistant", "a new answer"))
    manager.edit(Log(TURN[:2]))
    assert not chat._should_prompt_for_input(manager.log, manager)


def _with_command(manager: LogManager, command: str) -> LogManager:
    manager.append(Message("user", command))
    return manager


@pytest.mark.parametrize("command", ["/skills list", "/mcp list"])
def test_undo_takes_a_listing_back_with_its_command(tmp_path, command):
    """The command would otherwise stay behind as the user's last message."""
    listing = Message("system", "a list", metadata={"command_output": True})
    log = [*TURN, Message("user", command), listing]
    manager = LogManager(log, logdir=tmp_path / "log", lock=False)

    list(handle_cmd("/undo", _with_command(manager, "/undo")))

    assert [m.content for m in manager.log] == [m.content for m in TURN]


def test_undo_zero_and_output_of_other_messages_are_left_alone(tmp_path):
    listing = Message("system", "a list", metadata={"command_output": True})
    manager = LogManager([*TURN, listing], logdir=tmp_path / "log", lock=False)
    list(handle_cmd("/undo 0", _with_command(manager, "/undo 0")))
    assert len(manager.log) == len(TURN) + 1
    list(handle_cmd("/undo", _with_command(manager, "/undo")))
    assert len(manager.log) == len(TURN)


@pytest.mark.parametrize(
    ("typed", "left"),
    [
        (["/undo 3"], ["instructions", "today is Monday", "write a line"]),
        (["/undo 4"], ["instructions", "today is Monday"]),
        (["/undo 99"], ["instructions", "today is Monday"]),
        (["/undo 4", "/undo"], ["instructions", "today is Monday"]),
        (["/backtrack 0"], ["instructions", "today is Monday"]),
        (["/backtrack 3"], ["instructions", "today is Monday", "write a line"]),
    ],
)
def test_going_back_never_removes_the_system_prompt(tmp_path, typed, left):
    """Without it the model answers with no instructions and no tools."""
    log = [TURN[0], Message("system", "today is Monday"), *TURN[1:]]
    manager = LogManager(log, logdir=tmp_path / "log", lock=False)
    for line in typed:
        manager.append(Message("user", line))
        list(handle_cmd(line, manager))
    assert [m.content for m in manager.log] == left


def test_undo_in_a_new_chat_says_there_is_nothing_to_undo(tmp_path, capsys):
    manager = LogManager([TURN[0]], logdir=tmp_path / "log", lock=False)
    manager.append(Message("user", "/undo"))
    list(handle_cmd("/undo", manager))
    assert [m.content for m in manager.log] == ["instructions"]
    assert "Nothing to undo" in capsys.readouterr().out


@pytest.mark.parametrize("line", ["/undo", "/undo 99", "/backtrack 0"])
def test_the_note_of_an_earlier_backtrack_can_be_taken_back(tmp_path, line):
    manager = LogManager(list(TURN), logdir=tmp_path / "log", lock=False)
    msg = Message("user", "/backtrack 0 --reason use tabs")
    manager.append(msg)
    assert execute_cmd(msg, manager)
    assert "use tabs" in manager.log[-1].content
    manager = LogManager.load(manager.logdir, lock=False)
    manager.append(Message("user", line))
    list(handle_cmd(line, manager))
    assert [m.content for m in manager.log] == ["instructions"]
