"""What an automatic title is made from, and when a chat gets another chance at one."""

from gptme.message import Message
from gptme.util import auto_naming

GOAL = "Preserve our Frontpage project with ArchiveBox, starting with a small pilot."


def _steps(n, text="Checking the SQLite file over SSH."):
    """*n* tool steps: a reply and the output of its tool."""
    out = []
    for _ in range(n):
        out += [Message("assistant", text), Message("system", "row 1\n" * 200)]
    return out


def _prompt(messages, monkeypatch):
    seen = []

    def complete(msgs, _model):
        seen.append(msgs[-1].content)
        return "ArchiveBox Frontpage pilot"

    monkeypatch.setattr("gptme.util.summary.complete_summary", complete)
    auto_naming.auto_generate_display_name(messages, "test/model")
    return seen[0].split("Conversation:\n")[1] if seen else None


def test_tool_heavy_start_keeps_the_original_request(monkeypatch):
    context = _prompt([Message("user", GOAL), *_steps(3)], monkeypatch)
    assert GOAL in context
    assert "row 1" not in context
    assert context.count("Assistant") == 1


def test_clarified_goal_is_in_the_context_and_acknowledgment_is_not(monkeypatch):
    messages = [
        Message("user", "can you help me with something?"),
        *_steps(1, "Sure, what is it?"),
        Message("user", GOAL),
        *_steps(1, "I will set up ArchiveBox."),
        Message("user", "yes, go on"),
        *_steps(1, "Reading the SQLite index over SSH."),
    ]
    context = _prompt(messages, monkeypatch)
    assert "User later: " + GOAL in context
    assert "I will set up ArchiveBox." in context
    assert "yes, go on" not in context
    assert "over SSH" not in context


def test_harness_nudge_is_not_a_request(monkeypatch):
    nudge = Message(
        "user",
        "<system>No tool call detected in the last message.</system>",
        metadata={"harness_nudge": True},
    )
    messages = [Message("user", GOAL), *_steps(4), nudge, *_steps(1)]
    assert not auto_naming.in_naming_window(messages)
    assert "No tool call" not in _prompt(messages, monkeypatch)


def test_naming_window():
    window = auto_naming.in_naming_window
    start = [Message("user", "hi")]
    assert not window(start)
    assert window([*start, *_steps(3)])
    assert not window([*start, *_steps(4)])

    # A new request opens one more chance: its first reply, not every tool step.
    clarified = [*start, *_steps(6), Message("user", GOAL)]
    assert not window(clarified)
    assert window([*clarified, *_steps(1)])
    assert not window([*clarified, *_steps(2)])

    # An acknowledgment doesn't, and the number of chances is bounded.
    assert not window([*start, *_steps(6), Message("user", "ok"), *_steps(1)])
    turn = [Message("user", GOAL), *_steps(4)]
    assert window([*turn * 4, Message("user", GOAL), *_steps(1)])
    assert not window([*turn * 5, Message("user", GOAL), *_steps(1)])


def test_an_existing_name_is_never_replaced(tmp_path, monkeypatch):
    from gptme.config import ChatConfig

    monkeypatch.setattr(
        auto_naming, "auto_generate_display_name", lambda *_: "Something else"
    )
    config = ChatConfig(_logdir=tmp_path, name="My title")
    messages = [Message("user", GOAL), *_steps(1)]
    assert auto_naming.try_auto_name(config, messages, "test/model") is None
    assert config.name == "My title"


def test_reply_to_an_acknowledgment_is_not_the_background(monkeypatch):
    messages = [
        Message("user", GOAL),
        *_steps(1, "I will set up ArchiveBox."),
        Message("user", "yes, go on"),
        *_steps(1, "Reading the SQLite index over SSH."),
    ]
    context = _prompt(messages, monkeypatch)
    assert "I will set up ArchiveBox." in context
    assert "over SSH" not in context


def test_a_request_of_several_lines_is_long_enough_to_name(monkeypatch):
    request = "Refactor\n\nthe login handler in auth.py to use async DB calls"
    messages = [Message("user", request), *_steps(1, "Sure.")]
    assert request in (_prompt(messages, monkeypatch) or "")
