"""A headless run must not end before the user was told something."""

from types import SimpleNamespace

import pytest

from gptme.logmanager import LogManager
from gptme.message import Message, MessageMetadata
from gptme.tools import init_tools
from gptme.tools.complete import (
    _TASK_COMPLETE_MSG,
    SessionCompleteException,
    complete_hook,
)
from gptme.util.final_answer import count_answer_pushbacks
from gptme.util.ran_vs_asked import count_notices, ran_vs_asked_notice

SHELL = '@shell(call_1): {"command": "echo 1540.37"}'
COMPLETE = "@complete(call_2): {}"
WORKED = [("assistant", SHELL), ("system", "1540.37")]


@pytest.fixture
def delivered() -> list[Message]:
    """What the hook handed out in the latest run."""
    return []


@pytest.fixture
def run(monkeypatch, tmp_path, delivered):
    """Run the hook on a transcript; return (manager, whether the run ended)."""
    from gptme.tools.base import get_tool_format, set_tool_format

    before = get_tool_format()
    init_tools(allowlist=["complete", "shell"])
    set_tool_format("tool")
    for var in (
        "GPTME_PERSIST",
        "GPTME_SUBAGENT_AGENT_ID",
        "GPTME_VERIFY_COMPLETION",
        "GPTME_MAX_STEPS",
    ):
        monkeypatch.delenv(var, raising=False)
    chat = SimpleNamespace(interactive=False)
    monkeypatch.setattr("gptme.tools.complete._effective_chat", lambda manager: chat)
    # These tests are about the missing answer; the ran-vs-asked notice has its
    # own tests (test_ran_vs_asked.py) and one interaction test below.
    monkeypatch.setattr(
        "gptme.util.ran_vs_asked.ran_vs_asked_notice", lambda episode: None
    )

    def _run(turns, manager=None, interactive=False):
        chat.interactive = interactive
        manager = manager or LogManager(logdir=tmp_path / "log", lock=False)
        for role, content in turns:
            # The harness marks its own reminders.
            nudge = role == "user" and content.startswith("<system>")
            metadata: MessageMetadata | None = (
                {"harness_nudge": True} if nudge else None
            )
            manager.append(Message(role, content, quiet=True, metadata=metadata))
        try:
            delivered[:] = complete_hook(
                manager.log.messages, tmp_path, manager=manager
            )
        except SessionCompleteException:
            return manager, True
        return manager, False

    yield _run
    set_tool_format(before)


ASK = ("user", "How much do I have to pay?")
END = [("assistant", COMPLETE), ("system", _TASK_COMPLETE_MSG)]


def test_silent_complete_is_asked_for_the_answer_once(run):
    manager, ended = run([ASK, *WORKED, *END])
    assert not ended
    assert "not written your result" in manager.log.messages[-1].content

    # The same call again (a retried request) gets the same reply, not a second one.
    _, ended = run([], manager)
    assert not ended
    assert count_answer_pushbacks(manager.log.messages) == 1

    # A model that stays silent still gets to end.
    _, ended = run(END, manager)
    assert ended


def test_the_answer_is_asked_for_before_the_ran_notice(run, monkeypatch):
    monkeypatch.setattr(
        "gptme.util.ran_vs_asked.ran_vs_asked_notice", ran_vs_asked_notice
    )
    manager, ended = run([ASK, *WORKED, *END])
    assert not ended
    assert count_answer_pushbacks(manager.log.messages) == 1
    assert not count_notices(manager.log.messages)

    # Still silent: the list of what ran comes next, once.
    _, ended = run(END, manager)
    assert not ended
    assert count_notices(manager.log.messages) == 1

    _, ended = run(END, manager)
    assert ended


def test_silent_complete_without_any_work_is_asked_too(run):
    """A question about an attached picture needs no tool, but it needs an answer."""
    manager, ended = run([ASK, *END])
    assert not ended
    _, ended = run(END, manager)
    assert ended


def test_answer_after_the_pushback_ends_the_run(run):
    manager, _ = run([ASK, *WORKED, *END])
    turn = [("assistant", f"You have to pay 1540.37.\n{COMPLETE}"), END[1]]
    _, ended = run(turn, manager)
    assert ended


@pytest.mark.parametrize(
    "turns",
    [
        [*WORKED, ("assistant", f"You have to pay 1540.37.\n\n{COMPLETE}"), END[1]],
        # The answer first, then a bare call.
        [*WORKED, ("assistant", "You have to pay 1540.37."), *END],
        # The answer is a code block, which is no tool call.
        [*WORKED, ("assistant", f"```text\n1540.37\n```\n{COMPLETE}"), END[1]],
        # The answer, then the reminder to call complete.
        [
            ("assistant", "You have to pay 1540.37."),
            ("user", "<system>No tool call detected in last message.</system>"),
            *END,
        ],
    ],
)
def test_no_pushback_when_the_user_has_the_answer(run, turns):
    manager, ended = run([ASK, *turns])
    assert ended
    assert not count_answer_pushbacks(manager.log.messages)


@pytest.mark.parametrize(
    "first",
    [
        f"Let me look at the files.\n{SHELL}",
        f"<think>The total is 1540.37</think>\n{SHELL}",
    ],
)
def test_announcing_work_is_not_an_answer(run, first):
    end = ("assistant", f"<think>All done, 1540.37.</think>\n{COMPLETE}")
    _, ended = run([ASK, ("assistant", first), WORKED[1], end, END[1]])
    assert not ended


def test_a_result_only_a_parent_agent_reads_is_not_an_answer(run):
    end = ("assistant", '@complete(call_2): {"result": "1540.37"}')
    manager, ended = run([ASK, *WORKED, end, END[1]])
    assert not ended
    assert count_answer_pushbacks(manager.log.messages) == 1


def test_interactive_runs_are_not_asked(run):
    assert run([ASK, *WORKED, *END], interactive=True)[1]


def test_subagents_are_not_asked(run, monkeypatch):
    monkeypatch.setenv("GPTME_SUBAGENT_AGENT_ID", "child")
    assert run([ASK, *WORKED, *END])[1]


def test_an_earlier_request_does_not_use_up_the_pushback(run, delivered):
    manager, _ = run([ASK, *WORKED, *END])
    _, ended = run([("user", "And next month?"), *WORKED, *END], manager)
    assert not ended
    # The model gets the instruction again, not only the log.
    assert ["not written your result" in m.content for m in delivered] == [True]


def test_markdown_tool_calls_are_not_an_answer(run):
    from gptme.tools.base import set_tool_format

    set_tool_format("markdown")
    work = [("assistant", "```shell\necho 1540.37\n```"), WORKED[1]]
    end = [("assistant", "```complete\n```"), END[1]]
    manager, ended = run([ASK, *work, *end])
    assert not ended
    _, ended = run([("assistant", "1540.37\n\n```complete\n```"), END[1]], manager)
    assert ended
