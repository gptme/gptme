"""After an automatic summary it is the user's turn again."""

import pytest

from gptme import llm
from gptme.chat import _should_prompt_for_input
from gptme.llm.models import get_model
from gptme.logmanager import Log, LogManager
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.autocompact import hook

SUMMARY = "## Objective\nx\n\n## Open Items\n1. y\n"


def test_summary_of_a_finished_turn_waits_for_the_user(tmp_path, monkeypatch):
    init_tools(["shell", "save"])
    monkeypatch.setenv("GPTME_CONTEXT_BUDGET", "6000")
    monkeypatch.setattr(hook, "get_default_model", lambda: get_model("openai/gpt-4o"))
    monkeypatch.setattr(llm, "reply", lambda *a, **kw: Message("assistant", SUMMARY))
    manager = LogManager.load(tmp_path / "log", create=True, lock=False)
    manager.append(Message("system", "You are gptme."))
    for i in range(12):
        manager.append(Message("user", f"question {i}" + " word" * 300))
        manager.append(Message("assistant", f"answer {i}" + " word" * 300))

    for _ in range(2):  # the hook asks for a checkpoint, then applies it
        for msg in hook.autocompact_hook(manager):
            assert isinstance(msg, Message)
            manager.append(msg)
        if manager.current_view:
            break
        manager.append(Message("assistant", SUMMARY))

    assert manager.current_view
    assert any(m.role == "user" for m in manager.log)
    assert manager.log[-1].ui_only
    assert _should_prompt_for_input(manager.log, manager)


@pytest.mark.parametrize(
    ("before", "prompts"),
    [
        (Message("assistant", "done"), True),
        (Message("user", "and now?"), False),
        (Message("system", "Ran command: `ls`"), False),  # a tool result
    ],
)
def test_status_message_does_not_change_whose_turn_it_is(before, prompts):
    log = [Message("user", "hello"), Message("assistant", "hi"), before]
    status = Message("system", "a status line", ui_only=True)
    assert _should_prompt_for_input(Log(log)) is prompts
    assert _should_prompt_for_input(Log([*log, status])) is prompts
