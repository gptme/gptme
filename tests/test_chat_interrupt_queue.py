"""Ctrl-C during a queued prompt must stop the rest of the chained prompts."""

import pytest

from gptme.constants import INTERRUPT_CONTENT
from gptme.hooks import clear_hooks
from gptme.logmanager import Log, LogManager
from gptme.message import Message

chat = pytest.importorskip("gptme.chat")


def _log(*msgs: Message) -> Log:
    return Log(list(msgs))


def test_ended_on_user_interrupt_last_message():
    assert chat._ended_on_user_interrupt(
        _log(Message("user", "go"), Message("system", INTERRUPT_CONTENT))
    )


def test_ended_on_user_interrupt_sees_past_turn_post_hook_output():
    log = _log(
        Message("user", "go"),
        Message("system", INTERRUPT_CONTENT),
        Message("system", "pre-commit check failed: ..."),
    )
    assert chat._ended_on_user_interrupt(log)


@pytest.mark.parametrize(
    "tail",
    [
        [],
        [Message("assistant", "done")],
        [Message("system", "Reached max steps limit (1)")],
        # A previous turn's interrupt must not leak through the next user turn.
        [Message("system", INTERRUPT_CONTENT), Message("assistant", "ok")],
    ],
)
def test_not_ended_on_user_interrupt(tail):
    assert not chat._ended_on_user_interrupt(_log(Message("user", "go"), *tail))


def test_interrupt_with_hook_output_clears_queued_prompts(tmp_path, monkeypatch):
    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    seen: list[str] = []

    def interrupted_turn(mgr, *_a, **_kw):
        seen.append(mgr.log.messages[-1].content)
        mgr.append(Message("system", INTERRUPT_CONTENT))
        mgr.append(Message("system", "turn.post hook output"))
        return True

    monkeypatch.setattr(chat, "_process_message_conversation", interrupted_turn)
    chat._run_chat_loop(
        manager,
        [Message("user", "first"), Message("user", "queued")],
        False,
        interactive=False,
        logdir=manager.logdir,
    )
    assert seen == ["first"]
