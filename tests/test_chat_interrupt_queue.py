"""Ctrl-C during a queued prompt stops the chain without dropping queued prompts."""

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


def test_interrupt_with_hook_output_flushes_queued_prompts(tmp_path, monkeypatch):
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
    # Delivered into the conversation, not generated and not dropped (#6370).
    users = [m.content for m in manager.log.messages if m.role == "user"]
    assert users == ["first", "queued"]


def test_interrupt_flushes_durable_queue_without_generating(tmp_path, monkeypatch):
    """A durable-queue prompt from another session survives Ctrl-C as context."""
    from gptme.prompt_queue import queue_prompt

    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    seen: list[str] = []

    def interrupted_turn(mgr, *_a, **_kw):
        seen.append(mgr.log.messages[-1].content)
        # Arrives while the turn runs, e.g. a peer message or server API prompt.
        queue_prompt(mgr.logdir, "from another session")
        mgr.append(Message("system", INTERRUPT_CONTENT))
        return True

    monkeypatch.setattr(chat, "_process_message_conversation", interrupted_turn)
    chat._run_chat_loop(
        manager,
        [Message("user", "first")],
        False,
        interactive=False,
        logdir=manager.logdir,
    )
    assert seen == ["first"]
    users = [m.content for m in manager.log.messages if m.role == "user"]
    assert users == ["first", "from another session"]
    contents = [m.content for m in manager.log.messages]
    assert contents.index(INTERRUPT_CONTENT) < contents.index("from another session")


@pytest.mark.parametrize("interrupt_path", ["marker", "keyboard"])
@pytest.mark.parametrize("interactive", [False, True])
def test_interrupt_hold_survives_exit_and_resume(
    tmp_path, monkeypatch, interrupt_path, interactive
):
    """Both Ctrl-C callers must persist the hold, not just process-local flags."""
    from gptme.prompt_queue import queue_prompt

    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    seen: list[str] = []

    def interrupted_turn(mgr, *_a, **_kw):
        seen.append(mgr.log.messages[-1].content)
        queue_prompt(mgr.logdir, "from another session")
        if interrupt_path == "keyboard":
            raise KeyboardInterrupt
        mgr.append(Message("system", INTERRUPT_CONTENT))
        return True

    def exit_prompt():
        raise EOFError

    monkeypatch.setattr(chat, "_process_message_conversation", interrupted_turn)
    monkeypatch.setattr(chat, "prompt_user", exit_prompt)
    monkeypatch.setattr(chat, "_deliver_idle_notifications", lambda *_a, **_kw: False)
    chat._run_chat_loop(
        manager,
        [Message("user", "first"), Message("user", "queued")],
        False,
        interactive=interactive,
        logdir=manager.logdir,
    )
    assert seen == ["first"]
    manager.write()
    reloaded = LogManager.load(manager.logdir, lock=False)
    assert [m.content for m in reloaded.log if m.role == "user"] == [
        "first",
        "queued",
        "from another session",
    ]

    def unexpected_generation(*_a, **_kw):
        pytest.fail("resume generated before the user submitted a new message")

    monkeypatch.setattr(chat, "_process_message_conversation", unexpected_generation)
    chat._run_chat_loop(reloaded, [], False, interactive=True, logdir=reloaded.logdir)
    assert seen == ["first"]

    # A real user message releases the persisted hold and sees flushed context.
    inputs = iter(["continue"])

    def resume_prompt():
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError from None

    def resumed_turn(mgr, *_a, **_kw):
        seen.append(mgr.log.messages[-1].content)
        mgr.append(Message("assistant", "done"))
        return False

    monkeypatch.setattr(chat, "prompt_user", resume_prompt)
    monkeypatch.setattr(chat, "_process_message_conversation", resumed_turn)
    chat._run_chat_loop(reloaded, [], False, interactive=True, logdir=reloaded.logdir)
    assert seen == ["first", "continue"]
