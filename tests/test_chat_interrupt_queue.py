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
        # A tool result is not the marker, even with the same text.
        [Message("system", INTERRUPT_CONTENT, call_id="c1")],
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


def test_interrupt_holds_slash_commands_instead_of_flushing_them(tmp_path, monkeypatch):
    """A queued slash command must not reach the model as literal prompt text."""
    from gptme.prompt_queue import drain_prompt_queue

    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)

    def interrupted_turn(mgr, *_a, **_kw):
        mgr.append(Message("system", INTERRUPT_CONTENT))
        return True

    monkeypatch.setattr(chat, "_process_message_conversation", interrupted_turn)
    chat._run_chat_loop(
        manager,
        [Message("user", "first"), Message("user", "/commit -m x")],
        False,
        interactive=False,
        logdir=manager.logdir,
    )
    assert [m.content for m in manager.log.messages if m.role == "user"] == ["first"]
    assert "/commit -m x" not in [m.content for m in manager.log.messages]
    # Held durably, in order, for the normal consume path.
    held = drain_prompt_queue(manager.logdir, max_items=10)
    assert [m.content for m in held] == ["/commit -m x"]


def test_held_command_runs_on_the_next_turn(tmp_path, monkeypatch):
    """The held command is executed by the normal path, not sent to the model."""
    from gptme.prompt_queue import queue_prompt

    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    queue_prompt(manager.logdir, "/commit -m x")
    executed: list[str] = []
    generated: list[str] = []

    def fake_execute_cmd(msg, _mgr, **_kwargs):
        executed.append(msg.content)
        return True

    def unexpected_generation(mgr, *_a, **_kw):
        generated.append(mgr.log.messages[-1].content)
        return False

    monkeypatch.setattr(chat, "execute_cmd", fake_execute_cmd)
    monkeypatch.setattr(chat, "_process_message_conversation", unexpected_generation)
    chat._run_chat_loop(manager, [], False, interactive=False, logdir=manager.logdir)
    assert executed == ["/commit -m x"]
    assert generated == []


@pytest.mark.parametrize("interrupt_path", ["marker", "keyboard"])
def test_noninteractive_interrupt_ignores_a_prompt_arriving_after_flush(
    tmp_path, monkeypatch, interrupt_path
):
    """A headless run must stop after Ctrl-C, even if a prompt lands late.

    The exit drain used to refill the queue after the hold was cleared, so the
    next iteration generated again — contradicting "nothing generates until the
    user's next message", which for a headless run means "stop".
    """
    from gptme.prompt_queue import drain_prompt_queue, queue_prompt

    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    seen: list[str] = []
    queued: list[bool] = []
    real_flush = chat._flush_queued_prompts

    def flush_then_late_prompt(mgr, prompt_queue):
        flushed = real_flush(mgr, prompt_queue)
        # Arrives in the window between the flush and the exit drain. Queue it
        # once: a regressed loop would generate for it and flush again.
        if not queued:
            queue_prompt(mgr.logdir, "late steer")
            queued.append(True)
        return flushed

    def interrupted_turn(mgr, *_a, **_kw):
        seen.append(mgr.log.messages[-1].content)
        if interrupt_path == "keyboard":
            raise KeyboardInterrupt
        mgr.append(Message("system", INTERRUPT_CONTENT))
        return True

    monkeypatch.setattr(chat, "_flush_queued_prompts", flush_then_late_prompt)
    monkeypatch.setattr(chat, "_process_message_conversation", interrupted_turn)
    chat._run_chat_loop(
        manager,
        [Message("user", "first")],
        False,
        interactive=False,
        logdir=manager.logdir,
    )
    assert seen == ["first"]
    # Still queued for a resume; this run did not generate for it.
    held = drain_prompt_queue(manager.logdir, max_items=10)
    assert [m.content for m in held] == ["late steer"]


@pytest.mark.parametrize("interactive", [False, True])
def test_run_chat_loop_reports_a_headless_interrupt(tmp_path, monkeypatch, interactive):
    """Only a non-interactive run stopped by Ctrl-C reports it (exit 130 in main)."""
    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)

    def interrupted_turn(*_a, **_kw):
        raise KeyboardInterrupt

    def exit_prompt():
        raise EOFError

    monkeypatch.setattr(chat, "_process_message_conversation", interrupted_turn)
    monkeypatch.setattr(chat, "prompt_user", exit_prompt)
    monkeypatch.setattr(chat, "_deliver_idle_notifications", lambda *_a, **_kw: False)
    result = chat._run_chat_loop(
        manager,
        [Message("user", "first")],
        False,
        interactive=interactive,
        logdir=manager.logdir,
    )
    assert result is (not interactive)
    assert manager.log.messages[-1].content == INTERRUPT_CONTENT


def test_run_chat_loop_reports_a_headless_interrupt_during_a_tool(
    tmp_path, monkeypatch
):
    """Ctrl-C in a running command ends the turn with an interrupt note instead."""
    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)

    def interrupted_tool_turn(mgr, *_a, **_kw):
        mgr.append(Message("system", INTERRUPT_CONTENT))
        return True

    monkeypatch.setattr(chat, "_process_message_conversation", interrupted_tool_turn)
    result = chat._run_chat_loop(
        manager, [Message("user", "first")], False, interactive=False
    )
    assert result is True


def test_run_chat_loop_reports_an_interrupted_subagent_continuation(
    tmp_path, monkeypatch
):
    """Ctrl-C in the reply to a finished subagent also ends the run as interrupted."""
    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    turns = 0

    def turn(mgr, *_a, subagent_drain=False, **_kw):
        nonlocal turns
        turns += 1
        if not subagent_drain:
            return False
        mgr.append(Message("system", INTERRUPT_CONTENT))
        return True

    # One child finishes inside the closing window.
    finished = iter([True])
    monkeypatch.setattr(chat, "_process_message_conversation", turn)
    monkeypatch.setattr(
        chat, "_await_owned_subagents", lambda *_a, **_kw: next(finished, False)
    )
    monkeypatch.setattr(chat, "_deliver_idle_notifications", lambda *_a, **_kw: True)
    result = chat._run_chat_loop(
        manager, [Message("user", "first")], False, interactive=False
    )
    assert result is True
    assert turns == 2


def test_run_chat_loop_ctrl_d_after_a_cancelled_turn_is_not_an_interrupt(
    tmp_path, monkeypatch
):
    """Cancelling an interactive turn and then leaving with Ctrl-D exits 0."""
    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    inputs = iter([Message("user", "typed"), None])
    turns = []

    def cancelled_turn(mgr, *_a, **_kw):
        turns.append(mgr.log.messages[-1].content)
        mgr.append(Message("system", INTERRUPT_CONTENT))
        return True

    monkeypatch.setattr(chat, "_get_user_input", lambda *_a, **_kw: next(inputs))
    monkeypatch.setattr(chat, "_should_prompt_for_input", lambda *_a: True)
    monkeypatch.setattr(chat, "_process_message_conversation", cancelled_turn)
    result = chat._run_chat_loop(manager, [], False, interactive=True)
    assert turns == ["typed"]
    assert result is False


def test_run_chat_loop_reports_no_interrupt_for_a_finished_run(tmp_path, monkeypatch):
    clear_hooks()
    manager = LogManager([], logdir=tmp_path / "log", lock=False)
    monkeypatch.setattr(chat, "_process_message_conversation", lambda *_a, **_kw: True)
    result = chat._run_chat_loop(
        manager, [Message("user", "first")], False, interactive=False
    )
    assert result is False


@pytest.mark.parametrize(("interrupted", "code"), [(True, 130), (False, 0)])
def test_cli_exits_130_after_a_headless_interrupt(
    tmp_path, monkeypatch, interrupted, code
):
    import importlib

    from click.testing import CliRunner

    import gptme.cli.main as cli

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(
        importlib.import_module("gptme.chat"), "chat", lambda *_a, **_kw: interrupted
    )
    result = CliRunner().invoke(
        cli.main, ["--non-interactive", "hello"], catch_exceptions=False
    )
    assert result.exit_code == code


@pytest.mark.parametrize("interrupt_path", ["keyboard", "tool-marker"])
@pytest.mark.parametrize("with_queued", [False, True])
def test_cli_interrupt_survives_a_compaction_checkpoint_request(
    tmp_path, monkeypatch, interrupt_path, with_queued
):
    """The real turn loop must not run a queued prompt after TURN_POST masks Ctrl+C."""
    from gptme.hooks import HookType, register_hook
    from gptme.llm.models import get_model
    from gptme.tools.autocompact import hook

    clear_hooks()
    manager = LogManager(
        [
            Message("system", "You are a bot"),
            Message("user", "previous task"),
            Message("assistant", "done"),
        ],
        tmp_path / "conversation",
        lock=False,
    )
    monkeypatch.setattr(hook, "_last_autocompact_attempt", {})
    monkeypatch.setattr(hook, "_failed_summarize", {})
    monkeypatch.setattr(hook, "get_default_model", lambda: get_model("openai/gpt-4o"))
    monkeypatch.setattr(hook, "should_auto_compact", lambda *a, **k: "summarize")
    monkeypatch.setattr(hook, "_checkpoint_fits", lambda *a: True)
    seen: list[str] = []
    checks: list[bool] = []

    def interrupted_step(log, *_args, **_kwargs):
        seen.append(log.messages[-1].content)
        if len(seen) > 1:
            pytest.fail("generated for a queued prompt after Ctrl+C")
        if interrupt_path == "keyboard":
            raise KeyboardInterrupt
        yield Message("system", INTERRUPT_CONTENT, metadata={"interrupt_marker": True})

    def check(manager):
        checks.append(True)
        yield Message("system", "end-of-turn check ran")

    monkeypatch.setattr(chat, "step", interrupted_step)
    register_hook("test.interrupted_checks", HookType.TURN_POST, check)
    register_hook("test.interrupted_compact", HookType.TURN_POST, hook.autocompact_hook)
    try:
        result = chat._run_chat_loop(
            manager,
            [Message("user", "first")]
            + ([Message("user", "queued")] if with_queued else []),
            False,
            interactive=False,
            logdir=manager.logdir,
        )
    finally:
        clear_hooks()

    assert result is True
    assert seen == ["first"]
    assert checks == [True]
    # Preserve the CLI's existing compaction behavior, unlike the TUI's opt-out.
    assert any(
        "compaction_checkpoint_view" in (msg.metadata or {}) for msg in manager.log
    )
    assert [msg.content for msg in manager.log if msg.content == "queued"] == (
        ["queued"] if with_queued else []
    )
    reloaded = LogManager.load(manager.logdir, lock=False)
    assert chat._ended_on_user_interrupt(reloaded.log)
    assert chat._should_prompt_for_input(reloaded.log)
