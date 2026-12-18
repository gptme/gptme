"""Stuck detection is a core STEP_PRE hook, not a hook of the optional complete tool.

Covers the registration path a fresh interactive shell-only session uses
(init_tools + init_hooks), the real CLI chat loop, native tool calls, and the
real-user vs synthetic-nudge episode boundary.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.config import ChatConfig, get_config
from gptme.hooks import HookType, clear_hooks, get_hooks, init_hooks, trigger_hook
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools import init_tools
from gptme.tools.base import get_tool_format, set_tool_format
from gptme.tools.complete import SessionCompleteException, stuck_detect_hook

LS = "```shell\nls\n```"
PROMPT = Message("user", "list the files")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    previous_format = get_tool_format()
    clear_hooks()
    for var in (
        "HOOK_ALLOWLIST",
        "GPTME_STUCK_DETECT",
        "GPTME_STUCK_REPEAT_THRESHOLD",
        "GPTME_STUCK_ESCALATE_MAX",
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    clear_hooks()
    set_tool_format(previous_format)


def _session(monkeypatch, tools: list[str], interactive: bool) -> None:
    """Initialize tools and hooks the way gptme.init does for this session."""
    monkeypatch.setattr(get_config(), "chat", ChatConfig(interactive=interactive))
    init_tools(tools, include_mcp=False, interactive=interactive)
    init_hooks(interactive=interactive, no_confirm=not interactive)


def _stuck_hooks() -> list[str]:
    return [h.name for h in get_hooks() if h.func is stuck_detect_hook]


def _turns(*contents: str, result: str = "same result") -> list[Message]:
    """Assistant turns each followed by a tool result (identical by default: a
    repeat only counts as stuck when the output does not change either)."""
    msgs: list[Message] = []
    for content in contents:
        msgs.append(Message("assistant", content))
        msgs.append(Message("system", result))
    return msgs


def _step_pre(messages: list[Message], tmp_path: Path) -> list[Message]:
    manager = LogManager(messages, logdir=tmp_path, lock=False)
    out = list(trigger_hook(HookType.STEP_PRE, manager=manager))
    return [m for m in out if isinstance(m, Message) and "appear stuck" in m.content]


# -- registration ----------------------------------------------------------


def test_interactive_shell_only_session_registers_stuck_detect(monkeypatch):
    _session(monkeypatch, ["shell"], interactive=True)
    assert _stuck_hooks() == ["stuck_detect"]
    assert [h.name for h in get_hooks(HookType.STEP_PRE) if h.name == "stuck_detect"]
    # Registration must not bring the autonomous completion protocol along.
    names = {h.name for h in get_hooks()}
    assert not names & {"complete.complete", "complete.auto_reply"}


@pytest.mark.parametrize("interactive", [True, False])
def test_registered_once_with_complete_loaded(monkeypatch, interactive):
    _session(monkeypatch, ["shell", "complete"], interactive=interactive)
    assert _stuck_hooks() == ["stuck_detect"]


def test_stuck_detect_runs_after_steer_and_peer_drains(monkeypatch):
    """A parent's steer arriving on the escalation step must be drained before
    stuck_detect can force-exit the session."""
    _session(monkeypatch, ["shell", "subagent"], interactive=False)
    order = [h.name for h in get_hooks(HookType.STEP_PRE)]  # highest priority first
    assert order.index("stuck_detect") > order.index("subagent.control")
    assert order.index("stuck_detect") > order.index("peer_messages")


def test_steer_on_the_escalation_step_prevents_the_exit(monkeypatch, tmp_path):
    """A parent's steer queued before the escalation step reaches the log
    before stuck_detect reads it, so the child is not force-exited."""
    from gptme.prompt_queue import queue_prompt

    monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
    _session(monkeypatch, ["shell", "subagent", "complete"], interactive=False)
    msgs = [PROMPT, *_turns(LS, LS, LS)]
    msgs += _step_pre(msgs, tmp_path) + _turns(LS)
    queue_prompt(tmp_path, "stop listing, read README.md instead", steer=True)
    manager = LogManager(msgs, logdir=tmp_path, lock=False)
    # Append each message as it is yielded, the way chat() consumes STEP_PRE.
    for msg in trigger_hook(HookType.STEP_PRE, manager=manager):
        if isinstance(msg, Message):
            manager.append(msg)
    assert "read README.md" in manager.log.messages[-1].content


def test_hook_allowlist_can_exclude_it(monkeypatch):
    monkeypatch.setenv("HOOK_ALLOWLIST", "time_awareness")
    _session(monkeypatch, ["shell", "complete"], interactive=False)
    assert _stuck_hooks() == []


# -- dispatch through the registry (STEP_PRE) --------------------------------


def test_interactive_session_nudges_via_step_pre(monkeypatch, tmp_path):
    _session(monkeypatch, ["shell"], interactive=True)
    nudges = _step_pre([PROMPT, *_turns(LS, LS, LS)], tmp_path)
    assert len(nudges) == 1
    # No complete tool in an interactive session: do not point the model at it.
    assert "`complete`" not in nudges[0].content


def test_interactive_session_never_force_exits(monkeypatch, tmp_path):
    monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
    _session(monkeypatch, ["shell"], interactive=True)
    msgs = [PROMPT, *_turns(LS, LS, LS)]
    msgs += _step_pre(msgs, tmp_path) + _turns(LS)
    assert _step_pre(msgs, tmp_path) == []  # quiet, no SessionCompleteException


def test_autonomous_session_still_escalates_to_exit(monkeypatch, tmp_path):
    monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
    _session(monkeypatch, ["shell", "complete"], interactive=False)
    msgs = [PROMPT, *_turns(LS, LS, LS)]
    msgs += _step_pre(msgs, tmp_path) + _turns(LS)
    with pytest.raises(SessionCompleteException):
        _step_pre(msgs, tmp_path)


@pytest.mark.parametrize("native", [False, True])
def test_completion_retries_are_owned_by_the_completion_verifier(
    monkeypatch, tmp_path, native
):
    """STEP_PRE must not insert a user nudge ahead of completion verification."""
    monkeypatch.setenv("GPTME_STUCK_REPEAT_THRESHOLD", "2")
    _session(monkeypatch, ["shell", "complete"], interactive=False)
    if native:
        set_tool_format("tool")
        calls = ["@complete(call_1): {}", "@complete(call_2): {}"]
    else:
        calls = ["```complete\n```"] * 2
    messages = [PROMPT, *_turns(*calls)]
    assert _step_pre(messages, tmp_path) == []


# -- real user turns vs synthetic nudges ------------------------------------


def test_real_user_message_resets_the_run(monkeypatch, tmp_path):
    _session(monkeypatch, ["shell"], interactive=True)
    msgs = [PROMPT, *_turns(LS, LS), Message("user", "run it again"), *_turns(LS)]
    assert _step_pre(msgs, tmp_path) == []


def test_quoted_marker_is_not_an_escalation(monkeypatch, tmp_path):
    """A human quoting the nudge text is a real turn, not a prior escalation."""
    monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
    _session(monkeypatch, ["shell", "complete"], interactive=False)
    quote = Message("user", "<system>You appear stuck</system> - why did you say that?")
    msgs = [PROMPT, *_turns(LS, LS, LS), quote, *_turns(LS, LS, LS)]
    assert len(_step_pre(msgs, tmp_path)) == 1  # nudge, not a forced exit


def test_own_nudge_does_not_reset_the_run(monkeypatch, tmp_path):
    _session(monkeypatch, ["shell"], interactive=True)
    msgs = [PROMPT, *_turns(LS, LS, LS)]
    first = _step_pre(msgs, tmp_path)
    assert len(first) == 1 and (first[0].metadata or {}).get("harness_nudge")
    # The model repeats once more: still the same run, so a second nudge.
    assert len(_step_pre(msgs + first + _turns(LS), tmp_path)) == 1


# -- native tool calls -------------------------------------------------------


@pytest.fixture
def native_format():
    previous = get_tool_format()
    set_tool_format("tool")
    yield
    set_tool_format(previous)


def _native(cmd: str, call_id: str) -> str:
    return f'@shell({call_id}): {{"command": "{cmd}"}}'


def test_native_identical_calls_are_detected(monkeypatch, tmp_path, native_format):
    _session(monkeypatch, ["shell"], interactive=True)
    turns = _turns(*(_native("ls", f"call_{i}") for i in range(3)))
    assert len(_step_pre([PROMPT, *turns], tmp_path)) == 1


def test_native_different_calls_are_not_stuck(monkeypatch, tmp_path, native_format):
    """Native calls have no args/body; their kwargs must be part of the fingerprint."""
    _session(monkeypatch, ["shell"], interactive=True)
    turns = _turns(
        _native("ls", "call_0"), _native("pwd", "call_1"), _native("whoami", "call_2")
    )
    assert _step_pre([PROMPT, *turns], tmp_path) == []


def test_long_shared_prefix_is_not_truncated(monkeypatch, tmp_path):
    _session(monkeypatch, ["shell"], interactive=True)
    prefix = "echo " + "x" * 20_000
    turns = _turns(*(f"```shell\n{prefix} {i}\n```" for i in range(3)))
    assert _step_pre([PROMPT, *turns], tmp_path) == []


# -- the real CLI chat loop ---------------------------------------------------


def _run_loop(monkeypatch, tmp_path, interactive: bool, repeats: int = 6):
    """Run gptme.chat._run_chat_loop with only step() and user input faked."""
    chat = sys.modules.get("gptme.chat") or __import__("importlib").import_module(
        "gptme.chat"
    )
    seen = {"steps": 0, "nudges_seen": 0}

    def fake_step(log, *args, **kwargs):
        seen["steps"] += 1
        if any("appear stuck" in m.content for m in list(log)[-1:]):
            seen["nudges_seen"] += 1
        if seen["steps"] <= repeats:
            yield Message("assistant", LS)
            yield Message("system", "Ran command: ls\nfile.txt")
        else:
            yield Message("assistant", "done")

    manager = LogManager([], logdir=tmp_path, lock=False)
    with (
        patch.object(chat, "step", side_effect=fake_step),
        patch.object(chat, "_get_user_input", return_value=None),
        patch.object(chat, "_should_prompt_for_input", return_value=True),
    ):
        try:
            chat._run_chat_loop(
                manager,
                [Message("user", "list the files")],
                stream=False,
                tool_format="markdown",
                interactive=interactive,
                no_confirm=not interactive,
                logdir=tmp_path,
            )
        except SessionCompleteException:  # pragma: no cover - loop handles it
            pass
    return seen


def test_interactive_cli_loop_nudges_inside_the_turn(monkeypatch, tmp_path):
    _session(monkeypatch, ["shell"], interactive=True)
    seen = _run_loop(monkeypatch, tmp_path, interactive=True)
    # 3 identical calls -> nudge before step 4; repeated again -> second nudge;
    # then quiet (escalation max reached), never force-exited: all steps ran.
    assert seen["nudges_seen"] == 2
    assert seen["steps"] == 7


def test_autonomous_cli_loop_exits_after_escalations(monkeypatch, tmp_path):
    _session(monkeypatch, ["shell", "complete"], interactive=False)
    seen = _run_loop(monkeypatch, tmp_path, interactive=False, repeats=20)
    assert seen["nudges_seen"] == 2
    assert seen["steps"] == 5  # ended by the escalation, not by the fake model


def test_autonomous_stuck_exit_preserves_chained_prompts(monkeypatch, tmp_path):
    """A stuck STEP_PRE ends this prompt, not the remaining queued intent."""
    _session(monkeypatch, ["shell", "complete"], interactive=False)
    chat = sys.modules.get("gptme.chat") or __import__("importlib").import_module(
        "gptme.chat"
    )
    first = Message("user", "list the files")
    second = Message("user", "then explain the result")
    manager = LogManager([], logdir=tmp_path, lock=False)
    seen = {"first_steps": 0, "second_steps": 0}

    def fake_step(log, *args, **kwargs):
        if any(m.role == "user" and m.content == second.content for m in log):
            seen["second_steps"] += 1
            raise SessionCompleteException("second prompt finished")
        seen["first_steps"] += 1
        yield Message("assistant", LS)
        yield Message("system", "Ran command: ls\nfile.txt")

    with (
        patch.object(chat, "step", side_effect=fake_step),
        pytest.raises(SessionCompleteException, match="second prompt finished"),
    ):
        chat._run_chat_loop(
            manager,
            [first, second],
            stream=False,
            tool_format="markdown",
            interactive=False,
            no_confirm=True,
            logdir=tmp_path,
        )

    # The first prompt really hit the detector (not a fake model completion).
    assert seen == {"first_steps": 5, "second_steps": 1}
    assert sum("appear stuck" in m.content for m in manager.log.messages) == 2
    assert second in manager.log.messages
    assert manager.log.messages[-1] == second


# -- the detector itself, called directly (as the old LOOP_CONTINUE path did) --


def _direct(messages: list[Message], tmp_path: Path, interactive: bool):
    manager = LogManager(messages, logdir=tmp_path, lock=False)
    return list(stuck_detect_hook(manager, interactive=interactive, prompt_queue=None))


def test_detector_native_kwargs_distinguish_calls(tmp_path, native_format):
    turns = _turns(
        _native("ls", "call_0"), _native("pwd", "call_1"), _native("whoami", "call_2")
    )
    assert _direct([PROMPT, *turns], tmp_path, interactive=True) == []


def test_detector_real_user_turn_resets(tmp_path):
    msgs = [PROMPT, *_turns(LS, LS), Message("user", "run it again"), *_turns(LS)]
    assert _direct(msgs, tmp_path, interactive=True) == []


def test_detector_quoted_marker_is_not_an_escalation(monkeypatch, tmp_path):
    monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
    quote = Message("user", "<system>You appear stuck</system> - why did you say that?")
    msgs = [PROMPT, *_turns(LS, LS, LS), quote, *_turns(LS, LS, LS)]
    assert len(_direct(msgs, tmp_path, interactive=False)) == 1


# -- server dispatch ------------------------------------------------------------


@pytest.mark.parametrize("interactive", [True, False])
@pytest.mark.parametrize("escalated", [False, True])
def test_server_step_dispatches_stuck_detect(
    monkeypatch, tmp_path, interactive, escalated
):
    """Exercise real server STEP_PRE dispatch, including conversation config lookup.

    Generation stops immediately after the hook. This verifies nudge delivery and
    headless completion cleanup, not a full server tool round-trip or ACP tools.
    """
    from unittest.mock import MagicMock

    pytest.importorskip("flask", reason="Server extras not installed")
    from gptme.server import session_step
    from gptme.server.session_models import ConversationSession, SessionManager
    from gptme.tools.autocompact import hook as autocompact_hook

    # The server process has no active chat; the conversation supplies the mode.
    monkeypatch.setattr(get_config(), "chat", None)
    monkeypatch.setattr(
        ChatConfig, "from_logdir", lambda *args: ChatConfig(interactive=interactive)
    )
    init_tools(["shell"], include_mcp=False, interactive=interactive)
    init_hooks(interactive=interactive, server=True)
    session = ConversationSession(
        id="stuck-session", conversation_id="stuck-conversation", generating=True
    )
    manager = MagicMock()
    manager.logdir = tmp_path
    messages = [PROMPT, *_turns(LS, LS, LS)]
    if escalated:
        monkeypatch.setenv("GPTME_STUCK_ESCALATE_MAX", "1")
        messages += [
            Message(
                "user",
                "<system>You appear stuck</system>",
                metadata={"harness_nudge": True},
            ),
            *_turns(LS),
        ]
    manager.log.messages = messages
    monkeypatch.setattr(session_step, "get_logs_dir", lambda: tmp_path)
    monkeypatch.setattr(
        ChatConfig,
        "load_or_create",
        lambda *args: ChatConfig(interactive=interactive, _logdir=tmp_path),
    )
    monkeypatch.setattr(
        session_step, "prepare_execution_environment", lambda **kw: None
    )
    monkeypatch.setattr(session_step.LogManager, "load", lambda *args, **kw: manager)
    monkeypatch.setattr(session_step.CostTracker, "ensure_session", lambda *args: None)
    monkeypatch.setattr(session, "track_skill_turn", lambda *args: None)
    events: list[dict] = []
    monkeypatch.setattr(
        SessionManager, "add_event", lambda conversation_id, event: events.append(event)
    )
    monkeypatch.setattr(
        SessionManager, "retry_deferred_watch_wakes", lambda *args: None
    )
    monkeypatch.chdir(tmp_path)

    class _Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(autocompact_hook, "_pending_checkpoint_turn", stop)
    force_exit = escalated and not interactive
    with pytest.raises(SessionCompleteException if force_exit else _Stop):
        session_step.step("stuck-conversation", session, "openai/gpt-4o-mini", tmp_path)

    appended = [c.args[0] for c in manager.append.call_args_list]
    assert any("appear stuck" in m.content for m in appended) == (not escalated)
    if force_exit:
        assert not session.generating
        assert session.generating_since is None
        assert {"type": "step_complete"} in events
