"""Hook parity between the CLI loop and the server loop (gptme/gptme#5091).

``GENERATION_PRE`` fires inside ``llm.reply()``, which the server skips by
calling ``_chat_complete`` / ``_stream`` directly. These tests pin the server's
explicit triggers, and guard against the two loops drifting apart again.
"""

import re
import threading
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("flask")

import gptme
from gptme.hooks import HookType, register_hook, unregister_hook
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server.session_models import SessionManager
from gptme.server.session_step import step
from gptme.tools.complete import SessionCompleteException

MODEL = "openai/gpt-4o-mini"


@pytest.fixture(autouse=True)
def keep_parity_hooks(monkeypatch):
    """Each server step starts with a fresh hook registry, as plugins load again
    (prepare_execution_environment). Carry this file's hooks into it, the way a
    plugin's hooks come back."""
    from gptme.hooks import registry

    real_set = registry.set_registry

    def set_keeping_parity_hooks(new):
        old = registry.get_registry()
        for hooks in old.hooks.values():
            for h in hooks:
                if h.name.startswith("parity_"):
                    new.register(h.name, h.hook_type, h.func, priority=h.priority)
        real_set(new)

    monkeypatch.setattr(registry, "set_registry", set_keeping_parity_hooks)


@pytest.fixture
def conversation(client, tmp_path, monkeypatch):
    name = f"test-hook-parity-{uuid4().hex}"
    result = client.put(
        f"/api/v2/conversations/{name}",
        json={
            "prompt": "Be helpful.",
            "config": {"chat": {"workspace": str(tmp_path)}},
        },
    )
    assert result.status_code == 200
    session = SessionManager.get_session(result.get_json()["session_id"])
    assert session is not None
    manager = LogManager.load(name, lock=False)
    manager.append(Message("user", "Hello"))
    manager.write()

    # Only the generation and step-post hooks under test run for real; other hook types are
    # covered by tests/test_server_v2_hooks.py.
    from gptme.hooks import trigger_hook as real_trigger_hook

    def selective_trigger(hook_type, *args, **kwargs):
        if hook_type in (
            HookType.GENERATION_PRE,
            HookType.GENERATION_POST,
            HookType.STEP_POST,
        ):
            return real_trigger_hook(hook_type, *args, **kwargs)
        return []

    monkeypatch.setattr("gptme.server.session_step.trigger_hook", selective_trigger)
    monkeypatch.setattr(
        "gptme.server.session_step._try_auto_name_and_notify", lambda *a, **kw: None
    )
    threads_before = set(threading.enumerate())
    yield name, session, manager
    # A correction starts a continuation step on its own thread. Let it finish
    # while this test's patches are still in place, or it runs inside the next
    # test and takes that test's replies and hook messages.
    for thread in set(threading.enumerate()) - threads_before:
        thread.join(timeout=10)
    SessionManager.remove_session(session.id)


def run_step(conversation) -> None:
    name, session, manager = conversation
    session.generating = True
    session.step_seq += 1
    step(
        name, session, MODEL, manager.workspace, stream=False, step_seq=session.step_seq
    )


def test_server_step_fires_generation_hooks(conversation, monkeypatch):
    name, session, manager = conversation
    sent: list[list[Message]] = []
    pre_calls: list[dict] = []
    post_calls: list[Message] = []

    def pre_hook(messages, **kwargs):
        pre_calls.append({"n": len(messages), **kwargs})
        yield Message("system", "GENERATION_PRE_CONTEXT")

    def post_hook(message, **kwargs):
        post_calls.append(message)
        return
        yield  # pragma: no cover - makes this a generator

    def complete(messages, *a, **kw):
        sent.append(list(messages))
        return "Hi there.", None

    monkeypatch.setattr("gptme.server.session_step._chat_complete", complete)
    register_hook("parity_pre", HookType.GENERATION_PRE, pre_hook)
    register_hook("parity_post", HookType.GENERATION_POST, post_hook)
    try:
        run_step(conversation)
    finally:
        unregister_hook("parity_pre", HookType.GENERATION_PRE)
        unregister_hook("parity_post", HookType.GENERATION_POST)

    # PRE ran once, saw the prepared messages, and got the CLI's kwargs.
    assert len(pre_calls) == 1
    assert pre_calls[0]["model"] == MODEL
    assert pre_calls[0]["workspace"] == manager.workspace
    # Its context reached the provider call for this request only...
    assert len(sent) == 1
    assert any(m.content == "GENERATION_PRE_CONTEXT" for m in sent[0])
    # ...and was not persisted to the conversation log.
    reloaded = LogManager.load(name, lock=False)
    assert all(m.content != "GENERATION_PRE_CONTEXT" for m in reloaded.log.messages)
    # POST saw the committed assistant reply.
    assert [m.content for m in post_calls] == ["Hi there."]
    assert post_calls[0].role == "assistant"


def test_generation_pre_session_complete_is_clean_stop(conversation, monkeypatch):
    """complete/clarify/yield stop the session from GENERATION_PRE."""
    name, session, manager = conversation
    called = []
    session.checkpoint_needs_continuation = True

    def stop_hook(messages, **kwargs):
        raise SessionCompleteException("stop")
        yield  # pragma: no cover - makes this a generator

    def complete(*a, **kw):
        called.append(True)
        return "should not be generated", None

    monkeypatch.setattr("gptme.server.session_step._chat_complete", complete)
    register_hook("parity_stop", HookType.GENERATION_PRE, stop_hook, priority=10_000)
    try:
        run_step(conversation)
    finally:
        unregister_hook("parity_stop", HookType.GENERATION_PRE)

    assert not called, "provider must not be called after a session-stop signal"
    assert not session.generating, "reservation must be released"
    assert session.last_error is None
    assert not session.checkpoint_needs_continuation
    reloaded = LogManager.load(name, lock=False)
    assert not any(
        m.role == "system" and (m.content or "").startswith("Error:")
        for m in reloaded.log.messages
    ), "a session-stop signal is not a generation error"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("revoke", ["interrupt", "replace"])
def test_generation_pre_revocation_skips_provider(
    conversation, monkeypatch, stream, revoke
):
    _, session, manager = conversation
    called = []

    def revoke_hook(messages, **kwargs):
        with session.step_lock:
            if revoke == "interrupt":
                session.interrupted = True
            else:
                session.step_seq += 1
                session.generating = True
        yield Message("system", "Hook finished after revocation")

    def provider(*a, **kw):
        called.append(True)
        return "stale", None

    monkeypatch.setattr("gptme.server.session_step._chat_complete", provider)
    monkeypatch.setattr("gptme.server.session_step._stream", provider)
    register_hook(
        "parity_revoke", HookType.GENERATION_PRE, revoke_hook, priority=10_000
    )
    try:
        session.generating = True
        session.step_seq += 1
        step(
            conversation[0],
            session,
            MODEL,
            manager.workspace,
            stream=stream,
            step_seq=session.step_seq,
        )
    finally:
        unregister_hook("parity_revoke", HookType.GENERATION_PRE)

    assert not called, "revoked work must not start a provider request"
    assert session.last_error is None
    if revoke == "replace":
        assert session.generating, "stale cleanup must not release the replacement"


def test_server_generation_cannot_restart_process(conversation, monkeypatch):
    import gptme.tools.restart as restart

    _, session, manager = conversation
    manager.append(Message("assistant", "```restart\n\n```"))
    manager.write()
    monkeypatch.setattr(restart, "_triggered_restart", True)
    from gptme.tools.base import ToolUse

    monkeypatch.setattr(
        ToolUse,
        "iter_from_content",
        lambda *a, **kw: iter(
            [ToolUse("restart", [], "", start=0, _format="markdown")]
        ),
    )
    restarts = []

    def forbidden_restart(*a, **kw):
        restarts.append(True)
        raise RuntimeError("server process replacement attempted")

    monkeypatch.setattr(restart, "_do_restart", forbidden_restart)
    monkeypatch.setattr(
        "gptme.server.session_step._chat_complete", lambda *a, **kw: ("Hi", None)
    )
    register_hook(
        "parity_restart", HookType.GENERATION_PRE, restart.restart_hook, priority=1000
    )
    try:
        run_step(conversation)
    finally:
        unregister_hook("parity_restart", HookType.GENERATION_PRE)

    assert not restarts
    assert session.last_error is None


# --- Static parity guard ------------------------------------------------------

_SRC = Path(gptme.__file__).parent
_FIRE_RE = re.compile(r"trigger_hook\(\s*HookType\.([A-Z_]+)")

# Hook types the CLI loop fires that the server loop intentionally does not,
# each with the reason. Keep this list short; remove entries as they are wired.
_CLI_ONLY = {
    "LOOP_CONTINUE": (
        "The server loop is client-driven (the client posts /step after each "
        "tool result), so there is no 'decide whether to continue' point. "
        "Background-job and subagent delivery need a server equivalent; "
        "tracked in gptme/gptme#5091."
    ),
}


def _fired(*relpaths: str) -> set[str]:
    found: set[str] = set()
    for rel in relpaths:
        for path in sorted(_SRC.glob(rel)):
            found |= set(_FIRE_RE.findall(path.read_text()))
    return found


def test_cli_hook_fire_sites_have_server_counterpart():
    # GENERATION_PRE is fired by llm.reply(), which the CLI calls and the
    # server bypasses. GENERATION_CHUNK is fired in llm._stream, shared by both.
    assert "GENERATION_PRE" in _fired("llm/__init__.py")
    cli = _fired("chat.py") | {"GENERATION_PRE"}
    # SESSION_END etc. may be fired outside session_step.py, so scan the package.
    server = _fired("server/*.py")
    missing = cli - server - set(_CLI_ONLY)
    assert not missing, (
        f"Hook types fired by the CLI loop but not the server loop: {sorted(missing)}. "
        "Wire them in gptme/server or add them to _CLI_ONLY with a reason."
    )
    # An allowlist entry that is no longer true must be removed.
    stale = {h for h in _CLI_ONLY if h in server or h not in cli}
    assert not stale, f"Stale _CLI_ONLY entries: {sorted(stale)}"


def test_step_post_stop_acknowledges_committed_reply(conversation, monkeypatch) -> None:
    from gptme.server import session_step

    name, session, _ = conversation
    session.checkpoint_needs_continuation = True
    order = []
    write = LogManager.write

    def record_write(self, *args, **kwargs):
        write(self, *args, **kwargs)
        if kwargs.get("sync"):
            order.append("sync")

    def trigger(kind, *args, **kwargs):
        if kind == HookType.STEP_POST:
            raise SessionCompleteException("done")
        if kind == HookType.TURN_POST:
            order.append("turn")
            yield Message("system", "turn finished")

    monkeypatch.setattr(
        session_step, "_try_auto_name_and_notify", lambda *a: order.append("name")
    )
    monkeypatch.setattr(LogManager, "write", record_write)
    monkeypatch.setattr(session_step, "get_hooks", lambda kind: [trigger])
    monkeypatch.setattr(session_step, "trigger_hook", trigger)
    monkeypatch.setattr(
        session_step, "_chat_complete", lambda *a, **kw: ("answer", None)
    )
    cursor = session.events_count
    run_step(conversation)
    events = [e["type"] for e in session.get_events_since(cursor)]
    assert order[-3:] == ["turn", "sync", "name"]
    assert events.count("generation_complete") == events.count("step_complete") == 1
    assert events.index("generation_complete") < events.index("step_complete")
    assert "error" not in events and session.last_error is None
    assert not session.generating and not session.checkpoint_needs_continuation
    assert [m.content for m in LogManager.load(name, lock=False).log][-2:] == [
        "answer",
        "turn finished",
    ]


def test_server_step_post_observes_reply(conversation, monkeypatch) -> None:
    name, _, _ = conversation
    seen = []

    def observe(manager):
        seen.append(manager.log.messages[-1].content)
        yield Message("system", "step observer ran")

    monkeypatch.setattr(
        "gptme.server.session_step._chat_complete", lambda *a, **kw: ("answer", None)
    )
    register_hook("parity_observe_step", HookType.STEP_POST, observe)
    try:
        run_step(conversation)
    finally:
        unregister_hook("parity_observe_step", HookType.STEP_POST)
    assert seen == ["answer"]
    assert "step observer ran" in [
        m.content for m in LogManager.load(name, lock=False).log
    ]


@pytest.mark.parametrize("outcome", ["reply", "interrupt", "error", "stop"])
def test_cli_step_post_only_after_completed_steps(
    tmp_path, monkeypatch, outcome: str
) -> None:
    import sys

    from gptme.chat import _process_message_conversation

    manager = LogManager([Message("user", "hello")], logdir=tmp_path, lock=False)
    seen = []

    def observe(manager):
        seen.append(manager.log.messages[-1].content)
        if outcome == "stop":
            raise SessionCompleteException("stop")
        yield from ()

    def fake_step(*args, **kwargs):
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "error":
            raise ValueError("provider failed")
        yield Message("assistant", "answer")

    chat = sys.modules["gptme.chat"]
    monkeypatch.setattr(chat, "step", fake_step)
    # Isolate the step boundary from end-of-turn hooks and disk sync.
    turns = []
    monkeypatch.setattr(
        chat, "_trigger_turn_post", lambda manager: turns.append(manager)
    )
    monkeypatch.setattr(chat, "maybe_start_auto_naming", lambda *a: None)
    register_hook("observe_cli_step", HookType.STEP_POST, observe)
    try:
        if outcome == "stop":
            with pytest.raises(SessionCompleteException, match="stop"):
                _process_message_conversation(manager, False, "markdown", None)
            assert turns == [manager]
        elif outcome == "error":
            with pytest.raises(ValueError, match="provider failed"):
                _process_message_conversation(manager, False, "markdown", None)
        else:
            _process_message_conversation(manager, False, "markdown", None)
    finally:
        unregister_hook("observe_cli_step", HookType.STEP_POST)
    assert seen == (["answer"] if outcome in ("reply", "stop") else [])


@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("reason", ["interrupt", "replace"])
def test_step_post_rejects_revoked_output(conversation, when: str, reason: str) -> None:
    from gptme.server.session_step import _fire_post_hook

    name, session, manager = conversation
    seq = session.step_seq
    calls = []

    def revoke() -> None:
        if reason == "interrupt":
            session.interrupted = True
        else:
            session.step_seq += 1

    def observe(manager):
        calls.append(manager)
        revoke()
        yield Message("system", "stale observer output")

    register_hook("revoked_step", HookType.STEP_POST, observe)
    try:
        if when == "before":
            revoke()
        _fire_post_hook(HookType.STEP_POST, name, session, seq, "main", manager)
    finally:
        unregister_hook("revoked_step", HookType.STEP_POST)
    assert calls == ([] if when == "before" else [manager])
    assert "stale observer output" not in [m.content for m in manager.log]


@pytest.mark.parametrize("provided", [False, True])
def test_step_post_preserves_concurrent_messages(conversation, provided: bool) -> None:
    from gptme.server.session_step import _fire_post_hook

    name, session, original = conversation

    def observe(manager: LogManager):
        for i in range(2):
            other = LogManager.load(name, lock=False)
            other.append(Message("user", f"concurrent {i}"))
            other.write()
            yield Message("system", f"hook {i}")

    register_hook("concurrent_step", HookType.STEP_POST, observe)
    try:
        _fire_post_hook(
            HookType.STEP_POST,
            name,
            session,
            session.step_seq,
            "main",
            original if provided else None,
        )
    finally:
        unregister_hook("concurrent_step", HookType.STEP_POST)
    saved = LogManager.load(name, lock=False)
    assert [m.content for m in saved.log.messages[-4:]] == [
        "concurrent 0",
        "hook 0",
        "concurrent 1",
        "hook 1",
    ]


@pytest.mark.parametrize("stop", [False, True])
def test_queued_step_post_precedes_dispatch(
    conversation, monkeypatch, stop: bool
) -> None:
    from gptme.server.session_models import PendingToolContinuation
    from gptme.server.session_step import _drain_pending_tool_continuations

    name, session, manager = conversation
    events = []

    def observe(manager):
        events.append("post")
        if stop:
            raise SessionCompleteException("done")
        yield Message("system", "queued hook output")

    def dispatch(*args, **kwargs) -> bool:
        events.append(LogManager.load(name, lock=False).log.messages[-1].content)
        return True

    def compact(manager, *args, **kwargs):
        events.append(manager.log.messages[-1].content)
        manager.append(Message("user", "checkpoint request"))

    monkeypatch.setattr(
        "gptme.server.session_step._compact_after_tool_results", compact
    )
    monkeypatch.setattr("gptme.server.session_step._start_step_thread", dispatch)
    SessionManager.queue_tool_continuation(
        name,
        PendingToolContinuation(
            session, MODEL, manager.workspace, "main", session.step_seq
        ),
    )
    register_hook("queued_step", HookType.STEP_POST, observe)
    try:
        cursor = session.events_count
        assert _drain_pending_tool_continuations(name) is not stop
    finally:
        unregister_hook("queued_step", HookType.STEP_POST)
        SessionManager.clear_pending_continuations(name)
    if stop:
        assert events == ["post"]
        assert not session.generating and session.last_error is None
        assert [e["type"] for e in session.get_events_since(cursor)].count(
            "step_complete"
        ) == 1
    else:
        assert events == ["post", "queued hook output", "checkpoint request"]


def test_server_step_reports_retried_model_request(conversation, monkeypatch):
    """An adapter retry is announced, and Stop ends its backoff."""
    import requests

    from gptme.llm.recovery import generation_gate_aborted, notify_retry

    _, session, _ = conversation
    gate: list[bool] = []

    def flaky(messages, *a, **kw):
        notify_retry(1, 5, requests.exceptions.ConnectionError("refused"), 2.0)
        gate.append(generation_gate_aborted())
        with session.step_lock:
            session.interrupted = True
        gate.append(generation_gate_aborted())
        with session.step_lock:
            session.interrupted = False
        return "Hi there.", None

    monkeypatch.setattr("gptme.server.session_step._chat_complete", flaky)
    cursor = session.events_count
    run_step(conversation)

    assert gate == [False, True]
    [retry] = [
        e for e in session.get_events_since(cursor) if e["type"] == "generation_retry"
    ]
    assert (retry["attempt"], retry["max_attempts"], retry["delay"]) == (1, 5, 2.0)
    assert retry["reason"]


def _dropped_connection() -> Exception:
    """What openai raises when the provider closes a stream halfway."""
    import httpx

    openai = pytest.importorskip("openai")
    return openai.APIConnectionError(request=httpx.Request("POST", "http://x"))


def _run_dropped_step(conversation, monkeypatch, attempts, on_backoff=None):
    """Stream each of ``attempts`` (text, drops?) and return calls and events."""
    name, session, manager = conversation
    calls: list[int] = []

    def flaky(messages, *a, **kw):
        text, drops = attempts[len(calls)]
        calls.append(len(messages))
        yield text
        if drops:
            raise _dropped_connection()

    def backoff(*args):
        if on_backoff:
            on_backoff()
        return False

    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
    monkeypatch.setenv("GPTME_LLM_MAX_RETRIES", "2")
    monkeypatch.setattr("gptme.llm.recovery.backoff_wait", backoff)
    monkeypatch.setattr("gptme.server.session_step._stream", flaky)
    cursor = session.events_count
    session.generating = True
    session.step_seq += 1
    step(name, session, MODEL, manager.workspace, step_seq=session.step_seq)
    events = [
        e
        for e in session.get_events_since(cursor)
        if e["type"] in ("generation_progress", "generation_retry", "error")
    ]
    log = LogManager.load(name, lock=False).log.messages
    return calls, events, [m.content for m in log if m.role == "assistant"]


def test_reply_cut_off_by_the_provider_is_asked_again(conversation, monkeypatch):
    hooks: list[bool] = []

    def pre_hook(messages, **kwargs):
        hooks.append(True)
        yield Message("system", "context")

    register_hook("parity_once", HookType.GENERATION_PRE, pre_hook)
    try:
        calls, events, replies = _run_dropped_step(
            conversation, monkeypatch, [("Day 1:\n", True), ("Day 1: Alfama", False)]
        )
    finally:
        unregister_hook("parity_once", HookType.GENERATION_PRE)

    assert replies == ["Day 1: Alfama"]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert hooks == [True]
    retry = [e["type"] for e in events].index("generation_retry")
    assert events[retry]["reason"] == "The reply broke off"
    text = [
        "".join(e.get("token", "") for e in part)
        for part in (events[:retry], events[retry:])
    ]
    assert text == ["Day 1:\n", "Day 1: Alfama"]


def test_reply_that_keeps_being_cut_off_ends_in_an_error(conversation, monkeypatch):
    calls, events, replies = _run_dropped_step(
        conversation, monkeypatch, [("Day 1:\n", True)] * 3
    )

    assert len(calls) == 2
    assert events[-1]["type"] == "error"
    # What the last attempt got to, once.
    assert replies == ["Day 1: [INTERRUPTED]"]
    assert not conversation[1].generating


def test_stop_while_waiting_to_ask_again_keeps_the_half_reply(
    conversation, monkeypatch
):
    from gptme.server.streamed_reply import interrupted_event

    name, session, _ = conversation
    stopped: list = []

    def stop():
        with SessionManager.conversation_lock(name):
            with session.step_lock:
                session.interrupted = True
                session.step_seq += 1
            stopped.append(interrupted_event(name))

    calls, events, replies = _run_dropped_step(
        conversation, monkeypatch, [("Day 1:\n", True)] * 3, on_backoff=stop
    )

    assert len(calls) == 1
    assert "error" not in [e["type"] for e in events]
    # The stop keeps the half reply, and brings it back to the page that blanked it.
    assert replies == ["Day 1: [INTERRUPTED]"]
    assert stopped[0]["message"]["content"] == replies[0]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_adapter_retry_loop_notifies(provider, monkeypatch):
    """The adapters' own retry loops report each retry to the bound consumer."""
    import importlib

    import httpx

    from gptme.llm.recovery import recovery_notifications

    module = importlib.import_module(f"gptme.llm.llm_{provider}")
    sdk = pytest.importorskip(provider)
    monkeypatch.delenv("GPTME_TEST_MAX_RETRIES", raising=False)
    monkeypatch.setattr(module, "backoff_wait", lambda *a: False)
    error = sdk.APIConnectionError(request=httpx.Request("POST", "http://x"))
    notices: list = []
    with recovery_notifications(notices.append, adapter_retries=True):
        getattr(module, f"_handle_{provider}_transient_error")(error, 0, 3, 1.0)

    [notice] = notices
    assert (notice.attempt, notice.max_attempts, notice.error) == (1, 3, error)

    # In the TUI such a loop belongs to a hook or tool, not to the reply.
    with recovery_notifications(notices.append):
        getattr(module, f"_handle_{provider}_transient_error")(error, 0, 3, 1.0)
    assert notices == [notice]


def test_server_step_names_the_rejected_key(conversation, monkeypatch):
    """The web UI shows the same advice as the terminal."""
    import httpx2
    import openai

    _, session, _ = conversation
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    monkeypatch.delenv("GPTME_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROXY_API_KEY", raising=False)
    monkeypatch.delenv("GPTME_LLM_PROXY_API_KEY", raising=False)

    def rejected(*args, **kwargs):
        raise openai.AuthenticationError(
            "Error code: 401 - Incorrect API key provided.",
            response=httpx2.Response(
                401, request=httpx2.Request("POST", "https://example.com/v1")
            ),
            body={"message": "Incorrect API key provided."},
        )

    monkeypatch.setattr("gptme.server.session_step._chat_complete", rejected)
    cursor = session.events_count
    run_step(conversation)

    [event] = [e for e in session.get_events_since(cursor) if e["type"] == "error"]
    assert event["error"].startswith("openai rejected the API key (401: ")
    assert "the OPENAI_API_KEY environment variable" in event["error"]
    assert "sk-very-secret" not in event["error"]


@pytest.mark.parametrize(
    ("answer", "corrected"),
    [
        ("All tests pass.", False),
        ('@complete(call_1): {"result": "All tests pass."}', True),
    ],
)
def test_a_wake_up_does_not_reopen_a_finished_answer(
    conversation, monkeypatch, answer, corrected
):
    """Only a reply with tool calls is checked at the start of the next step."""
    _, _, manager = conversation
    # As a server step writes it; the process default may be another format.
    manager.append(Message("assistant", answer, metadata={"tool_format": "tool"}))
    manager.append(Message("system", "A background job finished."))
    manager.write()
    sent: list[Message] = []

    def complete(messages, *a, **kw):
        sent.extend(messages)
        return "Noted.", None

    monkeypatch.setattr("gptme.server.session_step._chat_complete", complete)
    run_step(conversation)
    assert sent
    assert any("gptme check: " in m.content for m in sent) is corrected


def test_a_turn_post_prompt_does_not_hide_an_unbacked_claim(conversation, monkeypatch):
    """A hook may add a user-role message before the step ends."""
    name, _, _ = conversation

    def trigger(kind, *args, **kwargs):
        if kind == HookType.TURN_POST:
            yield Message("user", "Commit your changes.")

    monkeypatch.setattr("gptme.server.session_step.trigger_hook", trigger)
    monkeypatch.setattr(
        "gptme.server.session_step._chat_complete",
        lambda *a, **kw: ("All tests pass.", None),
    )
    run_step(conversation)
    saved = [m.content for m in LogManager.load(name, lock=False).log.messages]
    assert "Commit your changes." in saved
    assert any(m.startswith("<system>gptme check: ") for m in saved)


@pytest.mark.parametrize(
    "reply",
    [
        '@complete(call_1): {"result": "All tests pass."}',
        "Running them.\n\n"
        '@shell(call_1): {"command": "pytest"}\n\n'
        "Ran command: `pytest`\n\n```stdout\n5 passed\n```\n",
    ],
    ids=["claim", "invented"],
)
def test_a_turn_post_prompt_does_not_hide_the_correction_of_a_tool_reply(
    conversation, monkeypatch, reply
):
    """The step after the tools still corrects the reply the hook spoke after."""
    name, session, _ = conversation
    prompts = iter([Message("user", "Commit your changes.")])

    def trigger(kind, *args, **kwargs):
        if kind == HookType.TURN_POST:
            yield from prompts

    replies = iter([reply, "Noted."])
    monkeypatch.setattr("gptme.server.session_step.trigger_hook", trigger)
    monkeypatch.setattr(
        "gptme.server.session_step._chat_complete",
        lambda *a, **kw: (next(replies), None),
    )
    monkeypatch.setattr(
        "gptme.server.session_step.start_tool_execution", lambda *a, **kw: None
    )
    run_step(conversation)
    session.pending_tools.clear()  # as if the tool had run
    run_step(conversation)
    saved = [m.content for m in LogManager.load(name, lock=False).log.messages]
    assert "Commit your changes." in saved
    assert any(m.startswith("<system>gptme check: ") for m in saved)


def test_a_replaced_step_does_not_write_a_correction(conversation, monkeypatch):
    """Another step may take over while the hooks before the check run."""
    name, session, manager = conversation
    manager.append(
        Message(
            "assistant",
            '@complete(call_1): {"result": "All tests pass."}',
            metadata={"tool_format": "tool"},
        )
    )
    manager.append(Message("user", "Go on.", metadata={"harness_nudge": True}))
    manager.write()

    def trigger(kind, *args, **kwargs):
        if kind == HookType.TURN_PRE:
            session.step_seq += 1
        return []

    monkeypatch.setattr("gptme.server.session_step.trigger_hook", trigger)
    monkeypatch.setattr(
        "gptme.server.session_step._chat_complete", lambda *a, **kw: ("Noted.", None)
    )
    run_step(conversation)
    saved = [m.content for m in LogManager.load(name, lock=False).log.messages]
    assert not any(m.startswith("<system>gptme check: ") for m in saved)
