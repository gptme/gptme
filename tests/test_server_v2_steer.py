"""Steering a running turn through the V2 API (gptme/gptme#5743)."""

import errno
import time
import unittest.mock
import uuid
from pathlib import Path

import pytest
import requests

from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.prompt_queue import (
    drain_steer_prompts,
    get_prompt_queue_path,
    queue_prompt,
)
from gptme.tools import ToolUse

STEER = "STEER: stop and use the staging DB instead"


def _url(port: int, conversation_id: str, suffix: str = "") -> str:
    return f"http://localhost:{port}/api/v2/conversations/{conversation_id}{suffix}"


def _run_turn(
    setup_conversation,
    auth_headers,
    replies,
    during_first_reply,
    step_status=200,
    branch="main",
    settled=None,
):
    """Run a turn, calling ``during_first_reply`` while the model streams.

    The turn is over once every reply arrived (or it failed) and the
    conversation is idle. A turn that never persists a reply, such as an
    interrupted one, passes ``settled(log)`` to say when it is over; without
    it the poll would burn its whole 15s window.

    Returns the history each model call received.
    """
    port, conversation_id, session_id = setup_conversation
    requests.post(
        _url(port, conversation_id),
        json={"role": "user", "content": "start the task"},
        headers=auth_headers,
        timeout=10,
    ).raise_for_status()
    calls: list[list[tuple[str, str]]] = []

    def stream(messages, *args, **kwargs):
        calls.append([(m.role, m.content) for m in messages])
        if len(calls) == 1:
            during_first_reply()
        # A single chunk, iterated once by the server.
        yield [replies[min(len(calls), len(replies)) - 1]]

    class Stream:
        def __init__(self, *args, **kwargs):
            self.gen = stream(*args, **kwargs)

        def __iter__(self):
            for chunk in self.gen:
                yield from chunk

    with unittest.mock.patch("gptme.server.session_step._stream", Stream):
        response = requests.post(
            _url(port, conversation_id, "/step"),
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "auto_confirm": True,
                "branch": branch,
            },
            headers=auth_headers,
            timeout=20,
        )
        # /step returns 200 if setup outlasts its startup-error polling window;
        # the failed-turn test below checks the eventual persisted failure.
        assert response.status_code in (
            {200, 500} if step_status == 500 else {step_status}
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            data = requests.get(
                _url(port, conversation_id),
                params={"branch": branch},
                headers=auth_headers,
                timeout=5,
            ).json()
            replied = sum(m["role"] == "assistant" for m in data["log"])
            failed = any(m["content"].startswith("Error") for m in data["log"])
            done = replied >= len(replies) or failed
            if settled is not None:
                done = done or settled([(m["role"], m["content"]) for m in data["log"]])
            if done and not _busy(conversation_id):
                break
            time.sleep(0.05)
    return calls


def _busy(conversation_id: str) -> bool:
    from gptme.server.session_models import SessionManager

    return SessionManager.conversation_generating(conversation_id) or any(
        session.pending_tools
        or any(
            session._executing_tool_epochs.get(tool_id, session.step_seq)
            == session.step_seq
            for tool_id in session._executing_tools
        )
        for session in SessionManager.get_sessions_for_conversation(conversation_id)
    )


def _steer(setup_conversation, auth_headers, content):
    port, conversation_id, _ = setup_conversation
    return requests.post(
        _url(port, conversation_id, "/steer"),
        json={"content": content},
        headers=auth_headers,
        timeout=5,
    )


def _log(setup_conversation, auth_headers) -> list[tuple[str, str]]:
    port, conversation_id, _ = setup_conversation
    data = requests.get(
        _url(port, conversation_id), headers=auth_headers, timeout=5
    ).json()
    return [(m["role"], m["content"]) for m in data["log"]]


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_steer_joins_turn_at_next_tool_boundary(setup_conversation, auth_headers):
    tool = ToolUse(tool="shell", args=[], content="echo boundary").to_output("markdown")
    statuses: list[int] = []

    def steer():
        statuses.extend(
            _steer(setup_conversation, auth_headers, text).status_code
            for text in ("use the other file", "and be brief")
        )

    calls = _run_turn(setup_conversation, auth_headers, [tool, "Done."], steer)

    assert statuses == [200, 200]
    assert len(calls) == 2
    # The next model call sees both, in order, after the tool's output.
    # The next model call sees both, in order (consecutive prompts are merged).
    sent = "\n\n".join(c for r, c in calls[1] if r == "user")
    assert sent.index("use the other file") < sent.index("and be brief")
    log = _log(setup_conversation, auth_headers)
    steered = log.index(("user", "use the other file"))
    assert any(r == "system" and "boundary" in c for r, c in log[:steered])
    assert log[-1] == ("assistant", "Done.")


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_steer_during_final_reply_is_answered(setup_conversation, auth_headers):
    calls = _run_turn(
        setup_conversation,
        auth_headers,
        ["First answer.", "Second answer."],
        lambda: _steer(setup_conversation, auth_headers, "one more thing"),
    )

    assert len(calls) == 2
    log = _log(setup_conversation, auth_headers)
    # Hooks may add system messages; only the conversation itself matters here.
    assert [entry for entry in log if entry[0] != "system"][-3:] == [
        ("assistant", "First answer."),
        ("user", "one more thing"),
        ("assistant", "Second answer."),
    ]


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_final_reply_steer_ignores_revoked_tool(setup_conversation, auth_headers):
    """An interrupted worker cannot deliver a newer turn's accepted steer."""
    from gptme.server.session_models import SessionManager

    _, conversation_id, session_id = setup_conversation
    session = SessionManager.get_session(session_id)
    assert session is not None
    session._executing_tools.add("revoked-worker")
    session._executing_tool_epochs["revoked-worker"] = session.step_seq - 1
    try:
        calls = _run_turn(
            setup_conversation,
            auth_headers,
            ["First answer.", "Steer answered."],
            lambda: _steer(
                setup_conversation, auth_headers, "one more thing"
            ).raise_for_status(),
        )
        assert len(calls) == 2
        assert ("user", "one more thing") in _log(setup_conversation, auth_headers)
        assert _log(setup_conversation, auth_headers)[-1] == (
            "assistant",
            "Steer answered.",
        )
    finally:
        session._executing_tools.discard("revoked-worker")
        session._executing_tool_epochs.pop("revoked-worker", None)


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_interrupt_keeps_undelivered_steer_in_history(setup_conversation, auth_headers):
    port, conversation_id, session_id = setup_conversation

    def steer_then_stop():
        _steer(setup_conversation, auth_headers, "never mind that").raise_for_status()
        requests.post(
            _url(port, conversation_id, "/interrupt"),
            json={"session_id": session_id},
            headers=auth_headers,
            timeout=5,
        ).raise_for_status()

    # No reply is ever persisted: the turn is over once the interrupt has
    # appended the steer to the history.
    _run_turn(
        setup_conversation,
        auth_headers,
        ["Working on it."],
        steer_then_stop,
        settled=lambda log: ("user", "never mind that") in log,
    )

    from gptme.dirs import get_logs_dir

    assert ("user", "never mind that") in _log(setup_conversation, auth_headers)
    assert not drain_steer_prompts(get_logs_dir() / conversation_id)


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_steer_rejected_for_non_main_turn(setup_conversation, auth_headers):
    from gptme.logmanager import LogManager

    _, conversation_id, _ = setup_conversation
    manager = LogManager.load(conversation_id, lock=False)
    manager.branch("other")
    manager.write()
    statuses = []
    _run_turn(
        setup_conversation,
        auth_headers,
        ["Other branch answer."],
        lambda: statuses.append(
            _steer(setup_conversation, auth_headers, "main only").status_code
        ),
        branch="other",
        settled=lambda log: bool(statuses),
    )
    assert statuses == [409]
    assert not drain_steer_prompts(manager.logdir)


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_steer_rejected_without_a_running_turn(setup_conversation, auth_headers):
    assert _steer(setup_conversation, auth_headers, "hello").status_code == 409
    assert _steer(setup_conversation, auth_headers, "  ").status_code == 400
    assert _steer(setup_conversation, auth_headers, "/help").status_code == 400
    assert ("user", "hello") not in _log(setup_conversation, auth_headers)


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_failed_turn_keeps_steer_without_replying(setup_conversation, auth_headers):
    def steer_then_fail():
        _steer(setup_conversation, auth_headers, "also do this").raise_for_status()
        raise RuntimeError("provider down")

    calls = _run_turn(
        setup_conversation, auth_headers, [""], steer_then_fail, step_status=500
    )

    assert len(calls) == 1
    log = _log(setup_conversation, auth_headers)
    assert ("user", "also do this") in log
    assert any(role == "system" and "provider down" in content for role, content in log)


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_early_stop_before_the_drain_keeps_steer(setup_conversation, auth_headers):
    """A STEP_PRE hook can end the next step before it reads the steer queue."""
    from gptme.hooks import HookType
    from gptme.server import session_step
    from gptme.tools.complete import SessionCompleteException

    real_trigger = session_step.trigger_hook
    steered: list[bool] = []

    def stop_after_steer(hook_type, *args, **kwargs):
        if hook_type == HookType.STEP_PRE and steered:
            raise SessionCompleteException("stop")
        return real_trigger(hook_type, *args, **kwargs)

    def steer():
        _steer(setup_conversation, auth_headers, "keep me").raise_for_status()
        steered.append(True)

    tool = ToolUse(tool="shell", args=[], content="echo hi").to_output("markdown")
    with unittest.mock.patch.object(session_step, "trigger_hook", stop_after_steer):
        port, conversation_id, _ = setup_conversation
        _run_turn(setup_conversation, auth_headers, [tool], steer)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if ("user", "keep me") in _log(setup_conversation, auth_headers):
                break
            time.sleep(0.05)

    assert ("user", "keep me") in _log(setup_conversation, auth_headers)


def _create_conversation(client, prefix: str) -> tuple[str, Path]:
    conversation_id = f"{prefix}-{uuid.uuid4().hex}"
    response = client.put(f"/api/v2/conversations/{conversation_id}", json={})
    assert response.status_code == 200, response.get_json()
    return conversation_id, get_logs_dir() / conversation_id


def _fail_transcript_writes(monkeypatch):
    real_write = LogManager.write
    state = {"fail": True}

    def write(self, *args, **kwargs):
        if state["fail"]:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(LogManager, "write", write)
    return state


def _steer_survives(conversation_id: str) -> bool:
    logdir = get_logs_dir() / conversation_id
    queue = get_prompt_queue_path(logdir)
    in_queue = queue.exists() and STEER in queue.read_text(encoding="utf-8")
    in_log = any(
        STEER in message.content
        for message in LogManager.load(conversation_id, lock=False).log.messages
    )
    return in_queue or in_log


def test_keep_steer_prompts_requeues_after_failed_append(client, monkeypatch):
    """Turn-end steer delivery must not drop the queue when the log write fails."""
    from gptme.server.session_models import SessionManager
    from gptme.server.session_step import _keep_steer_prompts

    conversation_id, logdir = _create_conversation(client, "steer-keep")
    session = SessionManager.get_sessions_for_conversation(conversation_id)[0]
    queue_prompt(logdir, STEER, steer=True)  # what POST /steer does

    state = _fail_transcript_writes(monkeypatch)
    delivered = _keep_steer_prompts(conversation_id, session, "main")
    state["fail"] = False  # disk recovers

    assert delivered is False  # failure swallowed, only logged
    assert _steer_survives(conversation_id), "steer neither queued nor in log"


def test_post_conversation_requeues_steer_after_failed_append(client, monkeypatch):
    """A POST that fails to append an undelivered steer leaves it queued."""
    conversation_id, logdir = _create_conversation(client, "steer-post")
    queue_prompt(logdir, STEER, steer=True)

    state = _fail_transcript_writes(monkeypatch)
    response = client.post(
        f"/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "next message"},
    )
    state["fail"] = False

    assert response.status_code == 500
    assert _steer_survives(conversation_id), "steer neither queued nor in log"
