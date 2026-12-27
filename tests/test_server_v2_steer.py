"""Steering a running turn through the V2 API (gptme/gptme#5743)."""

import inspect
import time
import unittest.mock

import pytest
import requests

from gptme.prompt_queue import drain_steer_prompts
from gptme.tools import ToolUse


def test_conversation_setup_request_uses_timeout() -> None:
    import conftest

    with (
        unittest.mock.patch.object(
            requests, "put", side_effect=requests.ReadTimeout
        ) as put,
        pytest.raises(requests.ReadTimeout),
    ):
        inspect.unwrap(conftest.setup_conversation)(12345)

    assert 0 < put.call_args.kwargs["timeout"] < 30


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


def _steer(setup_conversation, auth_headers, content, **extra):
    port, conversation_id, _ = setup_conversation
    return requests.post(
        _url(port, conversation_id, "/steer"),
        json={"content": content, **extra},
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
def test_steer_sent_again_with_its_id_is_queued_once(setup_conversation, auth_headers):
    """The answer to the first one was lost, so the client asks again."""
    from gptme.server import api_v2

    def send(**extra) -> int:
        return _steer(
            setup_conversation, auth_headers, "one more thing", **extra
        ).status_code

    statuses: list[int] = []
    _run_turn(
        setup_conversation,
        auth_headers,
        ["First answer.", "Second answer."],
        lambda: statuses.extend(send(client_id="a") for _ in range(2)),
    )
    # Also once the turn is over, when a new one has nothing to steer.
    statuses += [send(client_id="a"), send(client_id="b"), send()]

    # And after a restart: the log remembers what was delivered.
    api_v2._accepted_steers.clear()
    statuses.append(send(client_id="a"))

    assert statuses == [200, 200, 200, 409, 409, 200]
    log = _log(setup_conversation, auth_headers)
    assert log.count(("user", "one more thing")) == 1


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


def test_steer_queued_before_a_restart_is_not_queued_again(
    setup_conversation, auth_headers
):
    """A restart empties the process's cache, but the queue on disk remembers."""
    from gptme.server import api_v2

    sent: list[int] = []

    def steer_twice_around_a_restart():
        for _ in range(2):
            api_v2._accepted_steers.clear()
            sent.append(
                _steer(
                    setup_conversation, auth_headers, "again", client_id="r"
                ).status_code
            )

    _run_turn(
        setup_conversation,
        auth_headers,
        ["First answer.", "Second answer."],
        steer_twice_around_a_restart,
    )
    assert sent == [200, 200]
    assert _log(setup_conversation, auth_headers).count(("user", "again")) == 1


@pytest.mark.parametrize("cached", [False, True])
def test_queued_steer_without_a_turn_is_handed_back(
    setup_conversation, auth_headers, cached
):
    """After a restart no turn reads the queue, so the client must send it normally.

    The queued copy goes away, or the next turn would add the message twice.
    """
    from gptme.dirs import get_logs_dir
    from gptme.prompt_queue import client_id_is_queued, queue_prompt
    from gptme.server import api_v2

    _, conversation_id, _ = setup_conversation
    logdir = get_logs_dir() / conversation_id
    lost = 'é"lost'  # Escaped in the queue file.
    queue_prompt(logdir, "lost answer", steer=True, client_id=lost)
    queue_prompt(logdir, "another", steer=True, client_id="other")
    if cached:
        api_v2._accepted_steers.append((conversation_id, lost))

    for _ in range(2):  # The 409 can be lost as well.
        response = _steer(
            setup_conversation, auth_headers, "lost answer", client_id=lost
        )
        assert response.status_code == 409

    assert not client_id_is_queued(logdir, lost)
    assert [m.content for m in drain_steer_prompts(logdir)] == ["another"]


def test_blank_client_id_is_not_kept(setup_conversation, auth_headers):
    """A blank id would be dropped on delivery, so no copy could ever recognise it."""
    from gptme.server import api_v2

    real = api_v2.queue_prompt
    queued: list[str | None] = []

    def spy(*args, **kwargs):
        queued.append(kwargs.get("client_id"))
        return real(*args, **kwargs)

    with unittest.mock.patch.object(api_v2, "queue_prompt", spy):
        _run_turn(
            setup_conversation,
            auth_headers,
            ["First answer.", "Second answer."],
            lambda: _steer(
                setup_conversation, auth_headers, "again", client_id="  "
            ).raise_for_status(),
        )
    assert queued == [None]
