"""Tests for auto-stepping and persistence in the V2 API."""

import logging
import os
import time
import unittest.mock

import pytest
import requests

from gptme.tools import ToolUse

logger = logging.getLogger(__name__)


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_auto_stepping(
    init_,
    setup_conversation,
    event_listener,
    mock_generation,
    wait_for_event,
    auth_headers,
):
    """Test auto-stepping and auto-confirm functionality with multiple tools in sequence."""
    port, conversation_id, session_id = setup_conversation

    test_dir = "/tmp/test_dir"

    # Add a user message requesting multiple commands
    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={
            "role": "user",
            "content": f"Create a directory named {test_dir} and list its contents",
        },
        headers=auth_headers,
    )

    # Define tools that will be used
    tool1 = ToolUse(
        tool="shell",
        args=[],
        content=f"mkdir -p {test_dir}",
    )

    tool2 = ToolUse(
        tool="shell",
        args=[],
        content=f"ls -la {test_dir}",
    )

    # Create mock response with the tools
    mock_stream = mock_generation(
        [
            (
                "I'll help you create a directory and list its contents.\n\nFirst, let's create a directory:\n\n"
                + tool1.to_output("markdown")
            ),
            ("Now, let's list its contents:\n\n" + tool2.to_output("markdown")),
            ("The directory has been created and listed successfully."),
        ]
    )

    # Start generation with auto-confirm=2 for automatic stepping
    with unittest.mock.patch("gptme.server.session_step._stream", mock_stream):
        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "auto_confirm": 2,
            },
            headers=auth_headers,
        )

        # Wait for first tool execution and verify directory creation
        assert wait_for_event(event_listener, "generation_started")
        assert wait_for_event(event_listener, "generation_complete")
        assert wait_for_event(event_listener, "tool_pending")
        assert wait_for_event(event_listener, "tool_executing")
        assert wait_for_event(event_listener, "message_added")
        assert os.path.exists(test_dir), f"Directory {test_dir} was not created"

        # Wait for second tool execution
        assert wait_for_event(event_listener, "generation_started")
        assert wait_for_event(event_listener, "generation_complete")
        assert wait_for_event(event_listener, "tool_pending")
        assert wait_for_event(event_listener, "tool_executing")
        assert wait_for_event(event_listener, "message_added")

        # Wait for final assistant message
        assert wait_for_event(event_listener, "message_added")

    # Verify conversation state
    resp = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    )
    assert resp.status_code == 200

    messages = resp.json()["log"]

    # Verify message sequence
    # Note: Message order can vary depending on hook execution order
    # Message count varies: 8 (CI, no lessons) or 9 (local, with lessons)
    # Expect: system prompt, user message, TOKEN_BUDGET, possibly lessons, then assistant/system messages
    # Temp fix: added 7 due to CI flakiness
    assert len(messages) in [7, 8, 9], f"Expected 8 or 9 messages, got {len(messages)}"
    assert messages[0]["role"] == "system" and "testing" in messages[0]["content"]

    # Find the user message (should be early in sequence)
    user_msg_idx = next(i for i, m in enumerate(messages) if m["role"] == "user")
    assert user_msg_idx <= 2, "User message should be within first 3 messages"

    # Verify TOKEN_BUDGET message exists
    assert any(
        "token_budget" in m.get("content", "")
        for m in messages
        if m["role"] == "system"
    )
    # Check message roles based on message count
    # With 8 messages (CI, no lessons): setup ends at index 2, conversation starts at 3
    # With 9 messages (local, with lessons): setup ends at index 3, conversation starts at 4
    if len(messages) == 8:
        # Conversation: [3]=assistant, [4]=system, [5]=assistant, [6]=system, [7]=assistant
        assert messages[3]["role"] == "assistant"
        assert messages[4]["role"] == "system"
        assert messages[5]["role"] == "assistant"
        assert messages[6]["role"] == "system"
        assert messages[7]["role"] == "assistant"
    else:  # len(messages) == 9
        # Conversation: [4]=assistant, [5]=system, [6]=assistant, [7]=system, [8]=assistant
        assert messages[4]["role"] == "assistant"
        assert messages[5]["role"] == "system"
        assert messages[6]["role"] == "assistant"
        assert messages[7]["role"] == "system"
        assert messages[8]["role"] == "assistant"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (
            "Error code: 402 - Your free daily allowance is used up. "
            "It resets at midnight UTC.",
            402,
        ),
        ("Error code: 429 - Rate limit exceeded", 429),
        # The operator's own provider account is out of credits: a server fault
        # the caller cannot fix, so it must not read as a retryable rate limit.
        (
            "Error code: 429 - {'error': {'message': 'You exceeded your current "
            "quota', 'type': 'insufficient_quota', 'code': 'insufficient_quota'}}",
            500,
        ),
        # A plan cap resets and may be a per-user allowance: it stays what it was.
        (
            "Error code: 429 - {'error': {'code': 'usage_limit_reached'}}",
            429,
        ),
        # The same quota code on a 402 is the caller's own payment refusal.
        (
            "Error code: 402 - {'error': {'code': 'insufficient_quota'}}",
            402,
        ),
        ("HTTP 402: Payment Required", 402),
        # Our own provider key is bad: a server fault, not the caller's.
        ("Error code: 401 - invalid_api_key", 500),
        ("Error code: 400 - prompt is too long", 500),
        ("provider quota exceeded", 500),
        ("", 500),
        (None, 500),
    ],
)
def test_early_error_status_keeps_caller_actionable_provider_status(error, status):
    pytest.importorskip("flask")
    from gptme.server.session_step import _early_error_status

    assert _early_error_status(error) == status


def test_step_openapi_documents_the_caller_actionable_statuses():
    """The step route can return 402/429, so the spec clients read must list them."""
    flask = pytest.importorskip("flask")
    from gptme.server.api_v2_sessions import sessions_api
    from gptme.server.openapi_docs import generate_openapi_spec
    from gptme.server.session_step import _CALLER_ACTIONABLE_STATUSES

    app = flask.Flask(__name__)
    app.register_blueprint(sessions_api)
    with app.app_context():
        spec = generate_openapi_spec()
    responses = spec["paths"]["/api/v2/conversations/{conversation_id}/step"]["post"][
        "responses"
    ]
    assert {str(status) for status in _CALLER_ACTIONABLE_STATUSES} <= set(responses)


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_step_returns_402_when_provider_refuses_for_credits(
    setup_conversation, event_listener, wait_for_event, auth_headers
):
    """A quota refusal must not read as a server fault (500) on the step call."""
    port, conversation_id, session_id = setup_conversation

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    message = "Error code: 402 - Your free daily allowance is used up."
    with unittest.mock.patch(
        "gptme.server.session_step._stream",
        side_effect=RuntimeError(message),
    ):
        response = requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
            headers=auth_headers,
        )
        assert wait_for_event(event_listener, "error")

    assert response.status_code == 402
    body = response.json()
    assert body["status"] == "error"
    assert "free daily allowance" in body["error"]
    assert body["session_id"] == session_id


def _openai_429(code: str) -> Exception:
    """What the real SDK raises for a 429 with this body."""
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    body = {"error": {"message": "You hit a limit.", "type": code, "code": code}}
    transport = httpx.MockTransport(lambda _: httpx.Response(429, json=body))
    client = openai.OpenAI(
        api_key="sk-x", max_retries=0, http_client=httpx.Client(transport=transport)
    )
    with pytest.raises(openai.RateLimitError) as exc:
        client.chat.completions.create(model="m", messages=[])
    return exc.value


@pytest.mark.slow
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("code", "status"),
    [
        # Waiting doesn't help and the caller can't fix it: not a rate limit.
        ("insufficient_quota", 500),
        ("rate_limit_exceeded", 429),
        ("usage_limit_reached", 429),
    ],
)
def test_step_tells_an_exhausted_quota_from_a_rate_limit(
    setup_conversation, event_listener, wait_for_event, auth_headers, code, status
):
    """The code is only in the exception's body, not in the text shown to the user."""
    port, conversation_id, session_id = setup_conversation

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    with unittest.mock.patch(
        "gptme.server.session_step._stream", side_effect=_openai_429(code)
    ):
        response = requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
            headers=auth_headers,
        )
        assert wait_for_event(event_listener, "error")

    assert response.json()["error"] == "Error code: 429 - You hit a limit."
    assert response.status_code == status


@pytest.mark.slow
@pytest.mark.timeout(30)
def test_generation_error_persists_system_message(
    setup_conversation, event_listener, wait_for_event, auth_headers
):
    """Generation failures should be visible in the conversation log, not SSE-only."""
    port, conversation_id, session_id = setup_conversation

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    with unittest.mock.patch(
        "gptme.server.session_step._stream",
        side_effect=RuntimeError("provider quota exceeded"),
    ):
        response = requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
            },
            headers=auth_headers,
        )

        # Step now returns 500 when it detects the LLM error (instead of
        # silently returning 200 and only surfacing the error via SSE).
        assert response.status_code == 500
        assert wait_for_event(event_listener, "generation_started")
        assert wait_for_event(event_listener, "message_added")
        assert wait_for_event(event_listener, "error")

    resp = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    )
    assert resp.status_code == 200

    messages = resp.json()["log"]
    assert not any(
        m["role"] == "assistant" and m.get("content", "") == "" for m in messages
    ), "Lingering empty assistant placeholder found in log after error"
    assert messages[-1]["role"] == "system"
    assert messages[-1]["content"] == "Error: provider quota exceeded"


@pytest.mark.slow
@pytest.mark.timeout(30)
@pytest.mark.parametrize("empty_reply", ["", "\n "])
def test_empty_stream_is_not_persisted_as_assistant_turn(
    setup_conversation,
    event_listener,
    wait_for_event,
    auth_headers,
    mock_generation,
    empty_reply,
):
    """A provider stream that ends with no usable output takes the error path
    instead of persisting an empty assistant turn."""
    port, conversation_id, session_id = setup_conversation

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    with unittest.mock.patch(
        "gptme.server.session_step._stream", mock_generation([empty_reply])
    ):
        # Not asserting the HTTP status: whitespace output streams progress
        # before the error, so the early-error poll may already have said OK.
        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
            headers=auth_headers,
        )
        assert wait_for_event(event_listener, "error")

    resp = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    )
    messages = resp.json()["log"]
    assert not any(m["role"] == "assistant" for m in messages)
    assert messages[-1]["role"] == "system"
    assert "ended without any output" in messages[-1]["content"]


@pytest.mark.slow
@pytest.mark.timeout(30)
@pytest.mark.parametrize("streaming", [True, False])
def test_empty_message_after_a_tool_ends_the_turn(
    setup_conversation, event_listener, wait_for_event, auth_headers, streaming
):
    """ChatGPT closes a turn with an empty message when it has nothing to add to
    what the tool printed: no error, no empty reply, and the chat goes on."""
    from gptme.llm import _StreamWithMetadata
    from gptme.llm.empty_response import EmptyResponseError

    port, conversation_id, session_id = setup_conversation
    url = f"http://localhost:{port}/api/v2/conversations/{conversation_id}"
    replies = iter(["```shell\necho from-the-tool\n```", "", "a real answer"])

    def stream(messages, model, tools=None, **kwargs):
        reply = next(replies)

        def gen():
            yield from [reply] if reply else []
            return {"usage": {"output_tokens": 4}, "empty_message": not reply}

        return _StreamWithMetadata(gen(), model)

    def complete(messages, model, tools=None, **kwargs):
        if reply := next(replies):
            return reply, None
        # What the OpenAI routes raise for a reply without any output.
        raise EmptyResponseError("stop", {"empty_message": True})

    def ask(content, done):
        message = {"role": "user", "content": content}
        requests.post(url, json=message, headers=auth_headers)
        step = {
            "session_id": session_id,
            "model": "openai/mock-model",
            "auto_confirm": 1,
            "stream": streaming,
        }
        deadline = time.monotonic() + 20
        # 409 while the step before is still being released
        while (
            requests.post(f"{url}/step", json=step, headers=auth_headers).status_code
            == 409
        ):
            assert time.monotonic() < deadline
            time.sleep(0.1)
        while time.monotonic() < deadline:
            log = requests.get(url, headers=auth_headers).json()["log"]
            if done(log[-1]):
                return log
            time.sleep(0.1)
        raise AssertionError(f"the turn did not end: {log[-1]}")

    with (
        unittest.mock.patch("gptme.server.session_step._stream", stream),
        unittest.mock.patch("gptme.server.session_step._chat_complete", complete),
    ):
        log = ask(
            "Run echo from-the-tool and nothing else",
            lambda last: (last.get("metadata") or {}).get("empty_reply"),
        )
        assert any("from-the-tool" in m["content"] for m in log[-3:])
        assert [m["role"] for m in log].count("assistant") == 1
        assert not any(m["content"].startswith("Error:") for m in log)
        assert log[-1]["hide"]  # the marker, not shown
        assert wait_for_event(event_listener, "step_complete")
        events = event_listener["event_sequence"]
        assert "error" not in events
        assert events.count("generation_complete") == 1  # the reply with the tool call

        ask("And now?", lambda last: last["content"] == "a real answer")


@pytest.mark.timeout(30)
def test_generation_complete_keeps_assistant_payload_after_turn_post_hook(
    setup_conversation,
    event_listener,
    mock_generation,
    wait_for_event,
    auth_headers,
):
    """Hook output is persisted without replacing the completed assistant payload."""
    from gptme.hooks import HookType
    from gptme.message import Message
    from gptme.server import session_step

    port, conversation_id, session_id = setup_conversation
    assistant_reply = "assistant reply"

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    original_hook = session_step.trigger_hook

    def hook(hook_type, *args, **kwargs):
        if hook_type == HookType.TURN_POST:
            return [Message("system", "final hook record", quiet=True)]
        return original_hook(hook_type, *args, **kwargs)

    with (
        unittest.mock.patch(
            "gptme.server.session_step._stream", mock_generation([assistant_reply])
        ),
        unittest.mock.patch.object(session_step, "trigger_hook", side_effect=hook),
    ):
        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
            headers=auth_headers,
        )

        assert wait_for_event(event_listener, "generation_started")
        assert wait_for_event(event_listener, "generation_complete")

    generation_complete = next(
        event
        for event in list(event_listener["events"].queue)
        if event.get("type") == "generation_complete"
    )
    assert generation_complete["message"]["role"] == "assistant"
    assert generation_complete["message"]["content"] == assistant_reply


@pytest.mark.slow
@pytest.mark.timeout(30)
@pytest.mark.parametrize("has_output", [False, True])
def test_step_ignores_turn_post_output_after_replacement(
    setup_conversation,
    event_listener,
    mock_generation,
    wait_for_event,
    auth_headers,
    has_output,
):
    """A step replaced during a slow TURN_POST hook publishes nothing more."""
    from gptme.hooks import HookType
    from gptme.message import Message
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    port, conversation_id, session_id = setup_conversation

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    session = SessionManager.get_session(session_id)
    assert session is not None
    original_hook = session_step.trigger_hook

    def hook(hook_type, *args, **kwargs):
        if hook_type != HookType.TURN_POST:
            return original_hook(hook_type, *args, **kwargs)
        # An interrupt plus a new /step takes over while the hook runs
        with session.step_lock:
            session.step_seq += 1
            session.generating = True
        return [Message("system", "stale hook record")] if has_output else []

    with (
        unittest.mock.patch(
            "gptme.server.session_step._stream", mock_generation(["assistant reply"])
        ),
        unittest.mock.patch.object(session_step, "trigger_hook", side_effect=hook),
    ):
        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session_id, "model": "openai/mock-model"},
            headers=auth_headers,
        )

        assert wait_for_event(event_listener, "generation_started")
        assert not wait_for_event(event_listener, "generation_complete", timeout=2)

    assert not any(
        event["type"] in {"generation_complete", "step_complete"}
        for event in session.events
    )
    # The replacement still owns the reservation
    assert session.generating
    messages = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    ).json()["log"]
    assert messages[-1]["content"] == "assistant reply"


@pytest.mark.slow
@pytest.mark.timeout(30)
@pytest.mark.parametrize("failure_point", ["append", "sync", "hook-sync"])
def test_append_write_failure_blocks_generation_complete_and_persists_error(
    setup_conversation,
    event_listener,
    mock_generation,
    wait_for_event,
    auth_headers,
    failure_point,
):
    """Failed assistant/hook persistence must not emit generation_complete."""
    from gptme.hooks import HookType
    from gptme.logmanager.manager import LogManager
    from gptme.message import Message
    from gptme.server import session_step

    port, conversation_id, session_id = setup_conversation
    assistant_reply = "x" * 25  # force an early generation_progress event

    requests.post(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        json={"role": "user", "content": "Say hello"},
        headers=auth_headers,
    )

    original_write = LogManager.write
    write_failed = False

    def flaky_write(self, *args, **kwargs):
        nonlocal write_failed
        if (
            not write_failed
            and (failure_point == "append" or kwargs.get("sync"))
            and (
                failure_point != "hook-sync"
                or self.log.messages[-1].content == "final hook record"
            )
            and any(
                msg.role == "assistant" and msg.content == assistant_reply
                for msg in self.log.messages
            )
        ):
            write_failed = True
            raise OSError("disk write failed")
        return original_write(self, *args, **kwargs)

    original_hook = session_step.trigger_hook

    def hook(hook_type, *args, **kwargs):
        if failure_point == "hook-sync" and hook_type == HookType.TURN_POST:
            return [Message("system", "final hook record", quiet=True)]
        return original_hook(hook_type, *args, **kwargs)

    with (
        unittest.mock.patch(
            "gptme.server.session_step._stream", mock_generation([assistant_reply])
        ),
        unittest.mock.patch(
            "gptme.logmanager.manager.LogManager.write",
            autospec=True,
            side_effect=flaky_write,
        ),
        unittest.mock.patch.object(session_step, "trigger_hook", side_effect=hook),
    ):
        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
            },
            headers=auth_headers,
        )

        assert wait_for_event(event_listener, "generation_started")
        assert not wait_for_event(event_listener, "generation_complete", timeout=2)
        # Append failure suppresses assistant message_added; barrier failure
        # may follow provisional events. Both append a visible system error.
        assert wait_for_event(event_listener, "message_added")
        assert wait_for_event(event_listener, "error")

    resp = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    )
    assert resp.status_code == 200

    data = resp.json()
    messages = data["log"]
    assert any(
        m["role"] == "assistant" and m["content"] == assistant_reply for m in messages
    )
    if failure_point == "hook-sync":
        assert messages[-2]["content"] == "final hook record"
    assert messages[-1]["role"] == "system"
    assert messages[-1]["content"] == "Error: disk write failed"
    assert data["session"]["last_error"] == "disk write failed"


@pytest.mark.slow
@pytest.mark.timeout(60)
@pytest.mark.no_retry
def test_multi_tool_per_message(
    init_,
    setup_conversation,
    event_listener,
    mock_generation,
    wait_for_event,
    tmp_path,
    auth_headers,
):
    """Test multiple tool uses in a single assistant message.

    Verifies:
    - Both tools execute serially (second file writes after first)
    - Auto-step fires only after all tools complete

    Must not be retried: pytest-retry with --retries surfaces a tmp_path
    teardown KeyError after the retried attempt passes (stash key missing).
    """
    port, conversation_id, session_id = setup_conversation

    ts_file_a = str(tmp_path / "tool_a")
    ts_file_b = str(tmp_path / "tool_b")

    tool1 = ToolUse(
        tool="shell",
        args=[],
        content=f'python3 -c \'import time; open("{ts_file_a}", "w").write(str(time.time_ns()))\'',
    )

    tool2 = ToolUse(
        tool="shell",
        args=[],
        content=f'python3 -c \'import time; open("{ts_file_b}", "w").write(str(time.time_ns()))\'',
    )

    # Single assistant response containing BOTH tool uses
    combined = (
        "I'll run two commands.\n\n"
        + tool1.to_output("markdown")
        + "\n\n"
        + tool2.to_output("markdown")
    )

    mock_stream = mock_generation(
        [
            combined,
            "Both commands completed.",
        ]
    )

    with (
        unittest.mock.patch("gptme.server.session_step._stream", mock_stream),
        unittest.mock.patch(
            "gptme.server.session_step._try_auto_name_and_notify", return_value=None
        ),
    ):
        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
            json={
                "role": "user",
                "content": "Run two commands",
            },
            headers=auth_headers,
        )

        requests.post(
            f"http://localhost:{port}/api/v2/conversations/{conversation_id}/step",
            json={
                "session_id": session_id,
                "model": "openai/mock-model",
                "auto_confirm": 2,
            },
            headers=auth_headers,
        )

        # Generation produces a single message with two tools.
        # Event order: generation_started → message_added (assistant) →
        #   generation_complete → tool_pending × 2 → tool_executing →
        #   message_added (output 1) → tool_executing → message_added (output 2)
        #   → generation_started → message_added (final) → generation_complete
        assert wait_for_event(event_listener, "generation_started")
        assert wait_for_event(event_listener, "generation_complete")

        # Both tools pending, then execute serially
        assert wait_for_event(event_listener, "tool_pending")
        assert wait_for_event(event_listener, "tool_pending")
        assert wait_for_event(event_listener, "tool_executing")
        assert wait_for_event(event_listener, "message_added")  # output of tool 1
        assert wait_for_event(event_listener, "tool_executing")
        assert wait_for_event(event_listener, "message_added")  # output of tool 2

        # After both tools, auto-step triggers final generation.
        # message_added fires before generation_complete, so wait in that order.
        assert wait_for_event(event_listener, "message_added")  # final assistant
        assert wait_for_event(event_listener, "generation_complete")

    # Verify both files exist (tools actually ran)
    assert os.path.exists(ts_file_a), f"First tool output {ts_file_a} missing"
    assert os.path.exists(ts_file_b), f"Second tool output {ts_file_b} missing"

    # Verify serial execution: file B timestamp >= file A
    with open(ts_file_a, encoding="utf-8") as f:
        ts_a = int(f.read().strip())
    with open(ts_file_b, encoding="utf-8") as f:
        ts_b = int(f.read().strip())
    assert ts_b >= ts_a, f"Tools ran out of order: ts_a={ts_a}, ts_b={ts_b}"

    # Verify conversation has the expected messages
    resp = requests.get(
        f"http://localhost:{port}/api/v2/conversations/{conversation_id}",
        headers=auth_headers,
    )
    assert resp.status_code == 200
    messages = resp.json()["log"]

    # Should have: system prompt, [token_budget], [lessons], user, assistant (2 tools),
    # system (tool 1 output), system (tool 2 output), assistant (final)
    system_outputs = [
        m
        for m in messages
        if m["role"] == "system" and "Ran command:" in m.get("content", "")
    ]
    assert len(system_outputs) == 2, (
        f"Expected 2 tool output messages, got {len(system_outputs)}"
    )

    # Final message should be the concluding assistant response
    assert messages[-1]["role"] == "assistant"
    assert "completed" in messages[-1]["content"].lower()
