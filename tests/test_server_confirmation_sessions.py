"""Conversation-scoped tool approval across clients, without provider calls."""

import json
import uuid
from unittest.mock import patch

import pytest

pytest.importorskip("flask")

from gptme.server.session_models import SessionManager, ToolExecution
from gptme.tools import ToolUse


@pytest.fixture
def approval(client):
    conversation_id = f"approval-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    owner = SessionManager.get_session(response.json["session_id"])
    assert owner is not None
    viewer = SessionManager.create_session(conversation_id)
    tool_id = str(uuid.uuid4())
    owner.pending_tools[tool_id] = ToolExecution(
        tool_id=tool_id, tooluse=ToolUse("shell", [], "echo approved")
    )
    yield conversation_id, owner, viewer, tool_id
    owner.pending_tools.clear()
    owner._executing_tools.clear()


def test_viewer_confirms_owners_tool(client, approval):
    conversation_id, owner, viewer, tool_id = approval
    SessionManager.add_event(
        conversation_id,
        {"type": "tool_pending", **owner.pending_tools[tool_id].to_pending_dict()},
    )
    assert viewer.events[-1]["tool_id"] == tool_id
    with patch("gptme.server.api_v2_sessions.start_tool_execution") as start:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/tool/confirm",
            json={"session_id": viewer.id, "tool_id": tool_id, "action": "confirm"},
        )
    assert response.status_code == 200
    assert start.call_args.args[1] is owner


@pytest.mark.parametrize("action", ["confirm", "auto", "edit"])
def test_client_approval_marks_only_the_approved_call(client, approval, action):
    """The worker has no confirmation hook, so the answer travels on the call."""
    conversation_id, owner, viewer, tool_id = approval
    other = ToolExecution(
        tool_id="other", tooluse=ToolUse("shell", [], "echo other"), auto_confirm=True
    )
    owner.pending_tools["other"] = other
    with patch("gptme.server.api_v2_sessions.start_tool_execution") as start:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/tool/confirm",
            json={"tool_id": tool_id, "action": action, "content": "echo edited"},
        )
    assert response.status_code == 200
    tooluse = start.call_args.args[3]
    assert tooluse._human_approved
    assert tooluse.content == ("echo edited" if action == "edit" else "echo approved")
    assert not other.tooluse._human_approved


def test_viewer_reconnect_sees_owners_pending_tool(client, approval):
    conversation_id, owner, viewer, tool_id = approval
    response = client.get(
        f"/api/v2/conversations/{conversation_id}/events?session_id={viewer.id}",
        buffered=False,
    )
    try:
        connected = json.loads(
            next(response.iter_encoded()).decode().removeprefix("data: ")
        )
    finally:
        response.close()
    assert connected["pending_tools"] == [
        owner.pending_tools[tool_id].to_pending_dict()
    ]


@pytest.mark.parametrize("with_session", [False, True])
def test_duplicate_executing_confirmation_is_success(client, approval, with_session):
    conversation_id, owner, viewer, tool_id = approval
    owner.pending_tools.pop(tool_id)
    owner._executing_tools.add(tool_id)
    body = {"tool_id": tool_id, "action": "confirm"}
    if with_session:
        body["session_id"] = viewer.id
    with patch("gptme.server.api_v2_sessions.start_tool_execution") as start:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/tool/confirm", json=body
        )
    assert response.status_code == 200
    start.assert_not_called()


def test_other_conversation_cannot_resolve_tool(client, approval):
    conversation_id, owner, viewer, tool_id = approval
    other_id = f"other-{uuid.uuid4().hex[:8]}"
    client.put(f"/api/v2/conversations/{other_id}", json={"prompt": "Other"})
    response = client.post(
        f"/api/v2/conversations/{other_id}/tool/confirm",
        json={"tool_id": tool_id, "action": "confirm"},
    )
    assert response.status_code == 404
    response = client.post(
        f"/api/v2/conversations/{other_id}/tool/confirm",
        json={"session_id": viewer.id, "tool_id": tool_id, "action": "confirm"},
    )
    assert response.status_code == 403
    assert tool_id in owner.pending_tools


@pytest.mark.parametrize("action", ["confirm", "edit", "auto"])
def test_duplicate_requests_schedule_once(client, approval, action):
    conversation_id, owner, viewer, tool_id = approval
    body = {
        "session_id": viewer.id,
        "tool_id": tool_id,
        "action": action,
        "content": "echo edited",
        "count": 2,
    }
    with patch("gptme.server.api_v2_sessions.start_tool_execution") as start:
        for _ in range(2):
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/tool/confirm", json=body
            )
            assert response.status_code == 200
        assert start.call_count == 1
        # A response delayed until after execution must still be idempotent.
        owner.pending_tools.pop(tool_id)
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/tool/confirm", json=body
        )
        assert response.status_code == 200
        assert start.call_count == 1
    if action == "auto":
        assert owner.auto_confirm_count == 2
        assert viewer.auto_confirm_count == 0


def test_dispatch_failure_leaves_approval_retryable(client, approval):
    conversation_id, owner, viewer, tool_id = approval
    body = {"session_id": viewer.id, "tool_id": tool_id, "action": "confirm"}
    with patch(
        "gptme.server.api_v2_sessions.start_tool_execution",
        side_effect=RuntimeError("dispatch"),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/tool/confirm", json=body
        )
        assert response.status_code == 500
    assert tool_id not in owner.handled_tools
    assert tool_id in owner.pending_tools


@pytest.mark.parametrize("auto_confirm", [False, True])
def test_real_worker_executes_once_with_duplicate_and_reconnect(
    client, approval, auto_confirm
):
    import threading

    from gptme.config import ChatConfig
    from gptme.message import Message
    from gptme.server.session_step import start_tool_execution

    conversation_id, owner, viewer, tool_id = approval
    execution_started = threading.Event()
    allow_finish = threading.Event()
    calls = []
    threads = []

    def execute(*args, **kwargs):
        calls.append(True)
        execution_started.set()
        assert allow_finish.wait(5)
        return [Message("system", "approved result")]

    def dispatch(*args, **kwargs):
        thread = start_tool_execution(*args, **kwargs)
        threads.append(thread)
        return thread

    body = {"session_id": viewer.id, "tool_id": tool_id, "action": "confirm"}
    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.tools.ToolUse.execute", side_effect=execute),
        patch(
            "gptme.server.session_step._start_step_thread", return_value=True
        ) as continuation,
        patch(
            "gptme.server.api_v2_sessions.start_tool_execution", side_effect=dispatch
        ),
    ):
        try:
            if auto_confirm:
                owner.pending_tools[tool_id].auto_confirm = True
                dispatch(
                    conversation_id, owner, tool_id, None, "local/test", ChatConfig()
                )
            else:
                assert (
                    client.post(
                        f"/api/v2/conversations/{conversation_id}/tool/confirm",
                        json=body,
                    ).status_code
                    == 200
                )
            assert execution_started.wait(5)
            assert (
                client.post(
                    f"/api/v2/conversations/{conversation_id}/tool/confirm", json=body
                ).status_code
                == 200
            )
        finally:
            allow_finish.set()
            for thread in threads:
                thread.join(5)
        assert all(not thread.is_alive() for thread in threads)
        assert calls == [True]
        assert continuation.call_count == 1
        assert (
            client.post(
                f"/api/v2/conversations/{conversation_id}/tool/confirm", json=body
            ).status_code
            == 200
        )
        assert len(threads) == 1
    assert tool_id not in owner.pending_tools
    assert tool_id in owner.handled_tools
    assert any(
        e["type"] == "tool_complete" and e["tool_id"] == tool_id for e in viewer.events
    )
    response = client.get(
        f"/api/v2/conversations/{conversation_id}/events?session_id={viewer.id}",
        buffered=False,
    )
    try:
        connected = json.loads(
            next(response.iter_encoded()).decode().removeprefix("data: ")
        )
    finally:
        response.close()
    assert connected["pending_tools"] == []


def test_reconnect_does_not_lose_execution_during_connected_snapshot(client, approval):
    conversation_id, owner, viewer, tool_id = approval
    response = client.get(
        f"/api/v2/conversations/{conversation_id}/events?session_id={viewer.id}",
        buffered=False,
    )
    try:
        stream = response.iter_encoded()
        connected = json.loads(next(stream).decode().removeprefix("data: "))
        assert connected["pending_tools"][0]["tool_id"] == tool_id
        _, snapshot_index = connected["event_cursor"].split(":")
        SessionManager.add_event(
            conversation_id, {"type": "tool_executing", "tool_id": tool_id}
        )
        assert b"ping" in next(stream)
        event = json.loads(next(stream).decode().removeprefix("data: "))
        assert event == {
            "type": "tool_executing",
            "tool_id": tool_id,
            "event_cursor": f"{connected['session_id']}:{int(snapshot_index) + 1}",
        }
    finally:
        response.close()


def test_worker_startup_failure_releases_approval_receipt(client, approval):
    from gptme.config import ChatConfig
    from gptme.server.session_step import start_tool_execution

    conversation_id, owner, viewer, tool_id = approval
    owner.remember_handled_tool(tool_id)
    # Run the thread body synchronously to inspect the expected startup error
    # without leaking an unhandled-thread warning into the suite.
    with (
        patch(
            "gptme.server.session_step.prepare_execution_environment",
            side_effect=RuntimeError("startup"),
        ),
        patch(
            "gptme.server.session_step.threading.Thread.start",
            lambda thread: thread.run(),
        ),
        pytest.raises(RuntimeError, match="startup"),
    ):
        start_tool_execution(
            conversation_id, owner, tool_id, None, "local/test", ChatConfig()
        )
    assert tool_id in owner.pending_tools
    assert tool_id not in owner.handled_tools


@pytest.mark.parametrize("native_hook", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_revoked_native_call_is_answered_before_the_next_turn(
    client, fails, native_hook
):
    """A tool that outlives an interrupt must not append a result for its call."""
    import threading

    from gptme.config import ChatConfig
    from gptme.llm.llm_anthropic import _prepare_messages_for_api
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import start_tool_execution
    from gptme.tools.shell import tool as shell_tool

    conversation_id = f"revoked-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None

    request = Message(
        "assistant",
        '@shell(call_a): {"command": "sleep 60"}',
        metadata={"tool_format": "tool"},
    )
    manager = LogManager.load(conversation_id, lock=False)
    manager.append(Message("user", "run it"))
    manager.append(request)
    if native_hook:
        manager.append(
            Message(
                "assistant",
                '@shell(call_hook): {"command": "echo hook"}',
                metadata={"tool_format": "tool"},
            )
        )
        manager.append(Message("system", "hook finished", call_id="call_hook"))
    session.pending_tools["tool-a"] = ToolExecution(
        tool_id="tool-a",
        tooluse=ToolUse(
            "shell",
            [],
            None,
            call_id="call_a",
            kwargs={"command": "sleep 60"},
            _format="tool",
        ),
        auto_confirm=True,
        assistant_msg_timestamp=request.timestamp,
    )
    started = threading.Event()
    finish = threading.Event()

    def execute(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        if fails:
            raise RuntimeError("late failure")
        return [Message("system", "late success", call_id="call_a")]

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.tools.ToolUse.execute", side_effect=execute),
        patch("gptme.server.session_step._start_step_thread") as continuation,
    ):
        thread = start_tool_execution(
            conversation_id, session, "tool-a", None, "local/test", ChatConfig()
        )
        try:
            assert started.wait(5)
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/interrupt",
                json={"session_id": session.id},
            )
            assert response.status_code == 200
            # The conversation moves on while the revoked tool is still running.
            manager = LogManager.load(conversation_id, lock=False)
            manager.append(Message("user", "never mind"))
            manager.append(Message("assistant", "ok"))
        finally:
            finish.set()
            thread.join(5)
    assert not thread.is_alive()
    continuation.assert_not_called()

    messages = LogManager.load(conversation_id, lock=False).log.messages
    start = next(i for i, m in enumerate(messages) if "call_a" in m.content)
    turn = [
        m
        for m in messages[start:]
        if "call_hook" not in m.content and m.call_id != "call_hook"
    ]
    assert [(m.role, m.call_id) for m in turn] == [
        ("assistant", None),
        ("system", "call_a"),
        ("user", None),
        ("assistant", None),
        ("system", None),
    ]
    # A stop wins over a success that arrives after it (stopped call: no result).
    assert ("late failure" if fails else "Stopped by the user") in turn[-1].content
    assert not session._revoked_tools
    assert not session._executing_tool_branches

    # Anthropic requires exactly one result, directly after the call.
    payload, _, _ = _prepare_messages_for_api(list(messages), [shell_tool])
    blocks = [
        (index, block["type"])
        for index, message in enumerate(payload)
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] in ("tool_use", "tool_result")
        and block.get("id", block.get("tool_use_id")) == "call_a"
    ]
    assert [kind for _, kind in blocks] == ["tool_use", "tool_result"]
    assert blocks[1][0] == blocks[0][0] + 1


@pytest.mark.parametrize("branch", ["main", "alternate"])
@pytest.mark.parametrize(
    "interrupt_at",
    ["generation_post", "auto_name", "hook_user", "hook_assistant", "hook_system"],
)
def test_interrupt_answers_native_call_before_registration(
    client, interrupt_at, branch
):
    """Saved calls must be answered even while post-generation work blocks."""
    from gptme.config import ChatConfig
    from gptme.hooks import HookType
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import step
    from gptme.tools.base import unanswered_call_ids

    conversation_id = f"unregistered-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    manager.branch(branch)
    manager.append(Message("user", "run it"))
    manager.write()
    config = ChatConfig.load_or_create(manager.logdir, ChatConfig())
    config.tool_format = "tool"
    config.save()
    session.generating = True

    def interrupt(*args, **kwargs):
        assert not session.pending_tools
        assert not session._executing_tools
        saved = LogManager.load(conversation_id, branch=branch, lock=False)
        assert any("call_gap" in m.content for m in saved.log.messages)
        assert not any(m.call_id == "call_gap" for m in saved.log.messages)
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": session.id},
        )
        assert response.status_code == 200
        saved = LogManager.load(conversation_id, branch=branch, lock=False)
        assert sum(m.call_id == "call_gap" for m in saved.log.messages) == 1
        saved.append(Message("user", "never mind"))
        saved.append(Message("assistant", "ok"))

    def hooks(hook_type, *args, **kwargs):
        if interrupt_at == "generation_post" and hook_type == HookType.GENERATION_POST:
            interrupt()
        if (
            interrupt_at in ("hook_user", "hook_assistant", "hook_system")
            and hook_type == HookType.TURN_POST
        ):
            return [
                Message("user", "hook follow-up")
                if interrupt_at == "hook_user"
                else Message("assistant", "hook follow-up")
                if interrupt_at == "hook_assistant"
                else Message("system", "hook follow-up")
            ]
        return []

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step.trigger_hook", side_effect=hooks),
        patch(
            "gptme.server.session_step._chat_complete",
            return_value=('@shell(call_gap): {"command": "echo gap"}', None),
        ),
        patch(
            "gptme.server.session_step._try_auto_name_and_notify",
            side_effect=interrupt
            if interrupt_at
            in ("auto_name", "hook_user", "hook_assistant", "hook_system")
            else None,
        ),
        patch("gptme.server.session_step.start_tool_execution") as execute,
    ):
        step(
            conversation_id,
            session,
            "anthropic/claude-sonnet-4-5",
            manager.workspace,
            branch=branch,
            stream=False,
            auto_confirm=True,
        )
    execute.assert_not_called()
    assert session.last_error is None
    assert session.interrupted
    assert not session.pending_tools
    assert session._unregistered_tool_branch is None
    messages = LogManager.load(conversation_id, branch=branch, lock=False).log.messages
    assert unanswered_call_ids(messages) == []
    assert sum(m.call_id == "call_gap" for m in messages) == 1
    call_index = next(
        i for i, m in enumerate(messages) if "@shell(call_gap)" in m.content
    )
    assert messages[call_index + 1].call_id == "call_gap"
    assert [m.content for m in messages[-2:]] == ["never mind", "ok"]
    if interrupt_at == "hook_user":
        assert messages[call_index + 2].content == "hook follow-up"
        edits = [e for e in session.events if e["type"] == "conversation_edited"]
        assert edits
        edit = edits[-1]
        assert edit["type"] == "conversation_edited"
        edited_log = dict(edit)["log"]
        assert isinstance(edited_log, list)
        assert edited_log[call_index + 1]["call_id"] == "call_gap"

    from gptme.llm.llm_anthropic import _prepare_messages_for_api
    from gptme.tools.shell import tool as shell_tool

    payload, _, _ = _prepare_messages_for_api(list(messages), [shell_tool])
    blocks = [
        (index, block["type"])
        for index, message in enumerate(payload)
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] in ("tool_use", "tool_result")
    ]
    assert [kind for _, kind in blocks] == ["tool_use", "tool_result"]
    assert blocks[1][0] == blocks[0][0] + 1
    result_blocks = payload[blocks[1][0]]["content"]
    assert isinstance(result_blocks, list)
    assert result_blocks[0]["type"] == "tool_result"

    from gptme.llm.llm_openai import _prepare_messages_for_api as prepare_openai

    openai_payload, _ = prepare_openai(list(messages), "openai/gpt-4o", [shell_tool])
    native_index = next(i for i, m in enumerate(openai_payload) if m.get("tool_calls"))
    assert openai_payload[native_index + 1]["role"] == "tool"
    assert openai_payload[native_index + 1]["tool_call_id"] == "call_gap"


@pytest.mark.usefixtures("manual_approval")
def test_rerun_interrupted_native_call_keeps_one_provider_result(client):
    """Adjacent results for a rerun are coalesced, not duplicate tool blocks."""
    from gptme.config import ChatConfig
    from gptme.llm.llm_anthropic import _prepare_messages_for_api
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import start_tool_execution
    from gptme.tools.shell import tool as shell_tool

    conversation_id = f"rerun-interrupted-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    manager.append(Message("user", "run it"))
    request = Message(
        "assistant",
        '@shell(call_retry): {"command": "echo hi"}',
        metadata={"tool_format": "tool"},
    )
    manager.append(request)
    config = ChatConfig.load_or_create(manager.logdir, ChatConfig())
    config.tool_format = "tool"
    config.save()
    session.pending_tools["original"] = ToolExecution(
        tool_id="original",
        tooluse=next(ToolUse.iter_from_content(request.content, "tool")),
        assistant_msg_timestamp=request.timestamp,
    )
    assert (
        client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": session.id},
        ).status_code
        == 200
    )
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/rerun",
        json={"session_id": session.id},
    )
    assert response.status_code == 200
    tool_id = response.json["tool_ids"][0]
    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch(
            "gptme.tools.ToolUse.execute",
            return_value=[Message("system", "hi", call_id="call_retry")],
        ),
        patch("gptme.server.session_step._start_step_thread"),
    ):
        worker = start_tool_execution(
            conversation_id, session, tool_id, None, "local/test", config
        )
        worker.join(5)
    assert not worker.is_alive()
    messages = LogManager.load(conversation_id, lock=False).log.messages
    payload, _, _ = _prepare_messages_for_api(list(messages), [shell_tool])
    results = [
        block
        for message in payload
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "tool_result"
    ]
    assert len(results) == 1
    assert results[0]["tool_use_id"] == "call_retry"
    assert "interrupted" in str(results[0]["content"])
    assert "hi" in str(results[0]["content"])

    from gptme.llm.llm_openai import _prepare_messages_for_responses_api

    _, inputs, _ = _prepare_messages_for_responses_api(
        list(messages), "openai/gpt-5", [shell_tool]
    )
    outputs = [item for item in inputs if item.get("type") == "function_call_output"]
    assert len(outputs) == 1
    assert outputs[0]["call_id"] == "call_retry"
    assert "interrupted" in outputs[0]["output"]
    assert "hi" in outputs[0]["output"]


@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("stop_at", ["generation_post", "turn_post", "auto_name"])
def test_post_generation_stop_closes_unregistered_calls(client, stop_at, cleanup_fails):
    """A clean hook stop must not leave a saved native call or stale marker."""
    from gptme.config import ChatConfig
    from gptme.hooks import HookType, register_hook, unregister_hook
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import step
    from gptme.tools.base import unanswered_call_ids
    from gptme.tools.complete import SessionCompleteException

    conversation_id = f"post-generation-stop-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    manager.append(Message("user", "run it"))
    config = ChatConfig.load_or_create(manager.logdir, ChatConfig())
    config.tool_format = "tool"
    config.save()
    session.generating = True

    def stop_after_reply(message=None, manager=None, **kwargs):
        raise SessionCompleteException("Stopped by hook")
        yield  # pragma: no cover

    def hook_context(manager, **kwargs):
        yield Message("user", "hook follow-up")

    register_hook("test_stop_context", HookType.TURN_POST, hook_context, priority=0)

    hook_type = (
        HookType.TURN_POST if stop_at == "turn_post" else HookType.GENERATION_POST
    )
    if stop_at != "auto_name":
        register_hook("test_post_generation_stop", hook_type, stop_after_reply)
    from gptme.server.session_step import _close_revoked_calls

    try:
        with (
            patch(
                "gptme.server.session_step._close_revoked_calls",
                side_effect=OSError("cleanup unavailable")
                if cleanup_fails
                else _close_revoked_calls,
            ),
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step._chat_complete",
                return_value=('@shell(call_stop): {"command": "echo hi"}', None),
            ),
            patch("gptme.server.session_step.start_tool_execution") as execute,
            patch(
                "gptme.server.session_step._try_auto_name_and_notify",
                side_effect=RuntimeError("name failed")
                if stop_at == "auto_name"
                else None,
            ),
        ):
            step(
                conversation_id,
                session,
                "anthropic/claude-sonnet-4-5",
                manager.workspace,
                stream=False,
                auto_confirm=True,
            )
    finally:
        unregister_hook("test_stop_context")
        if stop_at != "auto_name":
            unregister_hook("test_post_generation_stop")
    execute.assert_not_called()
    assert session.last_error == ("name failed" if stop_at == "auto_name" else None)
    assert not session.generating
    assert session._unregistered_tool_branch == ("main" if cleanup_fails else None)
    assert session.generating_since is None
    assert any(e["type"] == "step_complete" for e in session.events)
    messages = LogManager.load(conversation_id, lock=False).log.messages
    if not cleanup_fails:
        assert unanswered_call_ids(messages) == []
        assert sum(m.call_id == "call_stop" for m in messages) == 1
        call_index = next(
            i for i, m in enumerate(messages) if "@shell(call_stop)" in m.content
        )
        assert messages[call_index + 1].call_id == "call_stop"
        assert any(m.content == "hook follow-up" for m in messages[call_index + 2 :])
    if cleanup_fails:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/step",
            json={"session_id": session.id, "model": "openai/gpt-4o"},
        )
        assert response.status_code == 409
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": session.id},
    )
    assert response.status_code == 200
    assert session.interrupted == cleanup_fails
    assert session._unregistered_tool_branch is None
    messages = LogManager.load(conversation_id, lock=False).log.messages
    assert sum(m.call_id == "call_stop" for m in messages) == 1


def test_interrupt_cleanup_failure_still_cancels_hooks_and_notifies(client, approval):
    """One broken branch must not prevent the rest of the interrupt."""
    conversation_id, owner, viewer, tool_id = approval
    owner.pending_tools[tool_id].branch = "broken"
    viewer.pending_tools["other"] = ToolExecution(
        tool_id="other", tooluse=ToolUse("shell", [], "echo other"), branch="healthy"
    )
    owner._executing_tool_branches["running-broken"] = "broken"
    owner._executing_tool_branches["running-healthy"] = "healthy"
    attempted = []

    def close_branch(conversation_id, session, branch):
        attempted.append(branch)
        if branch == "broken":
            raise OSError("log unavailable")

    with (
        patch(
            "gptme.server.api_v2_sessions._close_revoked_calls",
            side_effect=close_branch,
        ),
        patch(
            "gptme.server.api_v2_sessions.list_pending_elicitations",
            return_value=["hook"],
        ),
        patch(
            "gptme.server.api_v2_sessions.cancel_pending_elicitations", return_value=1
        ) as cancel,
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": owner.id},
        )
    assert response.status_code == 200
    assert set(attempted) == {"broken", "healthy"}
    assert "running-broken" not in owner._revoked_tools
    assert "running-healthy" in owner._revoked_tools
    cancel.assert_called_once_with(conversation_id)
    for session in (owner, viewer):
        assert session.interrupted
        assert not session.pending_tools
        assert any(e["type"] == "interrupted" for e in session.events)


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("branch", ["main", "alternate"])
def test_revoked_results_precede_hook_context_in_compacted_view(
    client, branch, completed
):
    """All results stay contiguous in the active view and full branch history."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import _close_revoked_calls

    conversation_id = f"revoked-view-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    manager.branch(branch)
    manager.create_view("compacted", [Message("system", "summary")])
    manager.switch_view("compacted")
    # An earlier turn can have identical assistant text and interrupted output.
    manager.append(
        Message(
            "assistant",
            '@shell(call_one): {"command": "echo one"}\n@shell(call_two): {"command": "echo two"}',
            metadata={"tool_format": "tool"},
        )
    )
    manager.append(
        Message(
            "system",
            "Tool call interrupted before it returned a result.",
            call_id="old_call",
        )
    )
    # Imported messages can share second-resolution timestamps across roles.
    prompt = Message("user", "run both")
    manager.append(prompt)
    manager.append(
        Message(
            "assistant",
            '@shell(call_one): {"command": "echo one"}\n@shell(call_two): {"command": "echo two"}',
            timestamp=prompt.timestamp,
            metadata={"tool_format": "tool"},
        )
    )
    manager.append(Message("user", "hook follow-up"))
    if completed:
        manager.append(Message("system", "one finished", call_id="call_one"))
    with SessionManager.conversation_lock(conversation_id):
        _close_revoked_calls(conversation_id, session, branch)
        _close_revoked_calls(conversation_id, session, branch)
    saved = LogManager.load(conversation_id, branch=branch, lock=False)
    for messages in (saved.log.messages, saved.full_log.messages):
        call_index = max(
            i for i, m in enumerate(messages) if "@shell(call_one)" in m.content
        )
        assert [m.call_id for m in messages[call_index + 1 :]] == [
            "call_one",
            "call_two",
            None,
        ]
        assert messages[-1].content == "hook follow-up"
    from gptme.logmanager.eventlog import recover_messages

    recovery_dir = (
        saved.logdir if branch == "main" else saved.logdir / "branches" / branch
    )
    recovered = recover_messages(recovery_dir)
    assert recovered is not None
    assert [m.get("call_id") for m in recovered[-3:]] == [
        "call_one",
        "call_two",
        None,
    ]


@pytest.mark.parametrize("branch", ["main", "alternate"])
def test_cleanup_retry_reorders_already_completed_results(client, approval, branch):
    """Workers can finish after a failed interrupt and before its retry."""
    from gptme.logmanager import LogManager
    from gptme.logmanager.eventlog import recover_messages
    from gptme.message import Message

    conversation_id, owner, viewer, tool_id = approval
    manager = LogManager.load(conversation_id, lock=False)
    manager.branch(branch)
    manager.append(
        Message(
            "assistant",
            '@shell(call_retry): {"command": "echo hi"}',
            metadata={"tool_format": "tool"},
        )
    )
    manager.append(Message("user", "hook follow-up"))
    owner.pending_tools.clear()
    owner._executing_tools.add(tool_id)
    owner._executing_tool_epochs[tool_id] = owner.step_seq
    owner._executing_tool_branches[tool_id] = branch
    with patch(
        "gptme.server.api_v2_sessions._close_revoked_calls",
        side_effect=OSError("storage unavailable"),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": viewer.id},
        )
    assert response.status_code == 200
    assert tool_id not in owner._revoked_tools
    manager.append(Message("system", "finished during failure", call_id="call_retry"))
    owner._executing_tools.clear()
    owner._executing_tool_epochs.clear()
    owner._executing_tool_branches.clear()
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": viewer.id},
    )
    assert response.status_code == 200
    saved = LogManager.load(conversation_id, branch=branch, lock=False)
    assert [m.call_id for m in saved.log.messages[-2:]] == ["call_retry", None]
    recovery_dir = (
        saved.logdir if branch == "main" else saved.logdir / "branches" / branch
    )
    recovered = recover_messages(recovery_dir)
    assert recovered is not None
    assert [m.get("call_id") for m in recovered[-2:]] == ["call_retry", None]
    from gptme.llm.llm_anthropic import _prepare_messages_for_api
    from gptme.llm.llm_openai import _prepare_messages_for_api as prepare_openai
    from gptme.tools.shell import tool as shell_tool

    payload, _, _ = _prepare_messages_for_api(list(saved.log.messages), [shell_tool])
    result_message = next(
        m
        for m in payload
        if isinstance(m["content"], list)
        and any(b["type"] == "tool_result" for b in m["content"])
    )
    result_content = result_message["content"]
    assert isinstance(result_content, list)
    assert result_content[0]["type"] == "tool_result"
    openai_payload, _ = prepare_openai(
        list(saved.log.messages), "openai/gpt-4o", [shell_tool]
    )
    call_index = next(i for i, m in enumerate(openai_payload) if m.get("tool_calls"))
    assert openai_payload[call_index + 1]["role"] == "tool"
    assert not SessionManager.conversation_pending_call_cleanup(conversation_id)


@pytest.mark.parametrize("executing", [False, True])
def test_failed_registered_cleanup_blocks_turns_until_retry(
    client, approval, executing
):
    """Revoked work remains retryable after pending and executing state is gone."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import _start_step_thread

    conversation_id, owner, viewer, tool_id = approval
    manager = LogManager.load(conversation_id, lock=False)
    manager.append(
        Message(
            "assistant",
            '@shell(call_retry): {"command": "echo hi"}',
            metadata={"tool_format": "tool"},
        )
    )
    if executing:
        owner.pending_tools.clear()
        owner._executing_tools.add(tool_id)
        owner._executing_tool_epochs[tool_id] = owner.step_seq
        owner._executing_tool_branches[tool_id] = "main"
    with patch(
        "gptme.server.api_v2_sessions._close_revoked_calls",
        side_effect=OSError("storage unavailable"),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": viewer.id},
        )
    assert response.status_code == 200
    assert not owner.pending_tools
    # Simulate the worker exiting before another client retries interruption.
    owner._executing_tools.clear()
    owner._executing_tool_epochs.clear()
    owner._executing_tool_branches.clear()
    for route in ("step", "rerun"):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/{route}",
            json={"session_id": viewer.id, "model": "openai/gpt-4o"},
        )
        assert response.status_code == 409, (route, response.json)
    with patch("gptme.server.session_step.threading.Thread") as thread:
        assert not _start_step_thread(
            conversation_id,
            viewer,
            "openai/gpt-4o",
            manager.workspace,
            new_user_turn=True,
        )
    thread.assert_not_called()
    assert SessionManager._conversation_busy(conversation_id, [owner, viewer])
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": viewer.id},
    )
    assert response.status_code == 200
    messages = LogManager.load(conversation_id, lock=False).log.messages
    assert [m.call_id for m in messages if m.call_id] == ["call_retry"]
    assert not SessionManager._conversation_busy(conversation_id, [owner, viewer])


@pytest.mark.parametrize("generating", [False, True])
@pytest.mark.parametrize("marker", ["failed", "unregistered"])
def test_idle_sweep_preserves_pending_call_cleanup(
    client, approval, marker, generating
):
    from datetime import datetime, timedelta, timezone

    conversation_id, owner, viewer, _ = approval
    owner.pending_tools.clear()
    if marker == "failed":
        viewer._failed_cleanup_branches.add("main")
    else:
        viewer._unregistered_tool_branch = "main"
    viewer.last_activity = datetime.now(tz=timezone.utc) - timedelta(hours=2)
    viewer.generating = generating
    viewer.generating_since = viewer.last_activity if generating else None
    SessionManager.clean_inactive_sessions()
    assert SessionManager.get_session(viewer.id) is viewer
    assert SessionManager.conversation_pending_call_cleanup(conversation_id)


def test_unregistered_cleanup_blocks_every_reservation_path(client, approval):
    from gptme.logmanager import LogManager
    from gptme.server.session_step import (
        _drain_pending_tool_continuations,
        _start_acp_step_thread,
        _start_step_thread,
    )

    conversation_id, owner, viewer, _ = approval
    owner.pending_tools.clear()
    owner._unregistered_tool_branch = "main"
    manager = LogManager.load(conversation_id, lock=False)
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/rerun",
        json={"session_id": viewer.id},
    )
    assert response.status_code == 409
    with patch("gptme.server.session_step.threading.Thread") as thread:
        assert not _start_step_thread(
            conversation_id,
            viewer,
            "openai/gpt-4o",
            manager.workspace,
            new_user_turn=True,
        )
        assert not _start_acp_step_thread(conversation_id, viewer, manager.workspace)
        with patch.object(SessionManager, "pop_pending_continuation") as pop:
            assert not _drain_pending_tool_continuations(conversation_id)
        pop.assert_not_called()
    thread.assert_not_called()
    assert SessionManager._conversation_busy(conversation_id, [owner, viewer])


def test_live_unregistered_generation_reports_generation_in_progress(client, approval):
    conversation_id, owner, viewer, _ = approval
    owner.pending_tools.clear()
    owner.generating = True
    owner._unregistered_tool_branch = "main"
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/step",
        json={"session_id": viewer.id, "model": "openai/gpt-4o"},
    )
    assert response.status_code == 409
    assert response.json["error"] == "Generation already in progress"


@pytest.mark.parametrize("state", ["pending", "executing", "cleanup"])
def test_transcript_waits_for_native_tool_turn(client, approval, state):
    """Voice turns must not displace a call before interrupt can answer it."""
    from gptme.logmanager import LogManager

    conversation_id, owner, viewer, tool_id = approval
    owner.pending_tools[tool_id].tooluse = ToolUse(
        "shell", [], "echo hi", call_id="call_voice"
    )
    if state != "pending":
        owner.pending_tools.clear()
    if state == "executing":
        owner._executing_tools.add(tool_id)
        owner._executing_tool_epochs[tool_id] = owner.step_seq
    elif state == "cleanup":
        owner._failed_cleanup_branches.add("main")
    before = len(LogManager.load(conversation_id, lock=False).log.messages)
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/transcript",
        json={
            "turns": [
                {"role": "user", "text": "voice question"},
                {"role": "assistant", "text": "voice answer"},
            ],
            "call_metadata": {"call_sid": "test-voice-call"},
        },
    )
    assert response.status_code == 409
    assert response.json["retry"] is True
    assert len(LogManager.load(conversation_id, lock=False).log.messages) == before


def test_transcript_allows_non_native_pending_approval(client, approval):
    conversation_id, owner, viewer, tool_id = approval
    assert owner.pending_tools[tool_id].tooluse.call_id is None
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/transcript",
        json={
            "turns": [{"role": "user", "text": "voice after markdown tool"}],
            "call_metadata": {"call_sid": "test-non-native-voice"},
        },
    )
    assert response.status_code == 200
    assert response.json["messages_added"] == 1
    assert tool_id in owner.pending_tools


def test_transcript_can_follow_successfully_revoked_hung_tool(client, approval):
    conversation_id, owner, viewer, tool_id = approval
    owner.pending_tools.clear()
    owner._executing_tools.add(tool_id)
    owner._executing_tool_epochs[tool_id] = owner.step_seq
    owner._executing_tool_branches[tool_id] = "main"
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": viewer.id},
    )
    assert response.status_code == 200
    assert tool_id in owner._revoked_tools
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/transcript",
        json={
            "turns": [{"role": "user", "text": "voice after interruption"}],
            "call_metadata": {"call_sid": "test-revoked-voice"},
        },
    )
    assert response.status_code == 200
    assert response.json["messages_added"] == 1


@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("branch", ["main", "alternate"])
@pytest.mark.parametrize("interrupt_at", ["before_registration", "after_registration"])
def test_interrupt_answers_generated_reply_not_native_hook_reply(
    client, interrupt_at, branch, cleanup_fails
):
    """A completed native hook exchange must not hide the generated tool turn."""
    from gptme.config import ChatConfig
    from gptme.hooks import HookType, register_hook, unregister_hook
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import step

    conversation_id = f"interrupt-native-hook-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    manager.branch(branch)
    manager.append(Message("user", "run it"))
    manager.write()
    config = ChatConfig.load_or_create(manager.logdir, ChatConfig())
    config.tool_format = "tool"
    config.save()
    session.generating = True

    def native_hook(manager, **kwargs):
        yield Message(
            "assistant",
            '@shell(call_hook): {"command": "echo hook"}',
            metadata={"tool_format": "tool"},
        )
        yield Message("system", "hook finished", call_id="call_hook")

    def interrupt(*args, **kwargs):
        from contextlib import nullcontext

        with (
            patch(
                "gptme.server.api_v2_sessions._close_revoked_calls",
                side_effect=OSError("cleanup unavailable"),
            )
            if cleanup_fails
            else nullcontext()
        ):
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/interrupt",
                json={"session_id": session.id},
            )
        assert response.status_code == 200
        if cleanup_fails:
            assert SessionManager.conversation_pending_call_cleanup(conversation_id)
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/interrupt",
                json={"session_id": session.id},
            )
            assert response.status_code == 200

    register_hook("test_native_interrupt_hook", HookType.TURN_POST, native_hook)
    try:
        with (
            patch("gptme.server.session_step.prepare_execution_environment"),
            patch(
                "gptme.server.session_step._chat_complete",
                return_value=(
                    '@shell(call_original): {"command": "echo original"}',
                    None,
                ),
            ),
            patch("gptme.server.session_step.start_tool_execution"),
            patch(
                "gptme.server.session_step._try_auto_name_and_notify",
                side_effect=interrupt
                if interrupt_at == "before_registration"
                else None,
            ),
        ):
            step(
                conversation_id,
                session,
                "anthropic/claude-sonnet-4-5",
                manager.workspace,
                stream=False,
                branch=branch,
            )
        if interrupt_at == "after_registration":
            interrupt()
    finally:
        unregister_hook("test_native_interrupt_hook")

    messages = LogManager.load(conversation_id, branch=branch, lock=False).log.messages
    call_index = next(
        i
        for i, message in enumerate(messages)
        if "@shell(call_original)" in message.content
    )
    assert messages[call_index + 1].call_id == "call_original"
    assert "interrupted" in messages[call_index + 1].content
    assert messages[call_index + 2].content.startswith("@shell(call_hook)")
    assert messages[call_index + 3].call_id == "call_hook"
    assert not SessionManager.conversation_pending_call_cleanup(conversation_id)


@pytest.mark.parametrize("branch", ["main", "alternate"])
def test_interrupt_retained_reply_identity_after_compaction(client, branch):
    """An answered turn retained until continuation must not poison cleanup."""
    from gptme.logmanager import LogManager
    from gptme.message import Message

    conversation_id = f"compacted-interrupt-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    manager.branch(branch)
    request = Message(
        "assistant",
        '@shell(call_compacted): {"command": "echo hi"}',
        metadata={"tool_format": "tool"},
    )
    manager.append(request)
    manager.append(Message("system", "hi", call_id="call_compacted"))
    manager.create_view("compacted", [Message("system", "summary")])
    manager.switch_view("compacted")
    session._tool_reply_timestamps[branch] = request.timestamp
    session._unregistered_tool_branch = branch
    session.generating = True
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": session.id},
    )
    assert response.status_code == 200
    assert not SessionManager.conversation_pending_call_cleanup(conversation_id)
    saved = LogManager.load(conversation_id, branch=branch, lock=False)
    assert [m.content for m in saved._views["compacted"].messages] == ["summary"]
    assert sum(m.call_id == "call_compacted" for m in saved.full_log.messages) == 1
    assert not session._tool_reply_timestamps


def test_interrupt_captures_rerun_reply_identity_before_discarding_approvals(client):
    """A rerun's actual reply replaces any prior generated-turn identity."""
    from gptme.logmanager import LogManager
    from gptme.message import Message

    conversation_id = f"rerun-hook-interrupt-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    old = Message(
        "assistant",
        '@shell(call_old): {"command": "echo old"}',
        metadata={"tool_format": "tool"},
    )
    request = Message(
        "assistant",
        '@shell(call_rerun): {"command": "echo rerun"}',
        metadata={"tool_format": "tool"},
    )
    manager.append(old)
    manager.append(Message("system", "old", call_id="call_old"))
    manager.append(request)
    session._tool_reply_timestamps["main"] = old.timestamp
    session.pending_tools["rerun"] = ToolExecution(
        tool_id="rerun",
        tooluse=next(ToolUse.iter_from_content(request.content, "tool")),
        assistant_msg_timestamp=request.timestamp,
    )
    manager.append(
        Message(
            "assistant",
            '@shell(call_hook): {"command": "echo hook"}',
            metadata={"tool_format": "tool"},
        )
    )
    manager.append(Message("system", "hook", call_id="call_hook"))
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": session.id},
    )
    assert response.status_code == 200
    messages = LogManager.load(conversation_id, lock=False).log.messages
    index = next(
        i
        for i, message in enumerate(messages)
        if message.timestamp == request.timestamp
    )
    assert messages[index + 1].call_id == "call_rerun"
    assert not SessionManager.conversation_pending_call_cleanup(conversation_id)


def test_interrupt_retires_explicit_reply_removed_by_truncation(client):
    """Editing before a pending reply removes its calls and cleanup obligation."""
    from gptme.logmanager import LogManager
    from gptme.message import Message
    from gptme.server.session_step import _start_step_thread

    conversation_id = f"truncate-interrupt-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    manager.append(Message("user", "keep this"))
    user_index = len(manager.log.messages) - 1
    request = Message(
        "assistant",
        '@shell(call_truncate): {"command": "echo hi"}',
        metadata={"tool_format": "tool"},
    )
    manager.append(request)
    session.pending_tools["truncate"] = ToolExecution(
        tool_id="truncate",
        tooluse=next(ToolUse.iter_from_content(request.content, "tool")),
        assistant_msg_timestamp=request.timestamp,
    )
    session._tool_reply_timestamps["main"] = request.timestamp
    response = client.patch(
        f"/api/v2/conversations/{conversation_id}/messages/{user_index}?truncate=1",
        json={},
    )
    assert response.status_code == 200
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/interrupt",
        json={"session_id": session.id},
    )
    assert response.status_code == 200
    assert not session._tool_reply_timestamps
    assert not SessionManager.conversation_pending_call_cleanup(conversation_id)
    saved = LogManager.load(conversation_id, lock=False)
    assert saved.log.messages[-1].content == "keep this"
    assert not any(m.call_id for m in saved.log.messages)
    assert session.shell_wake_stopped
    with patch("gptme.server.session_step.threading.Thread") as thread:
        assert _start_step_thread(
            conversation_id,
            session,
            "openai/gpt-4o",
            manager.workspace,
            new_user_turn=True,
        )
    thread.assert_called_once()
    assert not session.shell_wake_stopped


def test_idle_stop_holds_shell_wakes(client):
    """A stop with nothing running still marks every session (#5617)."""
    conversation_id = f"idle-stop-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    other = SessionManager.create_session(conversation_id)
    try:
        assert not session.generating
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": session.id},
        )
        assert response.status_code == 200
        assert session.shell_wake_stopped is True
        assert other.shell_wake_stopped is True
        # Idle: nothing was revoked, so the step-scoped flag stays clear.
        assert session.interrupted is False
    finally:
        SessionManager.remove_session(other.id)


@pytest.mark.usefixtures("no_step_startup_wait")
@pytest.mark.parametrize("dispatched", [True, False])
def test_step_releases_shell_hold_only_when_dispatched(client, dispatched):
    """A failed /step leaves the user's stop in place (#5617)."""
    conversation_id = f"stop-step-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    # Another tab launched the job: resuming from this one releases it too.
    origin = SessionManager.create_session(conversation_id)
    session.shell_wake_stopped = True
    origin.shell_wake_stopped = True
    try:
        with patch(
            "gptme.server.api_v2_sessions._start_step_thread",
            side_effect=None if dispatched else RuntimeError("dispatch"),
        ):
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/step",
                json={"session_id": session.id, "model": "openai/gpt-4o"},
            )
        assert (response.status_code == 200) is dispatched
        assert session.shell_wake_stopped is not dispatched
        assert origin.shell_wake_stopped is not dispatched
    finally:
        SessionManager.remove_session(origin.id)
