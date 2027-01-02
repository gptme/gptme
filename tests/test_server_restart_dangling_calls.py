"""Native calls left unanswered by an earlier server run are closed on resume.

No provider is called: the tests assert the persisted log, the recovery log
and the payloads the provider adapters would build from it (gptme#5578).
"""

import uuid
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

pytest.importorskip("flask")

from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server.session_models import SessionManager, ToolExecution
from gptme.tools import ToolUse

CALLS = '@shell(call_a): {"command": "echo a"}\n\n@shell(call_b): {"command": "echo b"}'


def _conversation(client, branch: str = "main"):
    """A saved native reply: call_a answered, call_b not, then hook context."""
    conversation_id = f"restart-dangling-{uuid.uuid4().hex[:8]}"
    response = client.put(
        f"/api/v2/conversations/{conversation_id}", json={"prompt": "Test"}
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.json["session_id"])
    assert session is not None
    manager = LogManager.load(conversation_id, lock=False)
    config = ChatConfig.load_or_create(manager.logdir, ChatConfig())
    config.tool_format = "tool"
    config.save()
    if branch != "main":
        manager.branch(branch)
    manager.append(Message("user", "run both"))
    request = Message("assistant", CALLS, metadata={"tool_format": "tool"})
    manager.append(request)
    manager.append(Message("system", "a", call_id="call_a"))
    manager.append(Message("user", "hook context"))
    return conversation_id, session, manager, request


def _restart(conversation_id: str) -> None:
    """Drop every in-memory trace of the conversation, as a process exit does."""
    with SessionManager._lock:
        for session_id in SessionManager._conversation_sessions.pop(
            conversation_id, set()
        ):
            SessionManager._sessions.pop(session_id, None)
        SessionManager._conversation_locks.pop(conversation_id, None)


def _step(conversation_id, session, workspace, branch="main"):
    """Run one step; return the messages the provider was asked to answer."""
    from gptme.server.session_step import step

    sent: list[list[Message]] = []

    def complete(messages, *args, **kwargs):
        sent.append(list(messages))
        return "done", None

    session.generating = True
    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step._chat_complete", side_effect=complete),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
    ):
        step(
            conversation_id,
            session,
            "anthropic/claude-sonnet-4-5",
            workspace,
            branch=branch,
            stream=False,
        )
    return sent


def _assert_adjacent(messages: list[Message], request: Message) -> None:
    index = next(
        i
        for i, m in enumerate(messages)
        if m.role == "assistant" and m.content == request.content
    )
    assert [m.call_id for m in messages[index + 1 : index + 3]] == ["call_a", "call_b"]
    assert messages[index + 1].content == "a"
    assert "interrupted" in messages[index + 2].content
    # Provider preparation may merge the following user turns.
    assert messages[index + 3].content.startswith("hook context")
    assert sum(m.call_id == "call_b" for m in messages) == 1


def _assert_provider_payloads(messages: list[Message]) -> None:
    from gptme.llm.llm_anthropic import _prepare_messages_for_api
    from gptme.llm.llm_openai import _prepare_messages_for_api as prepare_openai
    from gptme.tools.shell import tool as shell_tool

    payload, _, _ = _prepare_messages_for_api(list(messages), [shell_tool])
    use_index = next(
        i
        for i, m in enumerate(payload)
        if isinstance(m["content"], list)
        and any(b["type"] == "tool_use" for b in m["content"])
    )
    # Results come right after the call, in call order, before any text.
    result_ids = []
    for message in payload[use_index + 1 :]:
        content = message["content"]
        assert isinstance(content, list)
        blocks = [b for b in content if b["type"] == "tool_result"]
        result_ids += [b["tool_use_id"] for b in blocks]
        if len(blocks) < len(content):
            break
    assert result_ids == ["call_a", "call_b"]

    openai_payload, _ = prepare_openai(list(messages), "openai/gpt-4o", [shell_tool])
    call_index = next(i for i, m in enumerate(openai_payload) if m.get("tool_calls"))
    assert [
        m.get("tool_call_id") for m in openai_payload[call_index + 1 : call_index + 3]
    ] == [
        "call_a",
        "call_b",
    ]


@pytest.mark.parametrize("branch", ["main", "alt"])
def test_restart_after_failed_cleanup_repairs_before_provider(client, branch):
    """Failed interrupt cleanup lost with the process must not reach a provider."""
    from gptme.logmanager.eventlog import recover_messages

    conversation_id, owner, manager, request = _conversation(client, branch)
    owner.pending_tools["b"] = ToolExecution(
        tool_id="b",
        tooluse=list(ToolUse.iter_from_content(CALLS, "tool"))[1],
        branch=branch,
        assistant_msg_timestamp=request.timestamp,
    )
    with patch(
        "gptme.server.api_v2_sessions._close_revoked_calls",
        side_effect=OSError("storage unavailable"),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/interrupt",
            json={"session_id": owner.id},
        )
    assert response.status_code == 200
    assert SessionManager.conversation_pending_call_cleanup(conversation_id)

    _restart(conversation_id)
    assert not SessionManager.conversation_pending_call_cleanup(conversation_id)
    session = SessionManager.create_session(conversation_id)
    LogManager.load(conversation_id, branch=branch, lock=False).append(
        Message("user", "after restart")
    )
    sent = _step(conversation_id, session, manager.workspace, branch)

    assert session.last_error is None
    assert len(sent) == 1
    _assert_adjacent(sent[0], request)
    _assert_provider_payloads(sent[0])
    saved = LogManager.load(conversation_id, branch=branch, lock=False).log.messages
    _assert_adjacent(saved, request)
    assert [m.content for m in saved[-2:]] == ["after restart", "done"]
    recovery_dir = (
        manager.logdir if branch == "main" else manager.logdir / "branches" / branch
    )
    recovered = recover_messages(recovery_dir)
    assert recovered is not None
    recovered_ids = [m.get("call_id") for m in recovered]
    first = recovered_ids.index("call_a")
    assert recovered_ids[first : first + 2] == ["call_a", "call_b"]
    assert recovered[first + 2]["content"] == "hook context"
    if branch != "main":
        main = LogManager.load(conversation_id, lock=False).log.messages
        assert not any(m.call_id == "call_b" for m in main)


def test_session_deletion_then_new_session_repairs_pending_approval(client):
    """Deleting the owner drops its approval; the next session closes the call."""
    conversation_id, owner, manager, request = _conversation(client)
    owner.pending_tools["b"] = ToolExecution(
        tool_id="b",
        tooluse=list(ToolUse.iter_from_content(CALLS, "tool"))[1],
        assistant_msg_timestamp=request.timestamp,
    )
    response = client.delete(f"/api/v2/sessions/{owner.id}")
    assert response.status_code == 200
    session = SessionManager.create_session(conversation_id)
    sent = _step(conversation_id, session, manager.workspace)
    assert len(sent) == 1
    _assert_adjacent(sent[0], request)
    _assert_provider_payloads(sent[0])


@pytest.mark.parametrize("earlier_run", [False, True])
def test_result_names_a_restart_only_for_an_earlier_run(client, earlier_run):
    """The model is told when the process that made an unanswered call is gone."""
    conversation_id, _, manager, request = _conversation(client)
    if earlier_run:
        old = replace(request, timestamp=datetime(2020, 1, 1, tzinfo=timezone.utc))
        manager.map_logs(lambda log: [old if m is request else m for m in log])
        request = old
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    sent = _step(conversation_id, session, manager.workspace)

    _assert_adjacent(sent[0], request)
    result = next(m for m in sent[0] if m.call_id == "call_b")
    assert ("gptme server restarted" in result.content) is earlier_run
    assert ("outcome is unknown" in result.content) is earlier_run


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("branch", ["main", "alt"])
@pytest.mark.parametrize("repair_first", [False, True])
def test_deleted_worker_cannot_append_a_second_native_result(
    client, fails, branch, repair_first
):
    """Repair may precede a deleted worker's success or failure, never its result."""
    import threading

    from gptme.server.session_step import start_tool_execution

    conversation_id, owner, manager, request = _conversation(client, branch)
    owner.pending_tools["b"] = ToolExecution(
        tool_id="b",
        tooluse=list(ToolUse.iter_from_content(CALLS, "tool"))[1],
        branch=branch,
        auto_confirm=True,
        assistant_msg_timestamp=request.timestamp,
    )
    started = threading.Event()
    finish = threading.Event()

    def execute(*args, **kwargs):
        started.set()
        assert finish.wait(10)
        if fails:
            raise RuntimeError("deleted worker failed")
        return [Message("system", "deleted worker finished", call_id="call_b")]

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.tools.ToolUse.execute", side_effect=execute),
        patch("gptme.server.session_step._start_step_thread") as continuation,
    ):
        thread = start_tool_execution(
            conversation_id,
            owner,
            "b",
            None,
            "local/test",
            ChatConfig(),
            branch=branch,
        )
        try:
            assert started.wait(5)
            response = client.delete(f"/api/v2/sessions/{owner.id}")
            assert response.status_code == 200
            assert SessionManager.get_session(owner.id) is None
            if not repair_first:
                finish.set()
                thread.join(5)
                assert not thread.is_alive()
            session = SessionManager.create_session(conversation_id)
            sent = _step(conversation_id, session, manager.workspace, branch)
            assert len(sent) == 1
            _assert_adjacent(sent[0], request)
        finally:
            finish.set()
            thread.join(5)
    assert not thread.is_alive()
    continuation.assert_not_called()
    messages = LogManager.load(conversation_id, branch=branch, lock=False).log.messages
    _assert_adjacent(messages, request)
    _assert_provider_payloads(messages)
    late_output = messages[-1] if repair_first else messages[-2]
    assert late_output.call_id is None
    assert (
        "deleted worker failed" if fails else "deleted worker finished"
    ) in late_output.content


def test_transcript_after_restart_follows_closed_calls(client):
    conversation_id, _, _, request = _conversation(client)
    _restart(conversation_id)
    response = client.post(
        f"/api/v2/conversations/{conversation_id}/transcript",
        json={
            "turns": [{"role": "user", "text": "voice turn"}],
            "call_metadata": {"call_sid": "CA1"},
        },
    )
    assert response.status_code == 200, response.json
    saved = LogManager.load(conversation_id, lock=False).log.messages
    _assert_adjacent(saved, request)
    assert saved[-1].content == "voice turn"


@pytest.mark.parametrize("compacted", [False, True])
def test_failed_repair_rejects_instead_of_admitting_history(client, compacted):
    conversation_id, _, manager, _ = _conversation(client)
    if compacted:
        manager.create_view("compacted", [Message("system", "summary")])
        manager.switch_view("compacted")
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    before = LogManager.load(conversation_id, lock=False).log.messages
    with patch(
        "gptme.logmanager.LogManager.map_logs",
        side_effect=OSError("storage unavailable"),
    ):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/transcript",
            json={
                "turns": [{"role": "user", "text": "voice turn"}],
                "call_metadata": {"call_sid": "CA2"},
            },
        )
        assert response.status_code == 503
        assert response.json["retry"] is True
        with pytest.raises(RuntimeError, match="unanswered tool calls"):
            _step(conversation_id, session, manager.workspace)
    assert LogManager.load(conversation_id, lock=False).log.messages == before


@pytest.mark.parametrize("compacted", [False, True])
def test_live_pending_call_is_not_repaired(client, compacted):
    """A call a live session still owns keeps waiting for its real result."""
    from gptme.server.session_step import _repair_dangling_calls

    conversation_id, owner, manager, request = _conversation(client)
    if compacted:
        manager.create_view("compacted", [Message("system", "summary")])
        manager.switch_view("compacted")
    owner.pending_tools["b"] = ToolExecution(
        tool_id="b",
        tooluse=list(ToolUse.iter_from_content(CALLS, "tool"))[1],
        assistant_msg_timestamp=request.timestamp,
    )
    try:
        with SessionManager.conversation_lock(conversation_id):
            assert not _repair_dangling_calls(conversation_id, "main")
        owner.pending_tools.clear()
        owner._executing_tools.add("b")
        owner._executing_tool_branches["b"] = "main"
        with SessionManager.conversation_lock(conversation_id):
            assert not _repair_dangling_calls(conversation_id, "main")
    finally:
        owner.pending_tools.clear()
        owner._executing_tools.clear()
        owner._executing_tool_branches.clear()
    messages = LogManager.load(conversation_id, lock=False).full_log.messages
    assert not any(m.call_id == "call_b" for m in messages)


@pytest.mark.parametrize("admission", ["step", "transcript"])
def test_revoked_worker_does_not_block_repair_of_a_newer_call(client, admission):
    """An interrupted older worker no longer owns the latest dangling call."""
    conversation_id, owner, manager, request = _conversation(client)
    owner._executing_tools.add("old")
    owner._executing_tool_branches["old"] = "main"
    owner._executing_tool_epochs["old"] = owner.step_seq - 1
    owner._revoked_tools.add("old")
    try:
        if admission == "step":
            sent = _step(conversation_id, owner, manager.workspace)
            assert len(sent) == 1
            _assert_adjacent(sent[0], request)
            _assert_provider_payloads(sent[0])
        else:
            response = client.post(
                f"/api/v2/conversations/{conversation_id}/transcript",
                json={
                    "turns": [{"role": "user", "text": "voice turn"}],
                    "call_metadata": {"call_sid": "revoked-old-worker"},
                },
            )
            assert response.status_code == 200, response.json
        saved = LogManager.load(conversation_id, lock=False).log.messages
        _assert_adjacent(saved, request)
    finally:
        owner._executing_tools.clear()
        owner._executing_tool_branches.clear()
        owner._executing_tool_epochs.clear()
        owner._revoked_tools.clear()


@pytest.mark.parametrize("admission", ["step", "transcript"])
def test_restart_repairs_completed_results_displaced_by_hook_context(client, admission):
    """A result written after failed cleanup still needs ordering repair on resume."""
    conversation_id, _, manager, request = _conversation(client)
    manager.append(Message("system", "b", call_id="call_b"))
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    if admission == "step":
        sent = _step(conversation_id, session, manager.workspace)
        assert len(sent) == 1
    else:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/transcript",
            json={
                "turns": [{"role": "user", "text": "voice turn"}],
                "call_metadata": {"call_sid": "completed-displaced"},
            },
        )
        assert response.status_code == 200, response.json
    messages = LogManager.load(conversation_id, lock=False).log.messages
    index = next(i for i, m in enumerate(messages) if m.content == request.content)
    assert [m.call_id for m in messages[index + 1 : index + 3]] == ["call_a", "call_b"]
    assert messages[index + 2].content == "b"
    assert messages[index + 3].content == "hook context"
    _assert_provider_payloads(messages)


def test_answered_history_is_not_rewritten(client):
    """A complete native turn costs no rewrite or edit event on every step."""
    conversation_id, session, manager, _ = _conversation(client)
    LogManager.load(conversation_id, lock=False).map_logs(
        lambda msgs: msgs[:-1] + [Message("system", "b", call_id="call_b"), msgs[-1]]
    )
    # Some tools return several results per call; that is not a displaced turn.
    _append_turn(
        conversation_id,
        Message("assistant", CALLS, metadata={"tool_format": "tool"}),
        Message("system", "a1", call_id="call_a"),
        Message("system", "a2", call_id="call_a"),
        Message("system", "b", call_id="call_b"),
    )
    with patch("gptme.logmanager.LogManager.map_logs") as rewrite:
        sent = _step(conversation_id, session, manager.workspace)
    assert len(sent) == 1
    rewrite.assert_not_called()


def _append_turn(conversation_id: str, *messages: Message, branch="main") -> None:
    manager = LogManager.load(conversation_id, branch=branch, lock=False)
    for message in messages:
        manager.append(message)


@pytest.mark.parametrize("admission", ["step", "transcript"])
def test_older_unanswered_call_behind_a_completed_turn_is_closed(client, admission):
    """Every malformed turn is settled, not only the latest native reply."""
    conversation_id, _, manager, request = _conversation(client)
    newer = Message(
        "assistant",
        '@shell(call_c): {"command": "echo c"}',
        metadata={"tool_format": "tool"},
    )
    _append_turn(
        conversation_id,
        newer,
        Message("system", "c", call_id="call_c"),
        Message("user", "next"),
    )
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    if admission == "step":
        sent = _step(conversation_id, session, manager.workspace)
        assert len(sent) == 1
        _assert_adjacent(sent[0], request)
        _assert_provider_payloads(sent[0])
    else:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/transcript",
            json={
                "turns": [{"role": "user", "text": "voice turn"}],
                "call_metadata": {"call_sid": "older-dangling"},
            },
        )
        assert response.status_code == 200, response.json
    saved = LogManager.load(conversation_id, lock=False).log.messages
    _assert_adjacent(saved, request)
    _assert_provider_payloads(saved)
    index = next(i for i, m in enumerate(saved) if m.content == newer.content)
    assert [(m.role, m.content) for m in saved[index + 1 : index + 3]] == [
        ("system", "c"),
        ("user", "next"),
    ]
    # Settled history stays settled.
    with patch("gptme.logmanager.LogManager.map_logs") as rewrite:
        _step(conversation_id, session, manager.workspace)
    rewrite.assert_not_called()


def test_older_repair_keeps_the_result_of_a_reused_call_id(client):
    """Closing an older call must not take the result of a later same-id call."""
    conversation_id, _, manager, request = _conversation(client)
    newer = Message(
        "assistant",
        '@shell(call_b): {"command": "echo newer"}',
        metadata={"tool_format": "tool"},
    )
    _append_turn(conversation_id, newer, Message("system", "newer", call_id="call_b"))
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    assert len(_step(conversation_id, session, manager.workspace)) == 1
    saved = LogManager.load(conversation_id, lock=False).log.messages
    index = next(i for i, m in enumerate(saved) if m.content == request.content)
    assert [m.call_id for m in saved[index + 1 : index + 3]] == ["call_a", "call_b"]
    assert "interrupted" in saved[index + 2].content
    index = next(i for i, m in enumerate(saved) if m.content == newer.content)
    assert saved[index + 1].content == "newer"
    assert sum(m.call_id == "call_b" for m in saved) == 2


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize(
    ("admission", "branch"),
    [("step", "main"), ("transcript", "main"), ("step", "alternate")],
)
def test_restart_repairs_call_omitted_from_compacted_view(
    client, admission, branch, checkpoint
):
    """A clean active view must not hide an unanswered call in stored history."""
    from gptme.logmanager.eventlog import recover_messages

    conversation_id, _, manager, request = _conversation(client, branch)
    manager.create_view("compacted", [Message("system", "summary")])
    manager.switch_view("compacted")
    manager.append(Message("user", "continue from summary"))
    if checkpoint:
        event_dir = (
            manager.logdir if branch == "main" else manager.logdir / "branches" / branch
        )
        # Put the repair edit at the periodic checkpoint boundary.
        from gptme.logmanager import eventlog

        while eventlog.sequence_number(event_dir) % eventlog.CHECKPOINT_INTERVAL:
            eventlog.append_next_event(
                event_dir,
                lambda seq: eventlog.build_message_edit_event(
                    seq, manager._branches[branch].messages
                ),
            )
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    if admission == "step":
        sent = _step(conversation_id, session, manager.workspace, branch=branch)
        assert len(sent) == 1
    else:
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/transcript",
            json={
                "turns": [{"role": "user", "text": "voice turn"}],
                "call_metadata": {"call_sid": "compacted-dangling"},
            },
        )
        assert response.status_code == 200, response.json
    saved = LogManager.load(conversation_id, branch=branch, lock=False)
    # Only main restores its selected view on reload; named branches still
    # own stored views, even though a fresh step uses their branch log.
    assert all(m.content != request.content for m in saved._views["compacted"].messages)
    if branch == "main":
        assert saved.current_view == "compacted"
    _assert_adjacent(list(saved.full_log.messages), request)
    _assert_provider_payloads(list(saved.full_log.messages))
    _assert_adjacent(list(saved._branches[branch].messages), request)
    recovery_dir = (
        saved.logdir if branch == "main" else saved.logdir / "branches" / branch
    )
    recovered = recover_messages(recovery_dir)
    assert recovered is not None
    recovered_ids = [m.get("call_id") for m in recovered]
    first = recovered_ids.index("call_a")
    assert recovered_ids[first : first + 2] == ["call_a", "call_b"]
    assert "interrupted" in recovered[first + 1]["content"]
    assert recovered[first + 2]["content"] == "hook context"
    assert recovered == [m.to_dict() for m in saved._branches[branch].messages]
    # The full history is now settled, so a clean view still costs no rewrite.
    with patch("gptme.logmanager.LogManager.map_logs") as rewrite:
        _step(conversation_id, session, manager.workspace, branch=branch)
    rewrite.assert_not_called()


@pytest.mark.parametrize("branch", ["main", "alternate"])
def test_restart_repairs_call_only_in_lossless_archive(client, branch):
    """Manual compaction can omit the call from the branch as well as the view."""
    conversation_id, _, manager, request = _conversation(client, branch)
    manager.preserve_lossless_log()
    manager.log = [Message("system", "summary"), Message("user", "continue")]
    manager.write()
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    assert len(_step(conversation_id, session, manager.workspace, branch=branch)) == 1
    saved = LogManager.load(conversation_id, branch=branch, lock=False)
    assert all(m.content != request.content for m in saved.log.messages)
    _assert_adjacent(list(saved.full_log.messages), request)
    _assert_provider_payloads(list(saved.full_log.messages))
    if branch != "main":
        # Repairing a named branch must not add its result to main.
        main = LogManager.load(conversation_id, lock=False)
        assert not any(m.call_id == "call_b" for m in main.full_log.messages)
    with patch("gptme.logmanager.LogManager.map_logs") as rewrite:
        _step(conversation_id, session, manager.workspace, branch=branch)
    rewrite.assert_not_called()


def test_older_call_is_closed_in_compacted_view_and_full_history(client):
    """The active view decides; every stored copy gets the same single result."""
    conversation_id, _, _, request = _conversation(client)
    manager = LogManager.load(conversation_id, lock=False)
    newer = [
        Message(
            "assistant",
            '@shell(call_c): {"command": "echo c"}',
            metadata={"tool_format": "tool"},
        ),
        Message("system", "c", call_id="call_c"),
        Message("user", "next"),
    ]
    for message in newer:
        manager.append(message)
    manager.create_view(
        "compacted", [Message("system", "summary"), *manager.log.messages[-6:]]
    )
    manager.switch_view("compacted")
    manager.write()
    _restart(conversation_id)
    session = SessionManager.create_session(conversation_id)
    assert len(_step(conversation_id, session, manager.workspace)) == 1
    saved = LogManager.load(conversation_id, lock=False)
    closed = []
    for messages in (saved._views["compacted"].messages, saved.full_log.messages):
        _assert_adjacent(list(messages), request)
        closed.append(next(m for m in messages if m.call_id == "call_b"))
    assert closed[0].timestamp == closed[1].timestamp


@pytest.mark.usefixtures("manual_approval", "no_step_startup_wait")
@pytest.mark.parametrize("endpoint", ["step", "rerun"])
def test_discarded_approval_is_closed_before_the_new_user_turn(client, endpoint):
    """A new turn that discards an unanswered approval keeps its call answered.

    The user message is saved before /step runs, so the result has to be
    inserted ahead of it rather than appended (gptme#5565).
    """
    conversation_id, owner, manager, request = _conversation(client)
    LogManager.load(conversation_id, lock=False).append(Message("user", "new turn"))
    owner.pending_tools["b"] = ToolExecution(
        tool_id="b",
        tooluse=list(ToolUse.iter_from_content(CALLS, "tool"))[1],
        assistant_msg_timestamp=request.timestamp,
    )
    with patch("gptme.server.api_v2_sessions._start_step_thread"):
        response = client.post(
            f"/api/v2/conversations/{conversation_id}/{endpoint}",
            json={"session_id": owner.id, "model": "anthropic/claude-sonnet-4-5"},
        )
    assert response.status_code == 200
    if endpoint == "rerun":
        # A rerun re-registers the reply's calls, so none is left unanswered.
        assert sorted(t.tooluse.call_id for t in owner.pending_tools.values()) == [
            "call_a",
            "call_b",
        ]
        return
    assert not owner.pending_tools

    sent = _step(conversation_id, owner, manager.workspace)
    assert owner.last_error is None
    assert len(sent) == 1
    _assert_adjacent(sent[0], request)
    _assert_provider_payloads(sent[0])
    saved = LogManager.load(conversation_id, lock=False).log.messages
    _assert_adjacent(saved, request)
    assert [m.content for m in saved[-2:]] == ["new turn", "done"]


def test_a2a_turn_closes_the_approval_it_supersedes(client):
    """A new user turn started directly (A2A) closes the discarded call too."""
    import time

    from gptme.server.session_step import _start_step_thread

    conversation_id, owner, manager, request = _conversation(client)
    LogManager.load(conversation_id, lock=False).append(Message("user", "new turn"))
    owner.pending_tools["b"] = ToolExecution(
        tool_id="b",
        tooluse=list(ToolUse.iter_from_content(CALLS, "tool"))[1],
        assistant_msg_timestamp=request.timestamp,
    )
    sent: list[list[Message]] = []

    def complete(messages, *args, **kwargs):
        sent.append(list(messages))
        return "done", None

    with (
        patch("gptme.server.session_step.prepare_execution_environment"),
        patch("gptme.server.session_step._chat_complete", side_effect=complete),
        patch("gptme.server.session_step._try_auto_name_and_notify"),
    ):
        assert _start_step_thread(
            conversation_id,
            owner,
            "anthropic/claude-sonnet-4-5",
            manager.workspace,
            stream=False,
            new_user_turn=True,
        )
        deadline = time.monotonic() + 30
        while owner.generating and time.monotonic() < deadline:
            time.sleep(0.05)
    assert not owner.generating
    assert owner.last_error is None
    assert not owner.pending_tools
    assert len(sent) == 1
    _assert_adjacent(sent[0], request)
    _assert_provider_payloads(sent[0])
    saved = LogManager.load(conversation_id, lock=False).log.messages
    _assert_adjacent(saved, request)
    assert [m.content for m in saved[-2:]] == ["new turn", "done"]
