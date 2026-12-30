"""Tests for Anthropic provider-native on-demand compaction."""

from unittest.mock import MagicMock, patch

import pytest
from anthropic.types.beta import BetaCompactionBlock

from gptme.llm.llm_anthropic import _compaction_betas_kwargs, _prepare_messages_for_api
from gptme.message import Message, MessageMetadata
from gptme.tools.autocompact import _resume_via_llm
from gptme.tools.autocompact import native_anthropic as native
from gptme.tools.autocompact.resume import _apply_native_compaction

BLOCK = {
    "type": "compaction",
    "content": "summary of old messages",
    "encrypted_content": "enc-123",
    "signature": "sig-abc",
}


def _mock_client(supported: bool) -> MagicMock:
    client = MagicMock()
    client.beta.models.retrieve.return_value = MagicMock(
        capabilities=MagicMock(
            compaction=MagicMock(
                supported=supported, summarize=MagicMock(supported=supported)
            )
        )
    )
    return client


def test_capability_lookup_supported(monkeypatch):
    client = _mock_client(True)
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(native, "_capability_cache", {})
    assert native.anthropic_compaction_supported("claude-test") is True


def test_capability_lookup_unsupported(monkeypatch):
    client = _mock_client(False)
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(native, "_capability_cache", {})
    assert native.anthropic_compaction_supported("claude-test") is False


def test_capability_lookup_error_falls_back(monkeypatch):
    client = _mock_client(True)
    client.beta.models.retrieve.side_effect = RuntimeError("api down")
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(native, "_capability_cache", {})
    assert native.anthropic_compaction_supported("claude-test") is False


def test_capability_lookup_cached(monkeypatch):
    client = _mock_client(True)
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(native, "_capability_cache", {})
    assert native.anthropic_compaction_supported("claude-test") is True
    client.beta.models.retrieve.side_effect = RuntimeError("should not re-call")
    assert native.anthropic_compaction_supported("claude-test") is True


def test_native_compact_returns_block_message(monkeypatch):
    response = MagicMock()
    block = BetaCompactionBlock(
        type="compaction", content="summary", encrypted_content="enc", signature="sig"
    )
    response.content = [block]
    client = MagicMock()
    client.beta.messages.create.return_value = response
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(
        "gptme.llm.llm_anthropic._prepare_messages_for_api",
        lambda msgs, tools, model=None: (
            [{"role": "user", "content": "old"}],
            [],
            None,
        ),
    )

    msgs = [Message("user", "old message")]
    result = native.anthropic_native_compact(msgs, "claude-test")
    assert result is not None
    assert result.role == "assistant"
    block_meta = result.metadata and result.metadata.get("anthropic_compaction_block")
    assert block_meta == {
        "type": "compaction",
        "content": "summary",
        "encrypted_content": "enc",
        "signature": "sig",
    }
    _, kwargs = client.beta.messages.create.call_args
    assert kwargs["betas"] == [native.COMPACT_BETA]
    assert kwargs["compaction"] == {"type": "summarize"}


def test_native_compact_round_trips_complete_sdk_block(monkeypatch, tmp_path):
    """Signed blocks retain tool changes and extra fields through JSONL/replay."""
    import json

    from gptme.logmanager import Log

    payload = {
        **BLOCK,
        "tool_changes": [
            {
                "type": "tool_removal",
                "tool": {"type": "tool_reference", "name": "old_tool"},
            }
        ],
        "future_provider_field": {"opaque": ["preserve", "verbatim"]},
    }
    block = BetaCompactionBlock.model_validate(payload)
    client = MagicMock()
    client.beta.messages.create.return_value.content = [block]
    monkeypatch.setattr(native, "_client", lambda: client)

    result = native.anthropic_native_compact(
        [
            Message("system", "System prompt"),
            Message("user", "old question"),
            Message("assistant", "old answer"),
        ],
        "claude-test",
    )
    assert result is not None
    assert BLOCK["content"] in result.content
    serialized = json.loads(json.dumps(result.to_dict()))
    assert serialized["metadata"]["anthropic_compaction_block"] == payload
    logfile = tmp_path / "conversation.jsonl"
    logfile.write_text(json.dumps(serialized) + "\n")
    restored = Log.read_jsonl(logfile).messages[0]
    replay, _, _ = _prepare_messages_for_api(
        [Message("system", "System prompt"), restored, Message("user", "continue")],
        None,
    )
    replay_content = replay[0]["content"]
    assert isinstance(replay_content, list)
    assert replay_content[0] == payload


def test_native_compact_no_signed_block_returns_none(monkeypatch):
    response = MagicMock()
    response.content = [MagicMock(type="text", text="hi")]
    client = MagicMock()
    client.beta.messages.create.return_value = response
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(
        "gptme.llm.llm_anthropic._prepare_messages_for_api",
        lambda msgs, tools, model=None: ([], [], None),
    )
    assert (
        native.anthropic_native_compact([Message("user", "x")], "claude-test") is None
    )


def test_native_compact_request_failure_returns_none(monkeypatch):
    client = MagicMock()
    client.beta.messages.create.side_effect = RuntimeError("overloaded")
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(
        "gptme.llm.llm_anthropic._prepare_messages_for_api",
        lambda msgs, tools, model=None: ([], [], None),
    )
    assert (
        native.anthropic_native_compact([Message("user", "x")], "claude-test") is None
    )


def test_replay_block_is_first_message_and_dropped_from_rest():
    block_msg = Message(
        "assistant",
        "[compacted]",
        metadata={"anthropic_compaction_block": dict(BLOCK)},
    )
    messages = [
        Message("system", "System prompt"),
        block_msg,
        Message("user", "recent question"),
    ]
    messages_dicts, _, _ = _prepare_messages_for_api(messages, None)
    assert messages_dicts[0]["role"] == "user"
    content = messages_dicts[0]["content"]
    assert isinstance(content, list)
    assert content[0] == BLOCK
    # The block placeholder message must not be duplicated in the replay
    flat = str(messages_dicts)
    assert flat.count("sig-abc") == 1
    assert any("recent question" in str(m["content"]) for m in messages_dicts[1:])


def test_no_block_leaves_messages_unchanged():
    messages = [Message("system", "System prompt"), Message("user", "hi")]
    messages_dicts, _, _ = _prepare_messages_for_api(messages, None)
    assert all(
        not isinstance(part, dict) or part.get("type") != "compaction"
        for m in messages_dicts
        for part in (m["content"] if isinstance(m["content"], list) else [])
    )


@pytest.mark.slow
def test_replay_kwargs_accepted_by_nonbeta_endpoints():
    """Once a conversation carries a compaction block, every later request goes
    through the non-beta ``messages.create``/``.stream``. Those endpoints reject
    a ``betas`` kwarg outright, so the beta flag must travel as an
    ``anthropic-beta`` request header (issue #5232)."""
    import inspect

    import anthropic

    msgs = [
        Message("system", "System prompt"),
        Message(
            "assistant",
            "[compacted]",
            metadata={"anthropic_compaction_block": dict(BLOCK)},
        ),
        Message("user", "recent question"),
    ]
    kwargs = _compaction_betas_kwargs(msgs)

    client = anthropic.Anthropic(api_key="test-key")
    for endpoint in (client.messages.create, client.messages.stream):
        inspect.signature(endpoint).bind(
            model="claude-test",
            messages=[],
            system=[],
            max_tokens=1,
            **kwargs,
        )
    assert kwargs["extra_headers"]["anthropic-beta"] == native.COMPACT_BETA


def test_replay_sends_beta_header_and_block_on_the_wire():
    """The signature check above only proves the SDK accepts ``extra_headers``.
    Run both replay paths (``messages.create`` and ``messages.stream``) through
    the real SDK against a mock transport and inspect the recorded requests:
    each must carry the ``anthropic-beta`` header and the unchanged signed
    block."""
    import json

    import anthropic
    import httpx2

    msgs = [
        Message("system", "System prompt"),
        Message(
            "assistant",
            "[compacted]",
            metadata={"anthropic_compaction_block": dict(BLOCK)},
        ),
        Message("user", "recent question"),
    ]
    kwargs = _compaction_betas_kwargs(msgs)
    prepared, system_msgs, _ = _prepare_messages_for_api(msgs, None)

    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = anthropic.Anthropic(
        api_key="test-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    call: dict = {
        "model": "claude-test",
        "messages": prepared,
        "system": system_msgs,
        "max_tokens": 1,
        **kwargs,
    }
    client.messages.create(**call)
    with client.messages.stream(**call):
        pass

    assert len(seen) == 2
    for request in seen:
        assert request.headers["anthropic-beta"] == native.COMPACT_BETA
        body = json.loads(request.content)
        assert body["messages"][0]["content"][0] == BLOCK


def test_replay_kwargs_empty_without_block():
    msgs = [Message("system", "System prompt"), Message("user", "hi")]
    assert _compaction_betas_kwargs(msgs) == {}


def _conversation_msgs():
    return [
        Message("system", "System prompt"),
        Message("user", "Old question 1"),
        Message("assistant", "Old answer 1"),
        Message("user", "Old question 2"),
        Message("assistant", "Old answer 2"),
        Message("user", "Old question 3"),
        Message("assistant", "Old answer 3"),
        Message("user", "recent question"),
        Message("assistant", "recent answer"),
    ]


def test_apply_native_compaction_applies_view(monkeypatch):
    manager = MagicMock()
    manager.workspace = None
    manager.logdir = None
    manager.current_branch = "main"

    block_msg = Message(
        "assistant",
        "[compacted]",
        metadata={"anthropic_compaction_block": dict(BLOCK)},
    )
    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda m: True)
    monkeypatch.setattr(native, "anthropic_native_compact", lambda *a, **k: block_msg)

    model_meta = MagicMock()
    model_meta.full = "anthropic/claude-test"
    model_meta.model = "claude-test"

    msgs = _conversation_msgs()
    from gptme.logmanager import prepare_messages

    prepared = prepare_messages(msgs)
    results = list(
        _apply_native_compaction(
            manager,
            prepared,
            use_view_branch=False,
            compact_instructions=None,
            keep_recent_tokens=1,
            keep_head=0,
            model_meta=model_meta,
            llm_unlocked=None,
        )
    )
    assert results[-1].role == "system"
    assert "Native compaction completed" in results[-1].content
    manager.write.assert_called_once()
    new_messages = manager.log.messages
    roles = [m.role for m in new_messages]
    assert roles[0] == "system"  # leading system block preserved
    assert any(
        m.metadata and m.metadata.get("anthropic_compaction_block")
        for m in new_messages
    )
    assert new_messages[-1] is next(
        m
        for m in new_messages
        if m.metadata and m.metadata.get("anthropic_compaction_block")
    )
    # Tail (kept verbatim) comes after the block, prefix does not reappear.
    assert not any(m.content == "Old answer 1" for m in new_messages)


def test_apply_native_compaction_unsupported_falls_back(monkeypatch):
    manager = MagicMock()
    manager.workspace = None
    manager.logdir = None
    manager.current_branch = "main"

    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda m: False)
    model_meta = MagicMock()
    model_meta.full = "anthropic/claude-test"
    model_meta.model = "claude-test"

    from gptme.logmanager import prepare_messages

    prepared = prepare_messages(_conversation_msgs())
    applied = list(
        _apply_native_compaction(
            manager,
            prepared,
            use_view_branch=False,
            compact_instructions=None,
            keep_recent_tokens=1,
            keep_head=0,
            model_meta=model_meta,
            llm_unlocked=None,
        )
    )
    assert applied == []
    manager.write.assert_not_called()


def test_resume_via_llm_uses_native_path_when_available(monkeypatch):
    manager = MagicMock()
    manager.workspace = None
    manager.logdir = None
    manager.current_branch = "main"

    block_msg = Message(
        "assistant",
        "[compacted]",
        metadata={"anthropic_compaction_block": dict(BLOCK)},
    )
    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda m: True)
    monkeypatch.setattr(native, "anthropic_native_compact", lambda *a, **k: block_msg)

    model_meta = MagicMock()
    model_meta.full = "anthropic/claude-test"
    model_meta.model = "claude-test"
    model_meta.context = 200_000
    model_meta.max_output = 8192

    with patch(
        "gptme.tools.autocompact.resume.get_default_model", return_value=model_meta
    ):
        results = list(
            _resume_via_llm(
                manager,
                _conversation_msgs(),
                use_view_branch=False,
                keep_recent_tokens=1,
            )
        )

    assert any("Native compaction completed" in r.content for r in results)
    # Generic summarize path must not have run: no "LLM-powered resume completed"
    assert not any("LLM-powered resume completed" in r.content for r in results)


def test_resume_via_llm_falls_back_to_generic_when_native_fails(monkeypatch):
    manager = MagicMock()
    manager.workspace = None
    manager.logdir = None
    manager.current_branch = "main"

    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda m: True)
    monkeypatch.setattr(native, "anthropic_native_compact", lambda *a, **k: None)

    model_meta = MagicMock()
    model_meta.full = "anthropic/claude-test"
    model_meta.model = "claude-test"
    model_meta.context = 200_000
    model_meta.max_output = 8192

    resume_content = "# Resume\n## Summary\nWe discussed testing.\n"
    with patch("gptme.tools.autocompact.resume.llm") as mock_llm:
        mock_llm._resolve_max_tokens.return_value = 8192
        mock_response = MagicMock()
        mock_response.content = resume_content
        mock_llm.reply.return_value = mock_response
        with patch(
            "gptme.tools.autocompact.resume.get_default_model",
            return_value=model_meta,
        ):
            results = list(
                _resume_via_llm(manager, _conversation_msgs(), use_view_branch=False)
            )

    assert any("LLM-powered resume completed" in r.content for r in results)


def test_block_round_trips_through_serialization():
    msg = Message(
        "assistant", "[compacted]", metadata={"anthropic_compaction_block": dict(BLOCK)}
    )
    import json

    # to_dict feeds the JSONL log; the signed block must survive losslessly.
    data = json.loads(json.dumps(msg.to_dict()))
    assert data["metadata"]["anthropic_compaction_block"] == BLOCK


def test_native_compact_conversion_failure_returns_none(monkeypatch):
    """A converter ValueError (e.g. missing leading system message) must fall
    back to the generic checkpoint instead of raising out of the caller."""
    client = MagicMock()
    monkeypatch.setattr(native, "_client", lambda: client)
    # Real conversion path: no leading system message -> _prepare_messages_for_api
    # raises ValueError. Must not propagate.
    msgs = [Message("user", "old message"), Message("assistant", "old answer")]
    assert native.anthropic_native_compact(msgs, "claude-test") is None
    client.beta.messages.create.assert_not_called()


def test_apply_native_compaction_supplies_system_head(monkeypatch):
    """The native converter receives the leading system block so the real
    _prepare_messages_for_api conversion succeeds (provider request is sent)."""
    manager = MagicMock()
    manager.workspace = None
    manager.logdir = None
    manager.current_branch = "main"

    response = MagicMock()
    block = BetaCompactionBlock(
        type="compaction", content="summary", encrypted_content="enc", signature="sig"
    )
    response.content = [block]
    client = MagicMock()
    client.beta.messages.create.return_value = response
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(native, "_capability_cache", {})
    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda m: True)

    model_meta = MagicMock()
    model_meta.full = "anthropic/claude-test"
    model_meta.model = "claude-test"

    from gptme.logmanager import prepare_messages

    prepared = prepare_messages(_conversation_msgs())
    # sanity: real conversion of the system-first list must not raise
    results = list(
        _apply_native_compaction(
            manager,
            prepared,
            use_view_branch=False,
            compact_instructions=None,
            keep_recent_tokens=1,
            keep_head=0,
            model_meta=model_meta,
            llm_unlocked=None,
        )
    )
    assert any("Native compaction completed" in r.content for r in results)
    _, kwargs = client.beta.messages.create.call_args
    assert kwargs["betas"] == [native.COMPACT_BETA]
    # the summarized request must carry the system prompt separately
    assert kwargs["system"], "system head must be extracted into the system param"
    assert kwargs["messages"], "summarized body must be non-empty"


def test_block_bearing_message_not_merged_with_adjacent_assistant():
    """Block-bearing assistant message must stay separate from adjacent tail
    assistant messages so the tail content is not lost during replay."""
    from gptme.logmanager import prepare_messages

    block_msg = Message(
        "assistant",
        "[compacted]",
        metadata={"anthropic_compaction_block": dict(BLOCK)},
    )
    tail_assistant = Message("assistant", "recent answer from tail")
    messages = [
        Message("system", "System prompt"),
        Message("user", "old question"),
        block_msg,
        Message("user", "recent question"),
        tail_assistant,
    ]
    prepared = prepare_messages(messages)
    # The block-bearing message and the tail assistant message must remain separate.
    block_msgs = [
        m
        for m in prepared
        if m.metadata and m.metadata.get("anthropic_compaction_block")
    ]
    assert len(block_msgs) == 1, "block-bearing message should not be merged away"
    # Tail assistant content must not be swallowed into the block message.
    assert "recent answer from tail" not in block_msgs[0].content
    assert any("recent answer from tail" in m.content for m in prepared)


def test_native_compact_includes_summary_text_in_body(monkeypatch):
    """Provider-switch safety: the message body must contain the readable summary
    text from the compaction block so non-Anthropic providers still see it."""
    response = MagicMock()
    summary = "This is the readable summary of the compacted conversation."
    block = BetaCompactionBlock(
        type="compaction", content=summary, encrypted_content="enc", signature="sig"
    )
    response.content = [block]
    client = MagicMock()
    client.beta.messages.create.return_value = response
    monkeypatch.setattr(native, "_client", lambda: client)

    msgs = [
        Message("system", "System prompt"),
        Message("user", "old question"),
        Message("assistant", "old answer"),
    ]
    result = native.anthropic_native_compact(msgs, "claude-test")
    assert result is not None
    assert summary in result.content, (
        "summary text must be in message body for non-Anthropic providers"
    )


def test_apply_native_compaction_manual_creates_backup_view(monkeypatch):
    """Manual compaction (use_view_branch=False) must create a backup view of the
    original log before replacing it so users can recover the dropped messages."""
    manager = MagicMock()
    manager.workspace = None
    manager.logdir = None
    manager.current_branch = "main"

    block_msg = Message(
        "assistant",
        "[compacted]",
        metadata={"anthropic_compaction_block": dict(BLOCK)},
    )
    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda m: True)
    monkeypatch.setattr(native, "anthropic_native_compact", lambda *a, **k: block_msg)

    model_meta = MagicMock()
    model_meta.full = "anthropic/claude-test"
    model_meta.model = "claude-test"

    from gptme.logmanager import prepare_messages

    prepared = prepare_messages(_conversation_msgs())
    list(
        _apply_native_compaction(
            manager,
            prepared,
            use_view_branch=False,
            compact_instructions=None,
            keep_recent_tokens=1,
            keep_head=0,
            model_meta=model_meta,
            llm_unlocked=None,
        )
    )
    # A backup view must be created before the log is replaced.
    create_view_calls = manager.create_view.call_args_list
    assert create_view_calls, "create_view must be called to backup the original log"
    backup_call = create_view_calls[0]
    backup_name = backup_call[0][0]
    assert backup_name.startswith("pre-compact-"), (
        f"backup view name should start with 'pre-compact-', got {backup_name!r}"
    )
    manager.write.assert_called_once()


def test_native_compact_allows_several_thousand_output_tokens(monkeypatch):
    """The summary request must not cap the whole call at 1024 tokens.

    ``max_tokens`` includes any thinking before the summary, so a 1024-token
    cap can cut off an otherwise valid compaction (and billing the request).
    """
    response = MagicMock()
    response.content = [
        BetaCompactionBlock(
            type="compaction",
            content="summary",
            encrypted_content="enc",
            signature="sig",
        )
    ]
    response.stop_reason = "end_turn"
    response.usage = None
    client = MagicMock()
    client.beta.messages.create.return_value = response
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(
        "gptme.llm.llm_anthropic._prepare_messages_for_api",
        lambda msgs, tools, model=None: (
            [{"role": "user", "content": "old"}],
            [],
            None,
        ),
    )

    assert native.anthropic_native_compact(
        [Message("user", "old message")], "claude-test"
    )
    _, kwargs = client.beta.messages.create.call_args
    assert kwargs["max_tokens"] >= 4096


def test_native_compact_retries_once_when_cut_off(monkeypatch):
    """A ``max_tokens`` stop reason is a cut-off, not a missing block.

    Retry once with a larger cap and return the signed block from that retry.
    """
    cut_off = MagicMock()
    cut_off.content = []
    cut_off.stop_reason = "max_tokens"
    cut_off.usage = None
    block = BetaCompactionBlock(
        type="compaction", content="summary", encrypted_content="enc", signature="sig"
    )
    complete = MagicMock()
    complete.content = [block]
    complete.stop_reason = "end_turn"
    complete.usage = None
    client = MagicMock()
    client.beta.messages.create.side_effect = [cut_off, complete]
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(
        "gptme.llm.llm_anthropic._prepare_messages_for_api",
        lambda msgs, tools, model=None: (
            [{"role": "user", "content": "old"}],
            [],
            None,
        ),
    )

    result = native.anthropic_native_compact([Message("user", "old")], "claude-test")
    assert result is not None
    assert result.metadata is not None
    assert result.metadata["anthropic_compaction_block"]["signature"] == "sig"
    assert client.beta.messages.create.call_count == 2
    first_cap = client.beta.messages.create.call_args_list[0].kwargs["max_tokens"]
    second_cap = client.beta.messages.create.call_args_list[1].kwargs["max_tokens"]
    assert second_cap > first_cap


def test_native_compact_records_iteration_usage(monkeypatch):
    """Compaction tokens live in ``usage.iterations`` and must be recorded.

    Top-level input/output tokens are zero for a compaction response, so
    reading them alone would under-report both telemetry and message cost.
    """
    from types import SimpleNamespace
    from unittest.mock import patch

    response = MagicMock()
    response.content = [
        BetaCompactionBlock(
            type="compaction",
            content="summary",
            encrypted_content="enc",
            signature="sig",
        )
    ]
    response.stop_reason = "end_turn"
    response.usage = SimpleNamespace(
        input_tokens=0,
        output_tokens=0,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        iterations=[
            SimpleNamespace(
                input_tokens=150_000,
                output_tokens=2_000,
                cache_creation_input_tokens=100,
                cache_read_input_tokens=50,
            )
        ],
    )
    client = MagicMock()
    client.beta.messages.create.return_value = response
    monkeypatch.setattr(native, "_client", lambda: client)
    monkeypatch.setattr(
        "gptme.llm.llm_anthropic._prepare_messages_for_api",
        lambda msgs, tools, model=None: (
            [{"role": "user", "content": "old"}],
            [],
            None,
        ),
    )
    records: list[dict] = []
    with patch(
        "gptme.llm.llm_anthropic.record_llm_request",
        side_effect=lambda **kwargs: records.append(kwargs),
    ):
        result = native.anthropic_native_compact(
            [Message("user", "old")], "claude-test"
        )

    assert result is not None
    assert result.metadata is not None
    assert result.metadata["usage"] == {
        "input_tokens": 150_000,
        "output_tokens": 2_000,
        "cache_creation_tokens": 100,
        "cache_read_tokens": 50,
    }
    assert records == [
        {
            "provider": "anthropic",
            "model": "claude-test",
            "success": True,
            "input_tokens": 150_000,
            "output_tokens": 2_000,
            "cache_creation_tokens": 100,
            "cache_read_tokens": 50,
            "total_tokens": 152_150,
        }
    ]


def _compaction_client() -> MagicMock:
    client = MagicMock()
    client.beta.messages.create.return_value = MagicMock(
        content=[
            BetaCompactionBlock(
                type="compaction",
                content="summary",
                encrypted_content="enc",
                signature="sig",
            )
        ],
        stop_reason="compaction",
        usage=None,
    )
    return client


@pytest.mark.parametrize("model", ["claude-opus-4-8", "claude-sonnet-5-5"])
def test_native_compact_request_matches_a_normal_turn(monkeypatch, model):
    """Tools, system prompt and thinking are what the prompt cache is keyed on.

    A compaction request that differs in one of them pays for the whole
    conversation again, and models with preserved thinking may refuse it.
    """
    from gptme.llm import llm_anthropic
    from gptme.tools.save import tool_append, tool_save

    monkeypatch.setenv("GPTME_THINKING_EFFORT", "medium")
    monkeypatch.setenv("GPTME_REASONING", "1")
    monkeypatch.delenv(llm_anthropic.ENV_FAST_MODE, raising=False)
    # The specs themselves: loading tools would change them for later tests.
    tools = [tool_save, tool_append]
    msgs = [
        Message("system", "You are a helper."),
        Message("user", "save a note"),
        Message("assistant", '@save(call-1): {"path": "a.txt", "content": "hi"}'),
        Message("system", "Saved to a.txt", call_id="call-1"),
        Message("assistant", "Saved it."),
    ]
    client = _compaction_client()
    monkeypatch.setattr(native, "_client", lambda: client)

    class Sent(Exception):
        pass

    client.messages.stream.side_effect = Sent
    with pytest.raises(Sent):
        list(llm_anthropic._stream_with_client(client, msgs, model, tools))
    turn = client.messages.stream.call_args.kwargs

    assert native.anthropic_native_compact(msgs, model, tools=tools)
    compact = client.beta.messages.create.call_args.kwargs
    assert [t["name"] for t in compact["tools"]] == [t["name"] for t in turn["tools"]]
    assert "tool_use" in str(compact["messages"])
    for key in ("tools", "system", "messages", "thinking", "output_config"):
        assert compact[key] == turn[key], key


def test_native_compact_without_native_tools_sends_none(monkeypatch):
    from anthropic._types import Omit

    client = _compaction_client()
    monkeypatch.setattr(native, "_client", lambda: client)
    msgs = [Message("system", "You are a helper."), Message("user", "hi")]
    assert native.anthropic_native_compact(msgs, "claude-opus-4-8")
    assert isinstance(client.beta.messages.create.call_args.kwargs["tools"], Omit)


def test_native_compact_instructions_are_a_complete_prompt(monkeypatch):
    """``instructions`` replaces the provider's prompt instead of adding to it."""
    client = _compaction_client()
    monkeypatch.setattr(native, "_client", lambda: client)
    msgs = [Message("system", "You are a helper."), Message("user", "hi")]
    assert native.anthropic_native_compact(
        msgs, "claude-opus-4-8", instructions="Note the task ID."
    )
    sent = client.beta.messages.create.call_args.kwargs["compaction"]["instructions"]
    assert "## Open Items" in sent
    assert "Note the task ID." in sent
    assert "Do not call tools" in sent


@pytest.mark.parametrize(
    ("context_format", "reply_format", "native_tools"),
    [
        ("tool", None, True),
        ("markdown", None, False),
        # The server keeps the format per conversation, not in the context.
        ("markdown", "tool", True),
        ("tool", "markdown", False),
    ],
)
def test_conversation_native_tools(
    monkeypatch, context_format, reply_format, native_tools
):
    from gptme.tools.autocompact import resume

    monkeypatch.setattr(resume, "get_tool_format", lambda: context_format)
    monkeypatch.setattr(resume, "get_native_tools", lambda: ["a tool"])
    metadata: MessageMetadata | None = (
        {"tool_format": reply_format} if reply_format else None
    )
    msgs = [Message("user", "hi"), Message("assistant", "hello", metadata=metadata)]
    expected = ["a tool"] if native_tools else None
    assert resume._conversation_native_tools(msgs) == expected
