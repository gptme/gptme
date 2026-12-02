"""Regression coverage for the native-compaction review findings."""

from pathlib import Path
from types import SimpleNamespace

from pytest import MonkeyPatch

from gptme.logmanager import LogManager, prepare_messages
from gptme.message import Message
from gptme.tools.autocompact import native_anthropic as native
from gptme.tools.autocompact.resume import (
    _RESULT_STUBS_PREFIX,
    _apply_native_compaction,
    _resume_via_llm,
)


def _block(text: str) -> Message:
    return Message(
        "assistant",
        text,
        metadata={
            "anthropic_compaction_block": {
                "type": "compaction",
                "content": text,
                "signature": "signed",
            }
        },
    )


def _native_run(
    manager: LogManager,
    monkeypatch: MonkeyPatch,
    *,
    keep_head: int = 0,
    budget: int = 10000,
) -> tuple[bool, list[Message]]:
    captured: list[Message] = []
    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda _: True)

    def compact(messages: list[Message], *args: object, **kwargs: object) -> Message:
        captured.extend(messages)
        return _block("new summary")

    monkeypatch.setattr(native, "anthropic_native_compact", compact)
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_context_budget",
        lambda *args, **kwargs: budget,
    )
    gen = _apply_native_compaction(
        manager,
        prepare_messages(manager.log.messages),
        use_view_branch=False,
        compact_instructions=None,
        keep_recent_tokens=30,
        keep_head=keep_head,
        model_meta=SimpleNamespace(
            model="gpt-4",
            context=10000,
            max_output=100,
            full="openai/gpt-4",
            context_budget=None,
        ),
        llm_unlocked=None,
    )
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return bool(stop.value), captured


def _history() -> list[Message]:
    messages = [Message("system", "system prompt")]
    for i in range(5):
        messages.append(Message("user", f"user step {i} " + "work " * 50))
        messages.append(Message("assistant", f"assistant step {i} " + "work " * 50))
    return messages


def test_native_manual_compaction_preserves_recall_after_reload(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    messages = _history()
    messages.insert(3, Message("system", "original result", call_id="old-call"))
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    applied, _ = _native_run(manager, monkeypatch)
    assert applied
    reloaded = LogManager.load(manager.logdir, lock=False)
    assert reloaded.master_log.messages[3].content == "original result"
    assert reloaded.master_log.messages[3].call_id == "old-call"


def test_native_recompaction_replaces_block_in_retained_head(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    messages = _history()
    old = _block("old summary")
    messages.insert(2, old)
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    applied, captured = _native_run(manager, monkeypatch, keep_head=3)
    assert applied
    assert old in captured
    blocks = [m for m in manager.log.messages if native.compaction_block_of(m)]
    assert len(blocks) == 1
    assert blocks[0].content == "new summary"


def test_native_recompaction_does_not_duplicate_preserved_head(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A block inside the keep_head window must not drag head messages into the body.

    Regression: ``body_start = min(head_end, min(block_indices))`` made the body
    begin at the old checkpoint, so every message between the checkpoint and
    ``head_end`` was both preserved verbatim (preserved_head) and summarized
    again into the replacement block.
    """
    messages = _history()
    old = _block("old summary")
    # Place the previous checkpoint just after the system prompt so it sits
    # inside the keep_head window, with retained messages after it.
    messages.insert(1, old)
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    applied, captured = _native_run(manager, monkeypatch, keep_head=3)
    assert applied
    assert old in captured  # previous checkpoint still re-summarized
    captured_contents = {m.content for m in captured}
    for msg in manager.log.messages:
        # The leading system prompt is deliberately sent alongside the prefix so
        # the provider has it; only conversation messages must not be duplicated.
        if msg.role == "system" or native.compaction_block_of(msg):
            continue
        assert msg.content not in captured_contents, (
            f"message preserved verbatim was also summarized: {msg.content[:40]!r}"
        )


def test_native_keeps_recent_tail_with_large_model_output_limit(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """The context budget already reserves the model's generation allowance."""
    messages = _history()
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    captured: list[Message] = []
    monkeypatch.setattr(native, "anthropic_compaction_supported", lambda _: True)

    def compact(prefix: list[Message], *args: object, **kwargs: object) -> Message:
        captured.extend(prefix)
        return _block("new summary")

    monkeypatch.setattr(native, "anthropic_native_compact", compact)
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_context_budget",
        lambda *args, **kwargs: 32000,
    )
    results = list(
        _apply_native_compaction(
            manager,
            prepare_messages(messages),
            use_view_branch=False,
            compact_instructions=None,
            keep_recent_tokens=200,
            keep_head=0,
            model_meta=SimpleNamespace(
                model="gpt-4",
                context=200000,
                max_output=64000,
                full="openai/gpt-4",
                context_budget=None,
            ),
            llm_unlocked=None,
        )
    )
    assert any("Native compaction completed" in msg.content for msg in results)
    assert messages[-1] in manager.log.messages
    assert messages[-1] not in captured
    for msg in messages[1:]:
        assert msg in captured or msg in manager.log.messages


def test_native_over_budget_falls_back_without_changing_history(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    messages = _history()
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    applied, _ = _native_run(manager, monkeypatch, budget=1)
    assert applied is False
    assert manager.log.messages == messages


def test_generic_retains_user_quoting_catalog_in_head(tmp_path: Path) -> None:
    quoted = Message("user", _RESULT_STUBS_PREFIX + "\nDo not drop this instruction.")
    messages = [Message("system", "system prompt"), quoted] + _history()[1:]
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    list(
        _resume_via_llm(
            manager,
            messages,
            use_view_branch=True,
            keep_head=2,
            keep_recent_tokens=0,
            checkpoint_response=Message("assistant", "## Objective\nContinue."),
        )
    )
    assert quoted in manager.log.messages


def test_oversized_catalog_keeps_recent_context(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    messages = [Message("system", "system prompt")]
    for i in range(50):
        messages.extend(
            [
                Message("assistant", f"call {i}"),
                Message("system", f"result {i}", call_id=f"call-{i}"),
            ]
        )
    recent = Message("user", "Latest instruction must stay verbatim.")
    messages.extend([recent, Message("assistant", "Working on latest instruction.")])
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_default_model",
        lambda: SimpleNamespace(
            model="gpt-4",
            context=10000,
            max_output=100,
            full="openai/gpt-4",
            context_budget=None,
        ),
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.resume.get_context_budget",
        lambda *args, **kwargs: 200,
    )
    list(
        _resume_via_llm(
            manager,
            messages,
            use_view_branch=True,
            keep_recent_tokens=40,
            checkpoint_response=Message("assistant", "## Objective\nContinue."),
        )
    )
    assert recent in manager.log.messages


def test_native_budget_sizes_tail_before_summary_request(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    from gptme.util.tokens import len_tokens

    messages = _history()
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    applied, captured = _native_run(manager, monkeypatch, budget=200)
    assert applied
    assert len_tokens(manager.log.messages, model="gpt-4") <= 200
    # Each original body message is either summarized or retained verbatim.
    assert all(m in captured or m in manager.log.messages for m in messages[1:])


def test_generic_retains_user_quoting_catalog_in_tail(tmp_path: Path) -> None:
    quoted = Message("user", _RESULT_STUBS_PREFIX + "\nKeep this recent instruction.")
    messages = _history() + [quoted, Message("assistant", "Following instruction.")]
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    list(
        _resume_via_llm(
            manager,
            messages,
            use_view_branch=True,
            keep_recent_tokens=100,
            checkpoint_response=Message("assistant", "## Objective\nContinue."),
        )
    )
    assert quoted in manager.log.messages


def test_repeated_manual_compaction_preserves_original_recall_ids(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    messages = _history()
    messages.insert(3, Message("system", "original result", call_id="old-call"))
    manager = LogManager(messages, logdir=tmp_path / "conversation", lock=False)
    manager.write()
    assert _native_run(manager, monkeypatch)[0]
    for message in _history()[1:]:
        manager.append(message)
    assert _native_run(manager, monkeypatch)[0]
    reloaded = LogManager.load(manager.logdir, lock=False)
    assert reloaded.master_log.messages[3].content == "original result"
    assert reloaded.master_log.messages[3].call_id == "old-call"


def test_lossless_write_failure_does_not_advance_active_transcript(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    import pytest

    from gptme.logmanager import Log

    manager = LogManager(_history(), logdir=tmp_path / "conversation", lock=False)
    manager.write()
    manager.preserve_lossless_log()
    before = manager.logfile.read_bytes()
    original_write = Log.write_jsonl

    def write(log: Log, path: Path, *args, **kwargs) -> Log:
        if path.name == "lossless.jsonl":
            raise OSError("disk full")
        return original_write(log, path, *args, **kwargs)

    monkeypatch.setattr(Log, "write_jsonl", write)
    with pytest.raises(OSError, match="disk full"):
        manager.append(Message("user", "new message"))
    assert manager.logfile.read_bytes() == before


def test_native_client_declines_proxy_even_with_cached_capability(
    monkeypatch: MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    from gptme.llm import llm_anthropic

    monkeypatch.setattr(llm_anthropic, "get_client", lambda: MagicMock())
    monkeypatch.setattr(llm_anthropic, "_is_proxy", True)
    monkeypatch.setattr(native, "_capability_cache", {"claude-test": True})
    assert native._client() is None
    assert not native.anthropic_compaction_supported("claude-test")


def test_clean_tail_drops_unanswered_native_call_to_unavailable_tool() -> None:
    """An unanswered native call breaks strict providers, runnable or not."""
    from gptme.tools.autocompact.resume import _clean_tail
    from gptme.tools.base import _tool_format_var

    token = _tool_format_var.set("tool")
    try:
        tail = _clean_tail(
            [
                Message("user", "work"),
                Message("assistant", '@not_a_loaded_tool(call_1): {"x": 1}'),
            ]
        )
    finally:
        _tool_format_var.reset(token)
    assert [m.content for m in tail] == ["work"]
