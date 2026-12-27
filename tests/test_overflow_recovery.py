"""Overflow retries preserve views, whole turns, and the output boundary."""

import importlib
import json
import os
import re
from contextvars import copy_context
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from gptme.llm import mark_llm_reply_origin
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.util.context_measurement import input_log_digest
from gptme.util.master_context import (
    MessageByteRange,
    build_master_context_index,
    recover_from_master_context,
)


def overflow() -> httpx.HTTPStatusError:
    error = httpx.HTTPStatusError(
        "maximum context length exceeded",
        request=httpx.Request("POST", "https://example.test"),
        response=httpx.Response(400),
    )
    mark_llm_reply_origin(error)
    return error


def history() -> list[Message]:
    return [
        Message("system", "System prompt"),
        Message("user", "Original task"),
        Message("assistant", "Old response " * 200),
        Message("system", "Old result " * 200),
        Message("assistant", "More history " * 200),
        Message("system", "More results " * 200),
        Message("user", "Continue"),
    ]


@pytest.mark.parametrize(
    ("ignored_line", "newline"),
    [
        pytest.param(b"", b"\n", id="clean"),
        pytest.param(b'{"role":"assistant","content":"torn\xff', b"\n", id="torn"),
        pytest.param(b" \t", b"\r\n", id="blank-crlf"),
        pytest.param(b"[]", b"\r", id="invalid-object-cr"),
        pytest.param(
            b'{"role":"user","content":"ignored","timestamp":"invalid"}',
            b"\n",
            id="invalid-timestamp",
        ),
    ],
)
def test_overflow_reference_recovers_original_tool_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignored_line: bytes, newline: bytes
) -> None:
    from gptme.llm.models import get_model
    from gptme.tools.autocompact.recovery import compact_for_overflow

    monkeypatch.setattr(
        "gptme.tools.autocompact.engine.get_default_model", lambda: get_model("gpt-4")
    )
    output = "\n".join(f"résultat {i}: {i * 7919}" for i in range(1500))
    messages = [
        Message("system", "System prompt"),
        Message("user", "Original task"),
        Message("assistant", "Earlier response"),
        Message("user", "Continue"),
        Message("assistant", "```shell\nseq 1500\n```"),
        Message("system", output),
        Message("assistant", "Done"),
    ]
    lines = [json.dumps(m.to_dict(), ensure_ascii=False).encode() for m in messages]
    if ignored_line:
        lines.insert(2, ignored_line)
    logfile = tmp_path / "conversation.jsonl"
    original_bytes = newline.join(lines)
    logfile.write_bytes(original_bytes)

    manager = LogManager.load(tmp_path, lock=False)
    assert manager.log.messages == messages
    compacted = compact_for_overflow(manager)

    stub = next(m.content for m in compacted if "Master context:" in m.content)
    reference = re.search(
        r"^Master context: (.+) \(bytes (\d+)-(\d+)\)$", stub, re.MULTILINE
    )
    assert reference is not None
    path, start, end = reference.groups()
    assert Path(path) == logfile
    recovered = recover_from_master_context(
        logfile, MessageByteRange(5, int(start), int(end))
    )
    assert recovered == output, f"Reference recovered {recovered[:60]!r}"

    # Recover the adjacent valid messages too, including the unterminated last line.
    index = build_master_context_index(logfile)
    assert [entry.message_idx for entry in index] == list(range(len(messages)))
    assert [recover_from_master_context(logfile, entry) for entry in index] == [
        m.content for m in messages
    ]
    assert logfile.read_bytes() == original_bytes


def cli_reply(manager: LogManager) -> Message:
    chat = importlib.import_module("gptme.chat")
    return chat._reply_with_overflow_recovery(
        log=manager.log,
        msgs=manager.log.messages,
        model="openai/gpt-4",
        stream=False,
        tools=None,
        workspace=None,
        output_schema=None,
        on_token=None,
        on_thinking=None,
        logdir=manager.logdir,
    )


def test_cli_recovers_after_two_context_rejections(tmp_path, monkeypatch):
    chat = importlib.import_module("gptme.chat")
    manager = LogManager(history(), logdir=tmp_path / "conversation")
    original = manager.log.messages.copy()
    calls = []

    def generate(messages, *args, **kwargs):
        calls.append(messages.copy())
        if len(calls) <= 2:
            raise overflow()
        return Message(
            "assistant", "Recovered", metadata={"usage": {"input_tokens": 100}}
        )

    monkeypatch.setattr(chat, "reply", generate)
    monkeypatch.setattr(chat, "prepare_messages", lambda messages, *a, **kw: messages)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages[:2] + active.log.messages[4:],
    )
    result = cli_reply(manager)
    assert len(calls) == 3
    assert [len(m) for m in calls] == [7, 5, 3]
    assert manager.log.messages[:2] == original[:2]
    assert manager.log.messages[-1] == original[-1]
    assert result.metadata is not None
    assert result.metadata["input_log_digest"] == input_log_digest(manager.log.messages)
    manager.switch_to_master()
    assert manager.log.messages == original


def test_cli_restores_original_view_on_retry_failure(tmp_path, monkeypatch):
    chat = importlib.import_module("gptme.chat")
    manager = LogManager(history(), logdir=tmp_path / "conversation")
    manager.create_view("existing", history()[:-2] + history()[-1:])
    manager.switch_view("existing")
    original = manager.log.messages.copy()
    calls = 0

    def generate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise overflow()
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(chat, "reply", generate)
    monkeypatch.setattr(chat, "prepare_messages", lambda messages, *a, **kw: messages)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages[:2] + active.log.messages[-1:],
    )
    with pytest.raises(RuntimeError, match="provider unavailable"):
        cli_reply(manager)
    assert manager.current_view == "existing"
    assert manager.log.messages == original


@pytest.mark.parametrize(
    ("stream", "partial"), [(False, False), (True, False), (True, True)]
)
def test_server_recovers_before_output_and_anchors_retry(
    client, tmp_path, monkeypatch, stream, partial
):
    pytest.importorskip("flask")
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    name = f"test-overflow-{uuid4().hex}"
    response = client.put(
        f"/api/v2/conversations/{name}",
        json={
            "prompt": "System prompt",
            "config": {"chat": {"workspace": str(tmp_path)}},
        },
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.get_json()["session_id"])
    assert session is not None
    manager = LogManager.load(name, lock=False)
    for message in history()[1:]:
        manager.append(message)
    manager.write()
    calls = []

    def complete(messages, *args, **kwargs):
        calls.append(messages.copy())
        if len(calls) == 1:
            raise overflow()
        return "Recovered", {"usage": {"input_tokens": 100}}

    class Stream:
        metadata = {"usage": {"input_tokens": 100}}

        def __init__(self, messages):
            self.messages = messages

        def __iter__(self):
            if partial:
                calls.append(self.messages.copy())
                yield "Visible prefix that reaches SSE\n"
                raise overflow()
            output, _ = complete(self.messages)
            yield output

    monkeypatch.setattr(session_step, "_chat_complete", complete)
    monkeypatch.setattr(
        session_step, "_stream", lambda messages, *a, **kw: Stream(messages)
    )
    monkeypatch.setattr(session_step, "trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(
        session_step, "_try_auto_name_and_notify", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages[:2] + active.log.messages[-1:],
    )
    session.generating = True
    try:
        session_step.step(name, session, "openai/gpt-4", tmp_path, stream=stream)
        reloaded = LogManager.load(name, lock=False)
        if partial:
            assert len(calls) == 1
            assert session.last_error is not None
            assert reloaded.current_view is None
            assert not (reloaded.logdir / "compaction.jsonl").exists()
            return
        assert len(calls) == 2
        assert session.last_error is None
        assert reloaded.current_view is not None
        result = reloaded.log.messages[-1]
        assert result.content == "Recovered"
        assert result.metadata is not None
        assert result.metadata["input_log_messages"] == len(reloaded.log.messages) - 1
        assert result.metadata["input_log_digest"] == input_log_digest(
            reloaded.log.messages[:-1]
        )
    finally:
        SessionManager.remove_session(session.id)


def test_server_error_starts_with_what_helps(client, tmp_path, monkeypatch):
    """The web UI doesn't show the log, and only the error's first line at the prompt."""
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    name = f"test-overflow-{uuid4().hex}"
    response = client.put(
        f"/api/v2/conversations/{name}",
        json={
            "prompt": "System prompt",
            "config": {"chat": {"workspace": str(tmp_path)}},
        },
    )
    session = SessionManager.get_session(response.get_json()["session_id"])
    assert session is not None
    manager = LogManager.load(name, lock=False)
    manager.append(Message("user", "A very long text"))
    manager.write()

    def complete(*args, **kwargs):
        raise overflow()

    monkeypatch.setattr(session_step, "_chat_complete", complete)
    monkeypatch.setattr(session_step, "trigger_hook", lambda *a, **kw: [])
    session.generating = True
    try:
        session_step.step(name, session, "local/llama3.1:8b", tmp_path, stream=False)
        saved = LogManager.load(name, lock=False).log.messages[-1]
        assert saved.role == "system"
        first, *rest = saved.content.splitlines()
        assert first.startswith("Error: This is too long for the model")
        assert "context window of 32768" in first
        assert "maximum context length exceeded" in rest
        assert session.last_error == saved.content.removeprefix("Error: ")
    finally:
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize("format", ["markdown", "xml", "tool"])
@pytest.mark.parametrize("protected", ["head", "pinned-result", "latest"])
def test_drop_oldest_preserves_tool_groups_and_reasoning(
    monkeypatch, format, protected
):
    from gptme.tools import ToolUse
    from gptme.tools.autocompact import recovery

    calls = {format: ToolUse("shell", [], "echo hello").to_output(format)}
    old_call = Message("assistant", "<think>keep reasoning</think>\n" + calls[format])
    old_result = Message("system", "hello", call_id="old-call")
    second_result = Message("system", "second result", call_id="second-call")
    messages = [*history()[:2], old_call, old_result, second_result, *history()[4:]]
    if protected == "head":
        monkeypatch.setattr(recovery, "_get_keep_head", lambda: 3)
    elif protected == "pinned-result":
        messages[3] = messages[3].replace(pinned=True)
    else:
        messages = [*history()[:2], *history()[4:], old_call, old_result, second_result]
    retained = recovery._drop_oldest_turn(messages)
    assert old_call in retained
    assert all(message in retained for message in messages if message.call_id)
    assert retained[:2] == messages[:2]
    assert retained[-1] is messages[-1]
    assert old_call.content == "<think>keep reasoning</think>\n" + calls[format]


def test_drop_oldest_removes_all_results_with_their_call():
    from gptme.tools.autocompact.recovery import _drop_oldest_turn

    call = Message("assistant", "```shell\necho hi\n```", call_id="call")
    results = [
        Message("system", "hi", call_id="a"),
        Message("system", "hi again", call_id="b"),
    ]
    original = [*history()[:2], call, *results, Message("user", "Continue")]
    assert _drop_oldest_turn(original) == [*original[:2], original[-1]]


def test_cli_drops_old_turns_when_trim_is_a_noop(tmp_path, monkeypatch):
    chat = importlib.import_module("gptme.chat")
    manager = LogManager(history(), logdir=tmp_path / "conversation")
    calls = []

    def generate(messages, *args, **kwargs):
        calls.append(messages.copy())
        if len(calls) == 1:
            raise overflow()
        return Message("assistant", "Recovered")

    monkeypatch.setattr(chat, "reply", generate)
    monkeypatch.setattr(chat, "prepare_messages", lambda messages, *a, **kw: messages)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages,
    )
    assert cli_reply(manager).content == "Recovered"
    assert len(calls) == 2
    assert len(calls[-1]) < len(calls[0])


@pytest.mark.parametrize("anchored", [True, False], ids=["anchored", "unanchored"])
def test_cli_overflow_drop_reaches_stored_text_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, anchored: bool
) -> None:
    from gptme.llm.models import ModelMeta, set_default_model
    from gptme.message import len_tokens
    from gptme.tools.autocompact.events import read_compaction_events
    from gptme.util.context_measurement import (
        anchor_context_usage,
        measure_context_tokens,
    )

    chat = importlib.import_module("gptme.chat")
    model = "openai/gpt-4"
    original = [Message("system", "You are helpful.")]
    for i in range(10):
        original.extend(
            [
                Message("user", " ".join(f"q{i}_{j}" for j in range(300))),
                Message("assistant", " ".join(f"a{i}_{j}" for j in range(300))),
            ]
        )
    original.append(Message("user", "latest request"))
    before = len_tokens(original, model)
    if anchored:
        prefix = original[:-2]
        original[-2] = original[-2].replace(
            metadata={"usage": {"input_tokens": len_tokens(prefix, model) + 12_000}}
        )
        anchor_context_usage(original[-2], len(prefix), input_log_digest(prefix), model)

    manager = LogManager(original, logdir=tmp_path / "conversation")
    manager.write()
    manager = LogManager.load(manager.logdir, lock=False)
    measured = measure_context_tokens(manager.log.messages, model)
    assert measured == before + (12_000 if anchored else 0)
    calls: list[list[Message]] = []

    def generate(messages: list[Message], *args: Any, **kwargs: Any) -> Message:
        calls.append(messages.copy())
        if len(calls) == 1:
            raise overflow()
        return Message("assistant", "Recovered")

    monkeypatch.setattr(chat, "reply", generate)
    monkeypatch.setattr("gptme.tools.autocompact.recovery._get_keep_head", lambda: 1)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages,
    )

    def reply_with_model() -> Message:
        set_default_model(ModelMeta(provider="openai", model="gpt-4", context=100_000))
        return cli_reply(manager)

    assert copy_context().run(reply_with_model).content == "Recovered"
    assert len(calls) == 2
    retained = manager.log.messages
    dropped = len(original) - len(retained)
    after = len_tokens(retained, model)
    assert after <= 0.7 * before, (
        f"dropped {dropped} message(s): stored text {before} -> {after} tokens "
        f"with initial context measurement {measured}"
    )
    assert len_tokens(original[dropped], model) + after > 0.7 * before
    assert retained == [original[0], *original[dropped + 1 :]]
    assert len_tokens(calls[-1], model) < len_tokens(calls[0], model)
    event = read_compaction_events(manager.logdir)[-1]
    assert event["tokens"] == {"before_estimated": before, "after_estimated": after}


def test_drop_to_retry_target_exhausts_protected_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gptme.tools.autocompact import recovery

    messages = [
        *history()[:2],
        Message("assistant", "Pinned step", pinned=True),
        Message("user", "Continue"),
    ]
    monkeypatch.setattr(recovery, "_get_keep_head", lambda: 2)
    assert recovery._drop_to_retry_target(messages, "openai/gpt-4") is messages


def test_exhausted_recovery_restores_existing_view(tmp_path, monkeypatch):
    chat = importlib.import_module("gptme.chat")
    manager = LogManager(history(), logdir=tmp_path / "conversation")
    manager.create_view("existing", history())
    manager.switch_view("existing")
    original = manager.log.messages.copy()
    calls = []

    def generate(messages, *args, **kwargs):
        calls.append(messages.copy())
        raise overflow()

    monkeypatch.setattr(chat, "reply", generate)
    monkeypatch.setattr(chat, "prepare_messages", lambda messages, *a, **kw: messages)
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages,
    )
    with pytest.raises(httpx.HTTPStatusError):
        cli_reply(manager)
    assert manager.current_view == "existing"
    assert manager.log.messages == original
    assert len(calls) <= 9
    assert all(len(after) < len(before) for before, after in zip(calls, calls[1:]))


def test_trim_of_filtered_message_continues_dropping(tmp_path, monkeypatch):
    from gptme.tools.autocompact.recovery import recover_reply

    original = [
        *history()[:2],
        Message("assistant", "Invisible " * 200, ui_only=True),
        *history()[4:],
    ]
    manager = LogManager(original, logdir=tmp_path / "conversation")
    calls = []

    def prepare(messages):
        return [message for message in messages if not message.ui_only]

    def generate(messages):
        calls.append(messages.copy())
        if len(calls) == 1:
            raise overflow()
        return Message("assistant", "Recovered")

    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: [
            *active.log.messages[:2],
            active.log.messages[2].replace(content="Short"),
            *active.log.messages[3:],
        ],
    )
    result = recover_reply(
        manager, prepare(original), "openai/gpt-4", generate, prepare
    )
    assert result.content == "Recovered"
    assert len(calls) == 2
    assert len(calls[1]) < len(calls[0])


@pytest.mark.parametrize("branch", ["main", "feature"])
@pytest.mark.parametrize("summarized", [False, True], ids=["full", "view"])
def test_overflow_trim_recovers_original_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, branch: str, summarized: bool
) -> None:
    from gptme.llm.models import get_model
    from gptme.tools.autocompact.recovery import compact_for_overflow

    monkeypatch.setenv("GPTME_AUTOCOMPACT_KEEP_HEAD", "2")
    monkeypatch.setattr(
        "gptme.tools.autocompact.engine.get_default_model",
        lambda: get_model("openai/gpt-4"),
    )
    tool_result = Message(
        "system",
        "\n".join(f"{branch} résumé line {i}: result {i * 7919}" for i in range(1500)),
        call_id="test-call",
    )
    explanation = Message(
        "assistant",
        " ".join(
            f"Sentence {i} explains detail alpha{i} beta{i} gamma{i}."
            for i in range(350)
        ),
    )
    logdir = tmp_path / "conversation"
    messages = [
        Message("system", "System prompt"),
        Message("user", "First question"),
        Message("assistant", "First answer"),
        Message("user", "Second question"),
        Message("assistant", "Second answer"),
        Message("user", f"Explain and check the {branch} results"),
        explanation,
        Message("assistant", "Checking the results"),
        tool_result,
        Message("assistant", "Done"),
    ]
    if branch != "main":
        LogManager(messages[:-1], logdir=logdir).write()
    manager = LogManager(messages, logdir=logdir, branch=branch)
    manager.write()
    if summarized:
        manager.create_view(
            "compacted-001",
            [
                messages[0],
                Message("assistant", "## Objective\nCheckpoint"),
                *messages[5:],
            ],
        )
        manager.switch_view("compacted-001")

    manager = LogManager.load(logdir, branch=branch, lock=False)
    if summarized and branch != "main":
        manager.switch_view("compacted-001")
    source = manager.logfile
    source_bytes = source.read_bytes()
    original_messages = [msg.to_dict() for msg in manager.log.messages]

    for _ in range(2):
        compacted = compact_for_overflow(manager)
        for original in (tool_result, explanation):
            trimmed = next(
                msg for msg in compacted if msg.timestamp == original.timestamp
            )
            match = re.search(
                r"Master context: (.+) \(bytes (\d+)-(\d+)\)", trimmed.content
            )
            assert match, trimmed.content[-400:]
            path, start, end = match.groups()
            assert Path(path) == source, f"reference names {path}"
            recovered = json.loads(source.read_bytes()[int(start) : int(end)])
            assert recovered == original.to_dict(), (
                f"reference points at {recovered['content'][:60]!r}"
            )
        assert source.read_bytes() == source_bytes
        assert [msg.to_dict() for msg in manager.log.messages] == original_messages


def _advance_mtime(path: Path) -> None:
    stat = path.stat()
    os.utime(
        path, ns=(stat.st_atime_ns + 2_000_000_000, stat.st_mtime_ns + 2_000_000_000)
    )


def test_find_master_context_ranges_keeps_timestamp_less_row_after_append(
    tmp_path: Path,
) -> None:
    from gptme.logmanager import Log
    from gptme.util.master_context import find_master_context_ranges

    logfile = tmp_path / "conversation.jsonl"
    timestamped = {
        "role": "user",
        "content": "Hello",
        "timestamp": "2026-11-29T10:00:00+00:00",
    }
    untimestamped = {
        "role": "assistant",
        "content": "Old reply without a timestamp",
        "call_id": "call-1",
    }
    logfile.write_text(
        json.dumps(timestamped) + "\n" + json.dumps(untimestamped) + "\n"
    )
    loaded = Log.read_jsonl(logfile).messages
    before = find_master_context_ranges(logfile, loaded)
    assert set(before) == {0, 1}

    extra = {
        "role": "user",
        "content": "Later turn",
        "timestamp": "2026-11-29T18:00:00+00:00",
    }
    with logfile.open("a") as file:
        file.write(json.dumps(extra) + "\n")
    _advance_mtime(logfile)

    after = find_master_context_ranges(logfile, loaded)
    assert set(after) == {0, 1}
    assert (after[0].byte_start, after[0].byte_end) == (
        before[0].byte_start,
        before[0].byte_end,
    )
    assert (after[1].byte_start, after[1].byte_end) == (
        before[1].byte_start,
        before[1].byte_end,
    )


def test_find_master_context_ranges_skips_ambiguous_timestamp_less_rows(
    tmp_path: Path,
) -> None:
    from gptme.logmanager import Log
    from gptme.util.master_context import find_master_context_ranges

    logfile = tmp_path / "conversation.jsonl"
    unique = {
        "role": "user",
        "content": "Unique",
        "timestamp": "2026-11-29T10:00:00+00:00",
    }
    duplicate = {"role": "assistant", "content": "Same body"}
    logfile.write_text(
        json.dumps(unique)
        + "\n"
        + json.dumps(duplicate)
        + "\n"
        + json.dumps(duplicate)
        + "\n"
    )
    loaded = Log.read_jsonl(logfile).messages
    ranges = find_master_context_ranges(logfile, loaded)
    assert set(ranges) == {0}


def test_overflow_trim_recovers_timestamp_less_row_after_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gptme.llm.models import get_model
    from gptme.tools.autocompact.recovery import compact_for_overflow

    monkeypatch.setenv("GPTME_AUTOCOMPACT_KEEP_HEAD", "2")
    monkeypatch.setattr(
        "gptme.tools.autocompact.engine.get_default_model",
        lambda: get_model("openai/gpt-4"),
    )
    explanation_content = " ".join(
        f"Sentence {i} explains detail alpha{i} beta{i} gamma{i}." for i in range(350)
    )
    tool_content = "\n".join(f"résumé line {i}: result {i * 7919}" for i in range(1500))
    rows = [
        {
            "role": "system",
            "content": "System prompt",
            "timestamp": "2026-11-29T10:00:00+00:00",
        },
        {
            "role": "user",
            "content": "First question",
            "timestamp": "2026-11-29T10:00:01+00:00",
        },
        {
            "role": "assistant",
            "content": "First answer",
            "timestamp": "2026-11-29T10:00:02+00:00",
        },
        {
            "role": "user",
            "content": "Second question",
            "timestamp": "2026-11-29T10:00:03+00:00",
        },
        {
            "role": "assistant",
            "content": "Second answer",
            "timestamp": "2026-11-29T10:00:04+00:00",
        },
        {
            "role": "user",
            "content": "Explain and check the results",
            "timestamp": "2026-11-29T10:00:05+00:00",
        },
        {"role": "assistant", "content": explanation_content},
        {
            "role": "assistant",
            "content": "Checking the results",
            "timestamp": "2026-11-29T10:00:07+00:00",
        },
        {"role": "system", "content": tool_content, "call_id": "test-call"},
        {
            "role": "assistant",
            "content": "Done",
            "timestamp": "2026-11-29T10:00:09+00:00",
        },
    ]
    logdir = tmp_path / "conversation"
    logdir.mkdir()
    logfile = logdir / "conversation.jsonl"
    logfile.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )

    manager = LogManager.load(logdir, lock=False)
    loaded = manager.log.messages
    explanation = loaded[6]
    tool_result = loaded[8]
    assert "timestamp" not in json.loads(logfile.read_text().splitlines()[6])
    assert "timestamp" not in json.loads(logfile.read_text().splitlines()[8])

    manager.append(Message("user", "Please continue"))
    _advance_mtime(logfile)
    assert "timestamp" not in json.loads(logfile.read_text().splitlines()[6])
    assert "timestamp" not in json.loads(logfile.read_text().splitlines()[8])

    compacted = compact_for_overflow(manager)
    for original in (explanation, tool_result):
        preview = original.content.split("\n")[0][:80]
        trimmed = next(
            (
                msg
                for msg in compacted
                if preview in msg.content and "Master context:" in msg.content
            ),
            None,
        )
        assert trimmed is not None, f"no recovery reference for {preview!r}"
        match = re.search(
            r"Master context: (.+) \(bytes (\d+)-(\d+)\)", trimmed.content
        )
        assert match, trimmed.content[-400:]
        path, start, end = match.groups()
        assert Path(path) == logfile, f"reference names {path}"
        recovered = json.loads(logfile.read_bytes()[int(start) : int(end)])
        assert recovered["content"] == original.content
        assert "timestamp" not in recovered


def test_signed_thinking_details_survive_overflow_trim(tmp_path, monkeypatch):
    from gptme.llm.models import ModelMeta
    from gptme.tools.autocompact.recovery import compact_for_overflow

    tiny = ModelMeta(provider="unknown", model="gpt-4", context=300)
    monkeypatch.setattr(
        "gptme.tools.autocompact.engine.get_default_model", lambda: tiny
    )
    reasoning = (
        "<think><details>"
        + "private reasoning " * 400
        + "</details></think><!-- think-sig: signature -->"
    )
    messages = [
        *history()[:2],
        Message("assistant", reasoning),
        Message("user", "Continue"),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    compacted = compact_for_overflow(manager)
    assert compacted[2].content == reasoning
    assert not compacted[2].pinned  # It remains droppable as a complete step.
    assert compacted[0].pinned
    assert compacted[1].pinned
    assert manager.log.messages == messages


@pytest.mark.parametrize("revocation", ["interrupt", "replacement"])
def test_server_revoked_overflow_does_not_retry_or_publish(
    client, tmp_path, monkeypatch, revocation
):
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    name = f"test-revoked-overflow-{uuid4().hex}"
    response = client.put(
        f"/api/v2/conversations/{name}",
        json={"prompt": "System", "config": {"chat": {"workspace": str(tmp_path)}}},
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.get_json()["session_id"])
    assert session is not None
    manager = LogManager.load(name, lock=False)
    for message in history()[1:]:
        manager.append(message)
    manager.write()
    before = manager.log.messages.copy()
    calls = []
    events = []

    def complete(messages, *args, **kwargs):
        calls.append(messages.copy())
        if revocation == "interrupt":
            session.interrupted = True
        else:
            session.step_seq += 1
        raise overflow()

    monkeypatch.setattr(session_step, "_chat_complete", complete)
    monkeypatch.setattr(session_step, "trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(
        SessionManager, "add_event", lambda cid, event: events.append(event)
    )
    session.generating = True
    try:
        session_step.step(name, session, "openai/gpt-4", tmp_path, stream=False)
        reloaded = LogManager.load(name, lock=False)
        assert len(calls) == 1
        assert reloaded.current_view is None
        assert reloaded.log.messages == before
        assert session.last_error is None
        assert not (manager.logdir / "compaction.jsonl").exists()
        assert not any(
            event["type"] in {"error", "generation_complete"} for event in events
        )
        if revocation == "replacement":
            assert session.generating  # Old step cannot release the new reservation.
            assert not any(event["type"] == "step_complete" for event in events)
    finally:
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize(
    ("model", "told"), [("local/llama3.1:8b", True), ("openai/gpt-4", False)]
)
def test_window_smaller_than_the_instructions_says_what_helps(
    tmp_path, caplog, model, told
):
    """A first "hello" can already be too long; only a local window can be raised."""
    from gptme.tools.autocompact.recovery import recover_reply

    messages = [Message("system", "Instructions " * 200), Message("user", "hello")]
    manager = LogManager(messages, logdir=tmp_path / "conversation")

    def generate(prepared):
        raise overflow()

    with (
        caplog.at_level("WARNING", logger="gptme.tools.autocompact.recovery"),
        pytest.raises(httpx.HTTPStatusError, match="maximum context length"),
    ):
        recover_reply(manager, messages, model, generate, lambda messages: messages)
    hints = [r for r in caplog.records if "context window of 32768" in r.getMessage()]
    assert len(hints) == told


@pytest.mark.parametrize(
    ("base_url", "own"),
    [
        ("http://localhost:8080/v1", True),
        ("http://127.0.0.1:8080/v1", True),
        ("http://[::1]:8080/v1", True),
        ("http://192.168.1.20:8080/v1", True),
        ("http://gpu-box:8080/v1", True),
        ("http://gpu-box.local:8080/v1", True),
        ("http://100.101.102.103:8080/v1", True),
        ("http://gpu-box.tail1234.ts.net:8080/v1", True),
        ("https://llm.example.com/v1", False),
        ("https://8.8.8.8/v1", False),
        ("not a url", False),
    ],
)
def test_window_hint_only_for_custom_providers_on_the_own_network(
    monkeypatch, caplog, base_url, own
):
    """Whoever uses a hosted gateway can't change its context window."""
    from gptme.config import get_config
    from gptme.config.models import ProviderConfig
    from gptme.tools.autocompact.recovery import _still_too_long, overflow_advice

    provider = ProviderConfig(name="mygateway", base_url=base_url)
    monkeypatch.setattr(get_config().user, "providers", [provider])
    error = overflow()
    with caplog.at_level("WARNING", logger="gptme.tools.autocompact.recovery"):
        assert _still_too_long(error, "mygateway/my-model") is error
    assert ("context window of 32768" in caplog.text) == own
    assert (overflow_advice(error) is not None) == own


def test_many_context_rejections_are_bounded_to_eight_retries(
    tmp_path, monkeypatch, caplog
):
    from gptme.tools.autocompact.events import read_compaction_events
    from gptme.tools.autocompact.recovery import recover_reply

    messages = history()[:2]
    for index in range(128):
        messages.extend(
            [
                Message("assistant", f"old {index} " * 50),
                Message("system", "result " * 50),
            ]
        )
    messages.append(Message("user", "Continue"))
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    calls = []

    def generate(prepared):
        calls.append(prepared.copy())
        raise overflow()

    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages,
    )
    with (
        caplog.at_level("WARNING", logger="gptme.tools.autocompact.recovery"),
        pytest.raises(httpx.HTTPStatusError),
    ):
        recover_reply(manager, messages, "local/llama3.1:8b", generate, lambda m: m)
    assert len(calls) == 9
    # Older messages remain at the retry limit, so no window advice.
    assert "context window of 32768" not in caplog.text
    assert all(len(after) < len(before) for before, after in zip(calls, calls[1:]))
    assert manager.current_view is None
    assert manager.log.messages == messages
    assert len(read_compaction_events(manager.logdir)) == 8


@pytest.mark.parametrize("revocation", ["interrupt", "replacement"])
def test_server_revoked_during_retry_restores_only_its_own_epoch(
    client, tmp_path, monkeypatch, revocation
):
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    name = f"test-retry-revoked-{uuid4().hex}"
    response = client.put(
        f"/api/v2/conversations/{name}",
        json={"prompt": "System", "config": {"chat": {"workspace": str(tmp_path)}}},
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.get_json()["session_id"])
    assert session is not None
    manager = LogManager.load(name, lock=False)
    for message in history()[1:]:
        manager.append(message)
    manager.write()
    manager.create_view("original", manager.log.messages)
    manager.switch_view("original")
    calls = []

    def complete(messages, *args, **kwargs):
        calls.append(messages.copy())
        if len(calls) == 1:
            raise overflow()
        if revocation == "interrupt":
            session.interrupted = True
        else:
            with session.step_lock:
                session.step_seq += 1
                replacement = LogManager.load(name, lock=False)
                replacement.create_view("replacement", replacement.log.messages)
                replacement.switch_view("replacement")
        raise RuntimeError("cancelled provider request")

    monkeypatch.setattr(session_step, "_chat_complete", complete)
    monkeypatch.setattr(session_step, "trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages[:2] + active.log.messages[-1:],
    )
    session.generating = True
    try:
        session_step.step(name, session, "openai/gpt-4", tmp_path, stream=False)
        reloaded = LogManager.load(name, lock=False)
        assert len(calls) == 2
        assert reloaded.current_view == (
            "original" if revocation == "interrupt" else "replacement"
        )
        assert session.last_error is None
        assert reloaded.log.messages[-1].role == "user"
    finally:
        SessionManager.remove_session(session.id)


def test_pinned_state_restored_by_position_avoids_collision(tmp_path, monkeypatch):
    """Two reasoning messages sharing the same content+timestamp must not collide."""
    from datetime import datetime, timezone

    from gptme.llm.models import ModelMeta
    from gptme.tools.autocompact.recovery import compact_for_overflow

    tiny = ModelMeta(provider="unknown", model="gpt-4", context=300)
    monkeypatch.setattr(
        "gptme.tools.autocompact.engine.get_default_model", lambda: tiny
    )
    # Force same timestamp so the old dict key (ts, content, role, call_id) collides.
    shared_ts = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    reasoning = "<think>identical reasoning " * 10 + "</think>"
    droppable_msg = Message("assistant", reasoning, timestamp=shared_ts, pinned=False)
    pinned_msg = Message("assistant", reasoning, timestamp=shared_ts, pinned=True)
    messages = [
        Message("system", "System prompt"),
        Message("user", "Original task"),
        droppable_msg,
        Message("user", "First continue"),
        pinned_msg,
        Message("user", "Second continue " * 20),
    ]
    manager = LogManager(messages, logdir=tmp_path / "conversation")
    compacted = compact_for_overflow(manager)
    # Both reasoning messages are preserved (pinned during trim) and appear in order
    reasoning_msgs = [m for m in compacted if "<think>" in m.content]
    assert len(reasoning_msgs) == 2
    # Position-based restore: first is droppable, second is pinned
    assert not reasoning_msgs[0].pinned, "First reasoning message must remain droppable"
    assert reasoning_msgs[1].pinned, "Second reasoning message must remain pinned"


@pytest.mark.parametrize("revocation", ["interrupt", "replacement"])
def test_server_revoked_after_retry_does_not_commit_reply(
    client, tmp_path, monkeypatch, revocation
):
    """A successful retry that races an epoch revocation must not commit its reply."""
    from gptme.server import session_step
    from gptme.server.session_models import SessionManager

    name = f"test-revoked-after-retry-{uuid4().hex}"
    response = client.put(
        f"/api/v2/conversations/{name}",
        json={"prompt": "System", "config": {"chat": {"workspace": str(tmp_path)}}},
    )
    assert response.status_code == 200
    session = SessionManager.get_session(response.get_json()["session_id"])
    assert session is not None
    manager = LogManager.load(name, lock=False)
    for message in history()[1:]:
        manager.append(message)
    manager.write()
    calls = []

    def complete(messages, *args, **kwargs):
        calls.append(messages.copy())
        if len(calls) == 1:
            raise overflow()
        # Retry succeeded — revoke epoch after the LLM responds but before commit
        if revocation == "interrupt":
            session.interrupted = True
        else:
            with session.step_lock:
                session.step_seq += 1
        return "Recovered after revocation", None

    monkeypatch.setattr(session_step, "_chat_complete", complete)
    monkeypatch.setattr(session_step, "trigger_hook", lambda *a, **kw: [])
    monkeypatch.setattr(
        "gptme.tools.autocompact.recovery.compact_for_overflow",
        lambda active: active.log.messages[:2] + active.log.messages[-1:],
    )
    session.generating = True
    try:
        session_step.step(name, session, "openai/gpt-4", tmp_path, stream=False)
        reloaded = LogManager.load(name, lock=False)
        assert len(calls) == 2
        # Reply must NOT be committed — the epoch was revoked
        assert reloaded.log.messages[-1].role == "user"
        assert all(
            "Recovered" not in m.content
            for m in reloaded.log.messages
            if m.role == "assistant"
        )
    finally:
        SessionManager.remove_session(session.id)
