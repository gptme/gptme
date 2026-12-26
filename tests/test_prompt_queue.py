"""Tests for the durable prompt queue (`gptme.prompt_queue`).

Focuses on how ``drain_prompt_queue`` handles malformed lines: a truncated or
corrupted JSONL line (e.g. a half-written record left by a crash mid-append)
must survive a drain cycle rather than being silently deleted.
"""

import json
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from gptme.message import Message, MessageMetadata
from gptme.prompt_queue import (
    PromptQueueError,
    client_id_is_queued,
    drain_prompt_queue,
    drain_steer_prompts,
    get_prompt_queue_path,
    park_prompts,
    queue_prompt,
    requeue_prompts,
)


def _write_malformed_line(logdir, raw: str) -> None:
    """Append a raw (non-JSON) line directly to the queue file."""
    queue_path = get_prompt_queue_path(logdir)
    with queue_path.open("a", encoding="utf-8") as f:
        f.write(raw + "\n")


def test_drain_preserves_malformed_line(tmp_path):
    """A malformed queue line survives a drain instead of being dropped.

    Regression: ``drain_prompt_queue`` used to ``continue`` past a
    ``JSONDecodeError`` without re-appending the offending line to
    ``remaining``, so the line was removed from the queue file and lost
    forever on the next drain.
    """
    logdir = tmp_path / "preserve-malformed"
    logdir.mkdir()

    queue_prompt(logdir, "valid prompt")
    _write_malformed_line(logdir, '{"content": "truncated')  # truncated JSON

    drained = drain_prompt_queue(logdir)

    # The valid record is drained normally.
    assert len(drained) == 1
    assert "valid prompt" in drained[0].content

    # The malformed line is preserved on disk for inspection / retry.
    queue_path = get_prompt_queue_path(logdir)
    assert queue_path.exists(), "malformed line was dropped instead of preserved"
    remaining = queue_path.read_text(encoding="utf-8")
    assert '{"content": "truncated' in remaining


def test_drain_preserves_malformed_line_across_drains(tmp_path):
    """The preserved malformed line is stable across repeated drains."""
    logdir = tmp_path / "preserve-across-drains"
    logdir.mkdir()

    _write_malformed_line(logdir, '{"content": "truncated')

    assert drain_prompt_queue(logdir) == []
    assert drain_prompt_queue(logdir) == []

    queue_path = get_prompt_queue_path(logdir)
    assert queue_path.exists()
    assert '{"content": "truncated' in queue_path.read_text(encoding="utf-8")


def test_skill_invocation_metadata_roundtrip(tmp_path: Path) -> None:
    queue_prompt(tmp_path, "skill prompt", skill_invocation_id="invocation-123")

    record = json.loads(get_prompt_queue_path(tmp_path).read_text(encoding="utf-8"))
    assert record["content"] == "skill prompt"
    assert record["skill_invocation_id"] == "invocation-123"

    (message,) = drain_prompt_queue(tmp_path)
    assert message.content == "skill prompt"
    assert message.role == "user"
    assert message.quiet is True
    assert message.metadata == {"skill_invocation_id": "invocation-123"}
    assert message.to_dict()["metadata"] == message.metadata


def test_prompt_without_skill_invocation_metadata(tmp_path: Path) -> None:
    queue_prompt(tmp_path, "regular prompt")

    record = json.loads(get_prompt_queue_path(tmp_path).read_text(encoding="utf-8"))
    assert "skill_invocation_id" not in record

    (message,) = drain_prompt_queue(tmp_path)
    assert message.content == "regular prompt"
    assert message.metadata is None
    assert "metadata" not in message.to_dict()


@pytest.mark.parametrize("invocation_id", [None, "", " \t", 123, True, [], {}])
def test_drain_ignores_malformed_skill_invocation_metadata(
    tmp_path: Path, invocation_id: object
) -> None:
    get_prompt_queue_path(tmp_path).write_text(
        json.dumps({"content": "valid prompt", "skill_invocation_id": invocation_id})
        + "\n",
        encoding="utf-8",
    )

    (message,) = drain_prompt_queue(tmp_path)
    assert message.content == "valid prompt"
    assert message.metadata is None
    assert not get_prompt_queue_path(tmp_path).exists()


def test_skill_invocation_metadata_survives_partial_drain(tmp_path: Path) -> None:
    queue_prompt(tmp_path, "first prompt")
    queue_prompt(tmp_path, "steering prompt", steer=True)
    queue_prompt(tmp_path, "skill prompt", skill_invocation_id="invocation-123")

    assert [
        message.content for message in drain_prompt_queue(tmp_path, max_items=1)
    ] == ["first prompt"]
    (skill_message,) = drain_prompt_queue(tmp_path)
    assert skill_message.content == "skill prompt"
    assert skill_message.metadata == {"skill_invocation_id": "invocation-123"}

    (steer_message,) = drain_steer_prompts(tmp_path)
    assert steer_message.content == "steering prompt"
    assert steer_message.metadata == {"steer": True}
    assert not get_prompt_queue_path(tmp_path).exists()


def test_requeue_prompts_prepends_and_preserves_metadata(tmp_path: Path) -> None:
    queue_prompt(tmp_path, "already on disk")
    parked = [
        Message("user", "parked first", metadata={"skill_invocation_id": "inv-1"}),
        Message(
            "user",
            "parked steer",
            metadata=cast(MessageMetadata, {"steer": True}),
        ),
        Message("user", "   "),
    ]

    assert requeue_prompts(tmp_path, parked) == 2
    assert [message.content for message in drain_prompt_queue(tmp_path)] == [
        "parked first",
        "already on disk",
    ]
    (steer_message,) = drain_steer_prompts(tmp_path)
    assert steer_message.content == "parked steer"
    assert not get_prompt_queue_path(tmp_path).exists()


def test_requeue_prompts_append_keeps_existing_ahead(tmp_path: Path) -> None:
    queue_prompt(tmp_path, "already on disk")
    assert requeue_prompts(tmp_path, [Message("user", "later")], prepend=False) == 1
    assert [message.content for message in drain_prompt_queue(tmp_path)] == [
        "already on disk",
        "later",
    ]


def test_requeue_prompts_preserves_non_user_role(tmp_path: Path) -> None:
    assert requeue_prompts(tmp_path, [Message("system", "subagent done")]) == 1
    (message,) = drain_prompt_queue(tmp_path)
    assert message.role == "system"
    assert message.content == "subagent done"


@pytest.mark.parametrize("role", ["tool", [], {}, None, 123])
def test_requeue_prompts_unknown_role_defaults_to_user(
    tmp_path: Path, role: object
) -> None:
    get_prompt_queue_path(tmp_path).write_text(
        json.dumps({"content": "mystery", "role": role}) + "\n", encoding="utf-8"
    )
    (message,) = drain_prompt_queue(tmp_path)
    assert message.role == "user"
    assert message.content == "mystery"


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_requeue_failure_preserves_existing_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """A partial staging write or failed publish cannot erase durable intent."""
    queue_prompt(tmp_path, "already durable")
    queue_path = get_prompt_queue_path(tmp_path)
    original = queue_path.read_bytes()
    write_text = Path.write_text

    def fail_write(path: Path, text: str, *args, **kwargs) -> int:
        # Model ENOSPC after truncation and a partial write, not before open.
        write_text(path, text[:7], *args, **kwargs)
        raise OSError("synthetic disk full")

    def fail_replace(*args, **kwargs) -> None:
        raise OSError("synthetic publish failure")

    if failure == "write":
        monkeypatch.setattr(Path, "write_text", fail_write)
    else:
        monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="synthetic"):
        requeue_prompts(tmp_path, [Message("user", "parked intent")])

    assert queue_path.read_bytes() == original
    assert {path.name for path in tmp_path.iterdir()} == {
        "prompt-queue.jsonl",
        ".prompt-queue.lock",
    }
    assert [message.content for message in drain_prompt_queue(tmp_path)] == [
        "already durable"
    ]


def test_prompt_queue_tolerates_invalid_utf8(tmp_path):
    from gptme.prompt_queue import drain_prompt_queue, queue_prompt

    good = json.dumps({"role": "user", "content": "q", "branch": "main"}).encode()
    (tmp_path / "prompt-queue.jsonl").write_bytes(b"\xff\xfe\n" + good + b"\n")
    msgs = drain_prompt_queue(tmp_path)  # was UnicodeDecodeError
    assert [m.content for m in msgs] == ["q"]
    # the undecodable line is kept byte-for-byte, not dropped or rewritten
    assert (tmp_path / "prompt-queue.jsonl").read_bytes() == b"\xff\xfe\n"
    queue_prompt(tmp_path, "later")  # append path also works


def test_prompt_queue_deeply_nested_line_is_skipped(tmp_path):
    from gptme.prompt_queue import drain_prompt_queue

    (tmp_path / "prompt-queue.jsonl").write_text("[" * 100000 + "\n")
    assert drain_prompt_queue(tmp_path) == []  # was RecursionError


def test_prompt_queue_keeps_json_line_with_raw_invalid_bytes(tmp_path):
    from gptme.prompt_queue import drain_prompt_queue

    raw = b'{"role": "user", "content": "a\xffb", "branch": "main"}\n'
    (tmp_path / "prompt-queue.jsonl").write_bytes(raw)
    # Draining it would hand lone surrogates to the conversation and the model.
    assert drain_prompt_queue(tmp_path) == []
    assert (tmp_path / "prompt-queue.jsonl").read_bytes() == raw


def test_prompt_queue_keeps_json_line_with_escaped_lone_surrogate(tmp_path):
    from gptme.prompt_queue import drain_prompt_queue

    # Pure ASCII, but json.loads yields a lone U+DCFF.
    raw = b'{"role": "user", "content": "a\\udcffb", "branch": "main"}\n'
    (tmp_path / "prompt-queue.jsonl").write_bytes(raw)
    assert drain_prompt_queue(tmp_path) == []
    assert (tmp_path / "prompt-queue.jsonl").read_bytes() == raw


@pytest.mark.parametrize("steer", [False, True])
@pytest.mark.parametrize("writer", ["queue", "requeue"])
def test_queue_rejects_surrogates_before_persisting(tmp_path, steer, writer):
    queue_prompt(tmp_path, "already durable")
    original = get_prompt_queue_path(tmp_path).read_bytes()
    content = b"filename-\xff".decode("utf-8", errors="surrogateescape")
    with pytest.raises(PromptQueueError):
        if writer == "queue":
            queue_prompt(tmp_path, content, steer=steer)
        else:
            requeue_prompts(
                tmp_path, [Message("user", content, metadata={"steer": steer})]
            )
    assert get_prompt_queue_path(tmp_path).read_bytes() == original
    assert [m.content for m in drain_prompt_queue(tmp_path)] == ["already durable"]


def test_requeue_prompts_parks_encodable_siblings_of_a_rejected_record(tmp_path):
    """A drained [ok, surrogate, ok] batch must not lose its valid prompts."""
    bad = b"filename-\xff".decode("utf-8", errors="surrogateescape")
    with pytest.raises(PromptQueueError, match="2 parked"):
        requeue_prompts(
            tmp_path,
            [Message("user", "ok-1"), Message("user", bad), Message("user", "ok-2")],
        )
    assert [m.content for m in drain_prompt_queue(tmp_path)] == ["ok-1", "ok-2"]


def test_park_prompts_counts_only_what_it_parked(tmp_path):
    """The chat loop must not die on, or re-run, a batch with one bad prompt."""
    bad = b"filename-\xff".decode("utf-8", errors="surrogateescape")
    batch = [Message("user", "ok-1"), Message("user", bad), Message("user", "/ok-2")]
    assert park_prompts(tmp_path, batch) == 2
    assert [m.content for m in drain_prompt_queue(tmp_path)] == ["ok-1", "/ok-2"]


def test_client_id_is_queued_until_drained(tmp_path: Path) -> None:
    """The queue file is what survives a restart, so it is what remembers the id."""
    assert not client_id_is_queued(tmp_path, "a")
    queue_prompt(tmp_path, "one more thing", steer=True, client_id="a")
    queue_prompt(tmp_path, "other", steer=True, client_id="b", branch="side")
    assert client_id_is_queued(tmp_path, "a")
    assert not client_id_is_queued(tmp_path, "b")
    assert client_id_is_queued(tmp_path, "b", branch="side")
    assert not client_id_is_queued(tmp_path, "a" * 5)
    drain_steer_prompts(tmp_path)
    assert not client_id_is_queued(tmp_path, "a")


def test_client_id_in_transcript_reads_the_full_history(tmp_path: Path) -> None:
    """A steer compacted out of the active view was still delivered."""
    from gptme.logmanager import Log, LogManager
    from gptme.prompt_queue import client_id_in_transcript

    delivered = Message("user", "be brief", metadata={"client_id": "gone"})
    manager = LogManager([delivered], logdir=tmp_path)
    manager.write()
    manager._views["compacted-001"] = Log([Message("system", "summary")])
    manager.current_view = "compacted-001"

    assert [m.content for m in manager.log.messages] == ["summary"]
    with patch.object(LogManager, "load", return_value=manager):
        assert client_id_in_transcript(tmp_path, "gone")
        assert not client_id_in_transcript(tmp_path, "other")
