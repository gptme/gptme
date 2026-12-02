"""The ``acp_prompt_sent`` mark reaches copies that hold no stored prompt ID."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

# gptme.server needs the server extra; skip instead of failing collection.
pytest.importorskip("flask", reason="gptme.server needs the server extra")

import gptme.server.session_step as session_step
from gptme.logmanager import Log, LogManager
from gptme.message import Message


def _meta(manager: LogManager) -> list[dict]:
    return [dict(m.metadata or {}) for m in manager.log.messages if m.role == "user"]


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LogManager:
    """A tagged view over an untagged branch holding a stale reply.

    The branch's reply references the ID before the prompt, so
    ``_persist_acp_prompt_ids`` does not copy the ID onto the branch's prompt.
    """
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    manager = LogManager(logdir=tmp_path / "logs" / "acp-sent")
    prompt = Message("user", "q")
    manager.append(
        Message("assistant", "stale", metadata={"acp_answered_user_id": "old#0"})
    )
    manager.append(prompt)
    tagged = replace(prompt, metadata={"acp_prompt_id": "old#0"})
    manager.create_view("compacted-001", Log([Message("system", "sum"), tagged]))
    manager.switch_view("compacted-001")
    session_step._persist_acp_prompt_ids(manager)
    return manager


def test_sent_mark_reaches_untagged_prompt(manager: LogManager):
    session_step._set_acp_prompt_sent(manager, "old#0", True)
    manager.write()
    # the server stops before the reply is saved; the next run is on full history
    reloaded = LogManager.load(manager.logdir, lock=False)
    reloaded.switch_to_master()

    (meta,) = _meta(reloaded)
    assert meta.get("acp_prompt_id") is None
    assert meta.get("acp_prompt_sent") is True
    # done, so it is not sent again
    assert session_step._acp_answered_indices(reloaded.log.messages) == {0}


def test_sent_mark_is_cleared_from_untagged_prompt(manager: LogManager):
    session_step._set_acp_prompt_sent(manager, "old#0", True)
    manager.switch_to_master()
    # the set must reach the untagged copy, or the clear assertion is vacuous
    assert _meta(manager)[0].get("acp_prompt_sent") is True
    manager.switch_view("compacted-001")

    session_step._set_acp_prompt_sent(manager, "old#0", False)
    assert "acp_prompt_sent" not in _meta(manager)[0]
    manager.switch_to_master()
    assert "acp_prompt_sent" not in _meta(manager)[0]


def test_sent_mark_does_not_touch_a_different_stored_id(manager: LogManager):
    """One timestamp+content match is still left alone if its stored ID differs."""
    manager.switch_to_master()
    branch = manager._branches["main"]
    prompt = next(m for m in branch.messages if m.role == "user")
    other = replace(prompt, metadata={"acp_prompt_id": "other#0"})
    manager._branches["main"] = branch.replace(
        messages=[other if m is prompt else m for m in branch.messages]
    )
    manager.switch_view("compacted-001")

    session_step._set_acp_prompt_sent(manager, "old#0", True)

    manager.switch_to_master()
    (meta,) = _meta(manager)
    assert meta.get("acp_prompt_id") == "other#0"
    assert "acp_prompt_sent" not in meta


def test_sent_mark_leaves_ambiguous_and_tagged_prompts_alone(manager: LogManager):
    manager.switch_to_master()
    prompt = next(m for m in manager.log.messages if m.role == "user")
    other = replace(prompt, metadata={"acp_prompt_id": "other#0"})
    # identical prompts: which one was sent is unknown
    manager._branches["main"] = manager._branches["main"].append(other)
    manager.switch_view("compacted-001")

    session_step._set_acp_prompt_sent(manager, "old#0", True)

    assert _meta(manager)[0].get("acp_prompt_sent") is True
    manager.switch_to_master()
    assert not any(m.get("acp_prompt_sent") for m in _meta(manager))


def test_sent_mark_reaches_prompt_when_no_copy_has_the_id(tmp_path: Path):
    """No stored ID anywhere: the ID's timestamp+content key still identifies it."""
    manager = LogManager(logdir=tmp_path / "logs" / "acp-untagged")
    prompt = Message("user", "q")
    manager.append(prompt)
    prompt_id = session_step._acp_prompt_ids([prompt])[0]
    assert session_step._acp_prompt_id_key(prompt_id) == session_step._acp_prompt_key(
        prompt
    )

    session_step._set_acp_prompt_sent(manager, prompt_id, True)
    manager.write()

    reloaded = LogManager.load(manager.logdir, lock=False)
    (meta,) = _meta(reloaded)
    assert meta.get("acp_prompt_id") is None
    assert meta.get("acp_prompt_sent") is True
    assert session_step._acp_answered_indices(reloaded.log.messages) == {0}

    session_step._set_acp_prompt_sent(reloaded, prompt_id, False)
    reloaded.write()
    assert (
        "acp_prompt_sent" not in _meta(LogManager.load(manager.logdir, lock=False))[0]
    )


def test_sent_mark_ignores_a_prompt_id_without_the_key_shape(tmp_path: Path):
    """An unrecognised ID shape must not match by a truncated key."""
    manager = LogManager(logdir=tmp_path / "logs" / "acp-bad-id")
    manager.append(Message("user", "q"))

    session_step._set_acp_prompt_sent(manager, "old", True)

    assert "acp_prompt_sent" not in _meta(manager)[0]


def test_sent_mark_is_idempotent(manager: LogManager):
    session_step._set_acp_prompt_sent(manager, "old#0", True)
    session_step._set_acp_prompt_sent(manager, "old#0", True)
    manager.switch_to_master()
    (meta,) = _meta(manager)
    assert meta.get("acp_prompt_sent") is True

    session_step._set_acp_prompt_sent(manager, "old#0", False)
    session_step._set_acp_prompt_sent(manager, "old#0", False)
    assert "acp_prompt_sent" not in _meta(manager)[0]


def test_prompt_id_key_rejects_a_non_key_suffix():
    assert session_step._acp_prompt_id_key("old#0") is None
    assert session_step._acp_prompt_id_key("2026-01-01T00:00:00#nothex#0") is None
    assert session_step._acp_prompt_id_key(
        "2026-01-01T00:00:00#0123456789abcdef#2"
    ) == ("2026-01-01T00:00:00#0123456789abcdef")


def test_sent_mark_matches_a_microsecond_timestamp(tmp_path: Path):
    """The ID embeds the same ``isoformat()`` the copy recomputes, tz included."""
    manager = LogManager(logdir=tmp_path / "logs" / "acp-micro")
    prompt = Message(
        "user",
        "q",
        timestamp=datetime(2026, 1, 1, 12, 0, 0, 123456, tzinfo=timezone.utc),
    )
    manager.append(prompt)
    prompt_id = session_step._acp_prompt_ids([prompt])[0]
    assert prompt_id.startswith("2026-01-01T12:00:00.123456+00:00#")

    session_step._set_acp_prompt_sent(manager, prompt_id, True)

    assert _meta(manager)[0].get("acp_prompt_sent") is True


def test_sent_mark_skips_untagged_prompt_when_the_key_is_ambiguous(tmp_path: Path):
    """A copy holding one of two identical prompts is not attributed to either ID."""
    manager = LogManager(logdir=tmp_path / "logs" / "acp-ambig")
    timestamp = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    first = Message("user", "q", timestamp=timestamp)
    second = Message("user", "q", timestamp=timestamp)
    manager.append(first)
    manager.append(second)
    ids = session_step._acp_prompt_ids([first, second])
    manager.create_view(
        "compacted-001",
        Log(
            [
                Message("system", "sum"),
                replace(first, metadata={"acp_prompt_id": ids[0]}),
                replace(second, metadata={"acp_prompt_id": ids[1]}),
            ]
        ),
    )
    # full history kept only the second prompt, untagged; the first was deleted
    manager._branches["main"] = manager._branches["main"].replace(messages=[second])
    manager.switch_view("compacted-001")

    session_step._set_acp_prompt_sent(manager, ids[0], True)

    manager.switch_to_master()
    (meta,) = _meta(manager)
    assert "acp_prompt_sent" not in meta
