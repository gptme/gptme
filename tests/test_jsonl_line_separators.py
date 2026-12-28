"""JSONL readers must split rows on newlines only.

``str.splitlines()`` also splits on U+2028, U+2029 and U+0085, which JSON allows
unescaped inside strings (``JSON.stringify``, ``jq``, ``ensure_ascii=False``).
"""

import json
from pathlib import Path

import pytest

from gptme.cli.cmd_resume import _last_reasoning, _user_message
from gptme.lessons.skill_events import EVENTS_FILENAME, read_skill_events
from gptme.logmanager.manager import Log, _disk_snapshot, _MergedSnapshot
from gptme.prompt_queue import (
    _write_parked_lines,
    drain_prompt_queue,
    get_prompt_queue_path,
)
from gptme.tools.chats import _search_codex_session
from gptme.tools.subagent.control import (
    CONTROL_FILENAME,
    discard_control_ops,
    drain_control_ops,
)
from gptme.util.context_savings import (
    CONTEXT_SAVINGS_FILENAME,
    summarize_context_savings,
)

separators = pytest.mark.parametrize(
    "sep", ["\u2028", "\u2029", "\x85"], ids=["u2028", "u2029", "u0085"]
)


def _row(**record) -> str:
    return json.dumps(record, ensure_ascii=False)


def _write(path: Path, *rows: str) -> Path:
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return path


@separators
def test_drain_prompt_queue(tmp_path, sep):
    _write(get_prompt_queue_path(tmp_path), _row(content=f"a{sep}b"))

    assert [m.content for m in drain_prompt_queue(tmp_path)] == [f"a{sep}b"]


@separators
def test_parking_keeps_existing_row(tmp_path, sep):
    row = _row(content=f"a{sep}b")
    path = _write(get_prompt_queue_path(tmp_path), row)
    new = _row(content="c")

    _write_parked_lines(tmp_path, path, [new], prepend=False)

    assert path.read_text(encoding="utf-8") == f"{row}\n{new}\n"


@separators
def test_pending_peer_branches(tmp_path, sep):
    pytest.importorskip("flask", reason="flask not installed; install -E server")
    from gptme.server.session_step import _pending_peer_branches

    _write(
        get_prompt_queue_path(tmp_path),
        _row(content=f"a{sep}b", peer_sender="other", branch="side"),
    )

    assert _pending_peer_branches(tmp_path) == {"main", "side"}


@separators
def test_disk_snapshot(tmp_path, sep):
    path = _write(
        tmp_path / "conversation.jsonl", _row(role="user", content=f"a{sep}b")
    )
    log = Log.read_jsonl(path)
    merged = _MergedSnapshot((0, 0), path.stat().st_size, tuple(log.messages))

    snapshot = _disk_snapshot(merged, path.read_bytes(), path)

    assert snapshot is not merged
    assert [m.content for m in snapshot.messages] == [f"a{sep}b"]


@separators
def test_resume_readers(tmp_path, sep):
    _write(
        tmp_path / "conversation.jsonl",
        _row(role="user", content=f"first{sep}second"),
        _row(role="assistant", content=f"third{sep}fourth"),
    )

    assert _user_message(tmp_path) == f"first{sep}second"
    assert _last_reasoning(tmp_path) == f"third{sep}fourth"


@separators
def test_read_skill_events(tmp_path, sep):
    _write(
        tmp_path / EVENTS_FILENAME,
        _row(
            invocation_id="inv-1",
            session_id="sess-1",
            skill_name=f"skill{sep}name",
            skill_path=f"/skills/a{sep}b",
            surface="cli",
            phase="started",
            timestamp="2026-01-01T00:00:00+00:00",
        ),
    )

    events = read_skill_events(tmp_path)
    assert [e.skill_name for e in events] == [f"skill{sep}name"]


@separators
def test_summarize_context_savings(tmp_path, sep):
    _write(
        tmp_path / CONTEXT_SAVINGS_FILENAME,
        _row(source=f"shell{sep}tool", saved_tokens=42),
    )

    summary = summarize_context_savings(tmp_path)
    assert summary.entries == 1
    assert summary.total_saved_tokens == 42
    assert summary.saved_tokens_by_source == {f"shell{sep}tool": 42}


@separators
def test_search_codex_session(tmp_path, sep):
    path = _write(
        tmp_path / "codex.jsonl",
        _row(
            type="response_item",
            payload={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"needle a{sep}b"}],
            },
        ),
    )

    hits = _search_codex_session(path, "needle")

    assert [h["content"] for h in hits] == [f"needle a{sep}b"]


@separators
def test_knowledge_load_entries(tmp_path, monkeypatch, sep):
    from gptme import knowledge

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    entry = knowledge.knowledge_save("problem", "resolution")
    entry["problem"] = f"a{sep}b"
    _write(knowledge._entries_file(), _row(**entry))

    assert [e["problem"] for e in knowledge._load_entries()] == [f"a{sep}b"]


@separators
def test_drain_control_ops(tmp_path, sep):
    _write(tmp_path / CONTROL_FILENAME, _row(op="message", text=f"a{sep}b"))

    assert drain_control_ops(tmp_path) == [{"op": "message", "text": f"a{sep}b"}]


@separators
def test_discard_control_ops_keeps_other_row(tmp_path, sep):
    keep = _row(op="message", text=f"a{sep}b")
    path = _write(tmp_path / CONTROL_FILENAME, _row(op="cancel"), keep)

    assert discard_control_ops(tmp_path, "cancel") == 1
    assert path.read_text(encoding="utf-8") == f"{keep}\n"
