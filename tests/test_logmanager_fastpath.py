"""Tests for fast JSONL deserialization and clean-rewrite _preserve_skipped_rows skip."""

from pathlib import Path

import pytest
from dateutil.parser import isoparse

from gptme.logmanager import Log
from gptme.logmanager.manager import _parse_iso_timestamp
from gptme.message import Message


def test_parse_iso_timestamp_matches_isoparse() -> None:
    """Fast fromisoformat path with isoparse fallback matches isoparse on all formats."""
    samples = [
        "2026-12-01T10:00:00+00:00",
        "2026-12-01T10:00:00.123456Z",
        "2026-12-01T10:00:00",
        "20261201T100000+0200",
        "2026-12-01 10:00:00+02:00",
    ]
    for s in samples:
        assert _parse_iso_timestamp(s) == isoparse(s)


def test_write_jsonl_skips_preserve_on_clean_unchanged_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewriting an unchanged clean transcript skips _preserve_skipped_rows."""
    import gptme.logmanager.manager as mgr

    jsonl_file = tmp_path / "conversation.jsonl"
    Log([Message("user", "one"), Message("assistant", "two")]).write_jsonl(jsonl_file)
    loaded = Log.read_jsonl(jsonl_file)
    assert loaded.persisted_clean is True

    calls: list[Path] = []
    orig = mgr._preserve_skipped_rows

    def spy(target: Path) -> None:
        calls.append(target)
        orig(target)

    monkeypatch.setattr(mgr, "_preserve_skipped_rows", spy)

    # Clean, unchanged transcript: rewrite should skip _preserve_skipped_rows
    rewritten = loaded.pop().write_jsonl(jsonl_file, append=False)
    assert calls == []
    assert rewritten.persisted_clean is True

    # External append of a corrupt line invalidates the clean fast path
    with open(jsonl_file, "a", encoding="utf-8") as f:
        f.write("{corrupt json\n")
    rewritten.write_jsonl(jsonl_file, append=False)
    assert len(calls) == 1
    sidecar = jsonl_file.with_name(jsonl_file.name + ".skipped")
    assert sidecar.exists()
    assert b"{corrupt json" in sidecar.read_bytes()


def test_write_jsonl_runs_preserve_when_read_saw_skipped_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transcript that had skipped rows on read must still run _preserve_skipped_rows."""
    import gptme.logmanager.manager as mgr

    jsonl_file = tmp_path / "conversation.jsonl"
    jsonl_file.write_text(
        '{"role": "user", "content": "ok"}\nnot-json\n', encoding="utf-8"
    )
    loaded = Log.read_jsonl(jsonl_file)
    assert loaded.persisted_clean is False

    calls: list[Path] = []
    orig = mgr._preserve_skipped_rows

    def spy(target: Path) -> None:
        calls.append(target)
        orig(target)

    monkeypatch.setattr(mgr, "_preserve_skipped_rows", spy)
    loaded.write_jsonl(jsonl_file, append=False)
    assert len(calls) == 1
    assert (
        b"not-json" in jsonl_file.with_name(jsonl_file.name + ".skipped").read_bytes()
    )
