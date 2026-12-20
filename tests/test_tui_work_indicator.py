"""Work footer semantics: zeros omitted, success is not attention."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.tui.work import (
    _build_work_sections,
    _build_work_summary,
    format_work_indicator,
    is_unviewed,
    load_viewed,
    needs_attention,
    save_viewed,
    work_key,
)


def test_format_work_indicator_omits_zeros() -> None:
    assert format_work_indicator() is None
    assert format_work_indicator(running=0, armed=0, attention=0) is None
    assert (
        format_work_indicator(running=1, armed=1, attention=0)
        == "Work: 1 running · 1 armed · Ctrl+T"
    )
    assert format_work_indicator(armed=1) == "Work: 1 armed · Ctrl+T"
    assert format_work_indicator(attention=4) == "Work: 4 attention · Ctrl+T"
    assert "unread" not in (format_work_indicator(running=1) or "")


def test_success_is_not_attention_clarification_is() -> None:
    assert not needs_attention("success")
    assert not needs_attention("running")
    assert not needs_attention("cancelled")
    assert needs_attention("clarification_needed")
    assert needs_attention("failure")
    assert needs_attention("timeout")
    assert needs_attention("budget_exceeded")
    assert needs_attention("blocked_external")


def test_viewed_roundtrip_is_per_logdir(tmp_path: Path) -> None:
    child = SimpleNamespace(run_id="run-1", started_at=12.5, status="success")
    key = work_key(tmp_path, "main", child)
    save_viewed(tmp_path, {key})
    loaded = load_viewed(tmp_path)
    assert key in loaded
    assert not is_unviewed(loaded, tmp_path, "main", child)
    other = SimpleNamespace(run_id="run-1", started_at=12.5, status="success")
    assert is_unviewed(loaded, tmp_path, "other", other)
    assert is_unviewed(set(), tmp_path, "main", child)
    running = SimpleNamespace(run_id="run-1", started_at=12.5, status="running")
    assert not is_unviewed(set(), tmp_path, "main", running)


def test_corrupt_viewed_file_is_empty(tmp_path: Path) -> None:
    (tmp_path / "tui-work-viewed.json").write_text("{not-json", encoding="utf-8")
    assert load_viewed(tmp_path) == set()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        [None, [], ["main", "run", 1]],
        [[1, "run", 1, "success"], ["main", 1, 1, "success"]],
        [["main", "run", "bad", "success"], ["main", "run", 1, None]],
    ],
)
def test_invalid_viewed_records_are_ignored(tmp_path: Path, payload: object) -> None:
    (tmp_path / "tui-work-viewed.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    assert load_viewed(tmp_path) == set()


def test_viewed_without_logdir_and_foreign_markers(tmp_path: Path) -> None:
    assert load_viewed(None) == set()
    assert save_viewed(None, set()) is True
    child = SimpleNamespace(run_id="run-1", started_at=12.5, status="success")
    local = work_key(tmp_path, None, child)
    foreign = work_key(tmp_path / "other", None, child)
    assert local[1] == "main"
    assert save_viewed(tmp_path, {local, foreign}) is True
    assert load_viewed(tmp_path) == {local}


def test_work_summary_snapshot_errors_are_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*args: object, **kwargs: object) -> list:
        raise OSError("snapshot unavailable")

    monkeypatch.setattr("gptme.tools.subagent.subagent_snapshots", unavailable)
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", unavailable)
    assert _build_work_summary(tmp_path, "main") == ""
    assert _build_work_sections(None, None) == ("", "")


@pytest.mark.parametrize(("status", "icon"), [("cancelled", "✗"), ("fired", "✓")])
def test_work_summary_terminal_monitors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, icon: str
) -> None:
    monkeypatch.setattr("gptme.tui.work.time.time", lambda: 100.0)
    watch = SimpleNamespace(
        id="check",
        kind="until",
        status=status,
        created=90.0,
        deadline=120.0,
        description="Check the build",
    )
    monkeypatch.setattr("gptme.tools.subagent.subagent_snapshots", lambda *a, **kw: [])
    monkeypatch.setattr("gptme.tools.watch.watch_snapshots", lambda *a, **kw: [watch])
    summary = _build_work_summary(tmp_path, "main")
    assert f"{icon} check (until)  [{status}] age=10s 20s left" in summary
    assert "Check the build" in summary


def test_save_viewed_write_error_keeps_existing_markers(tmp_path: Path) -> None:
    """A failed write returns False instead of raising, and does not truncate.

    Reproduces the Greptile P1 / AI-review P2: opening a transcript must not
    tear down the TUI on a write error, and the previous markers must survive.
    The temp path is a directory so the atomic write fails with OSError.
    """
    child = SimpleNamespace(run_id="run-1", started_at=12.5, status="success")
    key = work_key(tmp_path, "main", child)
    assert save_viewed(tmp_path, {key}) is True

    (tmp_path / "tui-work-viewed.json.tmp").mkdir()
    other = SimpleNamespace(run_id="run-2", started_at=13.5, status="success")
    assert save_viewed(tmp_path, {work_key(tmp_path, "main", other)}) is False

    loaded = load_viewed(tmp_path)
    assert key in loaded
    assert not is_unviewed(loaded, tmp_path, "main", child)
