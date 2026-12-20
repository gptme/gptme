"""Work footer semantics: zeros omitted, success is not attention."""

from pathlib import Path
from types import SimpleNamespace

from gptme.tui.work import (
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
