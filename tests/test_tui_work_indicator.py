"""Work footer semantics: zeros omitted, success is not attention."""

import errno
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import cast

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


@pytest.mark.parametrize(
    ("status", "unviewed", "viewed"),
    [
        ("success", False, False),
        ("running", False, False),
        ("cancelled", False, False),
        # Opening a transcript does not resolve a request...
        ("clarification_needed", True, True),
        ("blocked_external", True, True),
        # ...but a failure must not sit in the footer after it has been seen.
        ("failure", True, False),
        ("timeout", True, False),
        ("budget_exceeded", True, False),
    ],
)
def test_needs_attention(status: str, unviewed: bool, viewed: bool) -> None:
    assert needs_attention(status, viewed=False) is unviewed
    assert needs_attention(status, viewed=True) is viewed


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


def test_concurrent_viewed_saves_keep_both_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two TUIs may save stale in-memory sets while the first replaces its file."""
    first = work_key(
        tmp_path,
        "main",
        SimpleNamespace(run_id="first", started_at=1, status="success"),
    )
    second = work_key(
        tmp_path,
        "main",
        SimpleNamespace(run_id="second", started_at=2, status="success"),
    )
    replacing = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    replace = os.replace
    sources: list[Path] = []

    def paused_replace(src: Path, dst: Path) -> None:
        sources.append(Path(src))
        if len(sources) == 1:
            replacing.set()
            assert release.wait(5)
        replace(src, dst)

    def second_save() -> bool:
        from gptme.logmanager.locking import conversation_lifecycle_lock

        try:
            # Prove the first save holds the real cross-process gate before
            # releasing it. Removing the lock must fail, not depend on timing.
            with (
                pytest.raises(OSError, match=".") as contention,
                conversation_lifecycle_lock(tmp_path, blocking=False),
            ):
                pass
            assert contention.value.errno in (errno.EAGAIN, errno.EACCES, errno.EDEADLK)
        finally:
            second_started.set()
        return save_viewed(tmp_path, {second})

    monkeypatch.setattr("gptme.tui.work.os.replace", paused_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(save_viewed, tmp_path, {first})
        try:
            assert replacing.wait(5)
            b = pool.submit(second_save)
            assert second_started.wait(5)
        finally:
            release.set()
        assert a.result(timeout=5)
        assert b.result(timeout=5)

    assert load_viewed(tmp_path) == {first, second}
    assert len(set(sources)) == 2
    assert all(not src.exists() for src in sources)


def test_save_viewed_read_error_preserves_unreadable_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = work_key(
        tmp_path,
        "main",
        SimpleNamespace(run_id="first", started_at=1, status="success"),
    )
    second = work_key(
        tmp_path,
        "main",
        SimpleNamespace(run_id="second", started_at=2, status="success"),
    )
    assert save_viewed(tmp_path, {first})
    marker = tmp_path / "tui-work-viewed.json"
    original = marker.read_bytes()
    read_text = Path.read_text

    def unreadable(path: Path, encoding: str | None = None) -> str:
        if path == marker:
            raise PermissionError("unreadable markers")
        return read_text(path, encoding=encoding)

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert load_viewed(tmp_path) == set()  # TUI startup still tolerates it.
    assert save_viewed(tmp_path, {second}) is False
    assert marker.read_bytes() == original


@pytest.mark.parametrize("failure", ["create", "replace", "lock"])
def test_save_viewed_write_error_keeps_existing_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Filesystem failures stay cosmetic and preserve the previous markers."""
    child = SimpleNamespace(run_id="run-1", started_at=12.5, status="success")
    key = work_key(tmp_path, "main", child)
    assert save_viewed(tmp_path, {key}) is True

    def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("read-only filesystem")

    target = {
        "create": "tempfile.NamedTemporaryFile",
        "replace": "os.replace",
        "lock": "conversation_lifecycle_lock",
    }[failure]
    monkeypatch.setattr(f"gptme.tui.work.{target}", unavailable)
    other = SimpleNamespace(run_id="run-2", started_at=13.5, status="success")
    assert save_viewed(tmp_path, {work_key(tmp_path, "main", other)}) is False

    loaded = load_viewed(tmp_path)
    assert key in loaded
    assert not is_unviewed(loaded, tmp_path, "main", child)
    assert not list(tmp_path.glob("tui-work-viewed.json.*.tmp"))


# --- background shell jobs ---------------------------------------------------


@pytest.fixture
def fake_jobs(tmp_path: Path):
    """Register stand-in jobs for the conversation named like ``tmp_path``."""
    from gptme.tools import shell_background

    conv = tmp_path.name

    def add(job_id: int, command: str, *, running: bool = True, branch: str = "main"):
        job = SimpleNamespace(
            id=job_id,
            command=command,
            branch=branch,
            is_running=lambda: running,
            elapsed_time=lambda: 83.0,
        )
        with shell_background._job_lock:
            shell_background._background_jobs.setdefault(conv, {})[job_id] = cast(
                "shell_background.BackgroundJob", job
            )
        return job

    yield add
    with shell_background._job_lock:
        shell_background._background_jobs.pop(conv, None)


def test_format_work_indicator_counts_jobs() -> None:
    assert format_work_indicator(jobs=1) == "Work: 1 job · Ctrl+T"
    assert format_work_indicator(jobs=3) == "Work: 3 jobs · Ctrl+T"
    assert (
        format_work_indicator(running=1, jobs=2, armed=1)
        == "Work: 1 running · 2 jobs · 1 armed · Ctrl+T"
    )


def test_running_background_jobs_only_lists_running_in_this_conversation(
    tmp_path: Path, fake_jobs
) -> None:
    from gptme.tui.work import running_background_jobs

    assert running_background_jobs(tmp_path, "main") == []
    fake_jobs(1, "sleep 100")
    fake_jobs(2, "done already", running=False)
    fake_jobs(3, "other branch", branch="alt")
    assert [j.id for j in running_background_jobs(tmp_path, "main")] == [1]
    assert running_background_jobs(None, "main") == []
    assert running_background_jobs(tmp_path.parent / "other-conv", "main") == []


def test_work_sections_list_running_job(tmp_path: Path, fake_jobs) -> None:
    fake_jobs(7, "npm run   dev\n--port 3000")
    children, monitors = _build_work_sections(tmp_path, "main", children=[], watches=[])
    assert children == ""
    assert "Background jobs:" in monitors
    assert "Job #7 [running] 1m23s  npm run dev --port 3000" in monitors


def test_work_sections_drop_finished_job(tmp_path: Path, fake_jobs) -> None:
    job = fake_jobs(7, "sleep 100")
    job.is_running = lambda: False
    _, monitors = _build_work_sections(tmp_path, "main", children=[], watches=[])
    assert monitors == ""
