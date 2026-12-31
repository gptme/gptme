"""Work indicator, viewed-transcript persistence, and overview formatting."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.cells import cell_len, set_cell_size

from ..logmanager.locking import conversation_lifecycle_lock

if TYPE_CHECKING:
    from ..tools.subagent import SubagentSnapshot

# Requests: opening the transcript does not resolve them.
REQUEST_STATUSES = frozenset({"clarification_needed", "blocked_external"})
# Failures: nothing is left to resolve once the operator has seen them.
FAILURE_STATUSES = frozenset({"failure", "timeout", "budget_exceeded"})
VIEWED_FILENAME = "tui-work-viewed.json"
WorkKey = tuple[str, str, str, float, str]


def needs_attention(status: str, *, viewed: bool) -> bool:
    """True for a pending request, or a failure whose transcript is unopened."""
    return status in REQUEST_STATUSES or (status in FAILURE_STATUSES and not viewed)


def format_work_indicator(
    *, running: int = 0, armed: int = 0, attention: int = 0, jobs: int = 0
) -> str | None:
    """Footer line, or None when there is nothing that belongs there.

    Zero counts are omitted. Successful finished children are not attention.
    ``jobs`` counts running background shell jobs.
    """
    parts: list[str] = []
    if running:
        parts.append(f"{running} running")
    if jobs:
        parts.append(f"{jobs} {'job' if jobs == 1 else 'jobs'}")
    if armed:
        parts.append(f"{armed} armed")
    if attention:
        parts.append(f"{attention} attention")
    if not parts:
        return None
    return "Work: " + " · ".join(parts) + " · Ctrl+T"


def work_key(logdir: Path | None, branch: str | None, child: Any) -> WorkKey:
    return (
        str(logdir.resolve()) if logdir else "",
        branch or "main",
        child.run_id,
        child.started_at,
        child.status,
    )


def is_unviewed(
    viewed: set[WorkKey], logdir: Path | None, branch: str | None, child: Any
) -> bool:
    """Finished transcript that has not been opened in this TUI."""
    if child.status in ("running", "unknown"):
        return False
    return work_key(logdir, branch, child) not in viewed


def viewed_path(logdir: Path) -> Path:
    return logdir / VIEWED_FILENAME


def viewed_stamp(logdir: Path | None) -> tuple[int, int] | None:
    """Cheap change marker for the viewed file: another TUI wrote it when this moves."""
    if logdir is None:
        return None
    try:
        st = viewed_path(logdir).stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def load_viewed(logdir: Path | None, *, strict_io: bool = False) -> set[WorkKey]:
    if logdir is None:
        return set()
    path = viewed_path(logdir)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    except OSError:
        if strict_io:
            raise
        return set()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return set()
    if not isinstance(raw, list):
        return set()
    log = str(logdir.resolve())
    keys: set[WorkKey] = set()
    for item in raw:
        if not (isinstance(item, list) and len(item) == 4):
            continue
        branch, run_id, started_at, status = item
        if not isinstance(branch, str) or not isinstance(run_id, str):
            continue
        if not isinstance(status, str) or not isinstance(started_at, (int, float)):
            continue
        keys.add((log, branch, run_id, float(started_at), status))
    return keys


def save_viewed(logdir: Path | None, viewed: set[WorkKey]) -> bool:
    """Persist viewed keys atomically. Returns False if the write failed.

    The marker is cosmetic, so a write error must not propagate into a Textual
    action handler and tear down the TUI. Writing to a sibling temp file and
    replacing it keeps a crash or partial write from truncating the only copy.
    """
    if logdir is None:
        return True
    log = str(logdir.resolve())
    path = viewed_path(logdir)
    tmp: Path | None = None
    try:
        # Merge inside the shared cross-process gate: two TUIs can both have
        # stale in-memory sets. The gate also excludes conversation deletion.
        with conversation_lifecycle_lock(logdir):
            merged = viewed | load_viewed(logdir, strict_io=True)
            payload = [
                [branch, run_id, started_at, status]
                for stored_log, branch, run_id, started_at, status in sorted(
                    merged, key=lambda k: (k[1], k[2], k[3], k[4])
                )
                if stored_log == log
            ]
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=logdir,
                prefix=f"{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                tmp = Path(stream.name)
                stream.write(json.dumps(payload))
            os.replace(tmp, path)
    except OSError:
        return False
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink()
    return True


# ---------------------------------------------------------------------------
# Work panel: compact children + monitors overview
# ---------------------------------------------------------------------------


def _fmt_elapsed(seconds: float) -> str:
    """Format elapsed seconds as a compact string like '1m23s' or '45s'."""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def _fmt_deadline(deadline: float | None) -> str:
    """Format seconds remaining until a deadline."""
    if deadline is None:
        return "no deadline"
    remaining = deadline - time.time()
    if remaining <= 0:
        return "overdue"
    return f"{_fmt_elapsed(remaining)} left"


def running_background_jobs(logdir: Path | None, branch: str | None) -> list:
    """Running background shell jobs of this conversation and branch.

    Jobs live in this process (``shell_background``), keyed by conversation id,
    which is the logdir name. Finished jobs drop out, so a job that completes or
    is stopped disappears on the next refresh.
    """
    if logdir is None:
        return []
    try:
        from ..tools.shell_background import running_jobs

        return [
            job
            for job in running_jobs(logdir.name)
            if branch is None or job.branch == branch
        ]
    except Exception:
        return []


def _format_job_row(job: Any) -> str:
    command = " ".join(str(job.command).split())
    return (
        f"  ⏳ Job #{job.id} [running] {_fmt_elapsed(job.elapsed_time())}  "
        f"{_cut_cells(command, 80)}"
    )


def _build_work_summary(
    logdir: Path | None,
    branch: str | None,
    *,
    children: list | None = None,
    cursor: int = 0,
    unread: set[tuple[str, float, str]] | None = None,
) -> str:
    """Build a plain-text summary of children and watches for this conversation.

    Returns an empty string when there is nothing to show.
    """
    return "\n".join(
        section
        for section in _build_work_sections(
            logdir, branch, children=children, cursor=cursor, unread=unread
        )
        if section
    )


_CHILD_STATUS_ICONS = {
    "running": "⏳",
    "success": "✓",
    "failure": "✗",
    "timeout": "⏱",
    "cancelled": "✗",
    "budget_exceeded": "✗",
    "clarification_needed": "?",
    "blocked_external": "⏸",
}
# Short status labels for rows too narrow for the full ones.
_CHILD_STATUS_SHORT = {
    "running": "run",
    "success": "ok",
    "failure": "fail",
    "timeout": "timeout",
    "cancelled": "cancel",
    "budget_exceeded": "budget",
    "clarification_needed": "ask",
    "blocked_external": "blocked",
    "unknown": "?",
}
# Cells an agent id keeps before the task/progress get any room.
_CHILD_ID_MIN_CELLS = 8
# Cells an ordinary agent id keeps whole when the task still fits beside it.
_CHILD_ID_CELLS = 24
# Cells of task/progress worth shortening the status for.
_CHILD_DETAIL_MIN_CELLS = 6


def _cut_cells(text: str, max_cells: int) -> str:
    """Cut ``text`` to ``max_cells`` terminal cells, ending in an ellipsis if cut."""
    if max_cells <= 0:
        return ""
    if cell_len(text) <= max_cells:
        return text
    return set_cell_size(text, max_cells - 1).rstrip() + "…"


def _format_child_row(
    sa: SubagentSnapshot,
    *,
    selected: bool,
    unread: bool,
    width: int | None = None,
) -> str:
    """Format one child of the Work overview as a single line.

    The line leads with what must stay visible: selection, status, elapsed
    and unread, then the agent id, then the task and progress (the child's
    transcript shows those in full). The overview cuts the line at its right
    edge rather than wrapping it. With ``width`` (in terminal cells) the head
    is fitted so that cut only takes task/progress: the status shortens when
    the full one leaves no room for the id, and a long id is capped so the
    task keeps a share of the row.
    """
    status = sa.status
    icon = _CHILD_STATUS_ICONS.get(status, "·")
    elapsed = _fmt_elapsed(sa.elapsed_s)
    agent_id = " ".join(sa.agent_id.split())
    detail = " ".join(sa.prompt_preview.split())
    if sa.latest_progress:
        detail += f" — {' '.join(sa.latest_progress.split())[:160]}"
    marker = "> " if selected else "  "
    prefix = f"{marker}{icon} [{status}] {elapsed}{' · unviewed' if unread else ''}  "
    if width is None:
        return f"{prefix}{agent_id}  {detail}"

    wanted = _CHILD_ID_MIN_CELLS + (2 + _CHILD_DETAIL_MIN_CELLS if detail else 0)
    if cell_len(prefix) + wanted > width:
        short = _CHILD_STATUS_SHORT.get(status, status)
        prefix = f"{marker}{icon} [{short}] {elapsed}{' •' if unread else ''} "
    remaining = width - cell_len(prefix)
    if remaining < min(4, cell_len(agent_id)):
        # Below the label/elapsed floor, keep status and unread as icons and
        # spend the rest on identity. At tiny widths even those must give way.
        prefix = f"{marker}{icon}{'•' if unread else ''} "
        if width - cell_len(prefix) < 3:
            return _cut_cells(agent_id, width)
        return f"{prefix}{_cut_cells(agent_id, width - cell_len(prefix))}"
    # The id keeps half of what is left, or up to _CHILD_ID_CELLS while the
    # task keeps its minimum; never less than _CHILD_ID_MIN_CELLS.
    id_cells = max(
        min(_CHILD_ID_MIN_CELLS, remaining),
        remaining // 2,
        min(_CHILD_ID_CELLS, remaining - 2 - _CHILD_DETAIL_MIN_CELLS),
    )
    shown_id = _cut_cells(agent_id, id_cells)
    # Too narrow for even a glimpse of the task: the id takes the rest.
    if not detail or remaining - cell_len(shown_id) - 2 < 3:
        return f"{prefix}{_cut_cells(agent_id, remaining)}"
    return f"{prefix}{shown_id}  {detail}"


def _build_work_sections(
    logdir: Path | None,
    branch: str | None,
    *,
    children: list | None = None,
    cursor: int = 0,
    unread: set[tuple[str, float, str]] | None = None,
    width: int | None = None,
    watches: list | None = None,
    jobs: list | None = None,
) -> tuple[str, str]:
    """Build the children and monitors sections of the work summary.

    Running background shell jobs are listed after the monitors, in the
    second section. ``jobs`` is read from memory when omitted.

    They render differently: a child is one line cut at the right edge (its
    transcript has the details), a monitor wraps (nothing else shows it).
    With ``width`` (terminal cells), each child line is laid out to fit it;
    see :func:`_format_child_row`. Either section is an empty string when
    there is nothing to show. ``children`` and ``watches`` are read from disk
    when omitted; a caller on the UI loop passes both, read off-loop.
    """
    lines: list[str] = []
    now = time.time()

    # --- children ---
    if children is None:
        try:
            from ..tools.subagent import subagent_snapshots

            children = (
                subagent_snapshots(logdir, parent_branch=branch) if logdir else []
            )
        except Exception:
            children = []

    if children:
        lines.append("Children:")
        for index, sa in enumerate(children):
            lines.append(
                _format_child_row(
                    sa,
                    selected=index == cursor,
                    unread=bool(
                        unread and (sa.run_id, sa.started_at, sa.status) in unread
                    ),
                    width=width,
                )
            )

    # --- watches ---
    if watches is None:
        try:
            from ..tools.watch import watch_snapshots

            watches = watch_snapshots(logdir, branch=branch) if logdir else []
        except Exception:
            watches = []

    child_lines, lines = lines, []
    if watches:
        lines.append("Monitors:")
        for w in watches:
            state_str = w.status
            if state_str == "expired":
                icon = "⏱"
            elif state_str == "cancelled":
                icon = "✗"
            elif state_str == "fired":
                icon = "✓"
            else:
                icon = "👁"  # still armed
            age = _fmt_elapsed(now - w.created)
            deadline_str = _fmt_deadline(w.deadline)
            lines.append(
                f"  {icon} {w.id} ({w.kind})  [{state_str}] age={age} {deadline_str}"
            )
            lines.append(f"    {w.description[:80]}")

    if jobs is None:
        jobs = running_background_jobs(logdir, branch)
    if jobs:
        lines.append("Background jobs:")
        lines.extend(_format_job_row(job) for job in jobs)

    return "\n".join(child_lines), "\n".join(lines)
