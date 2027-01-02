"""Watch tool — arm event sources and get woken when they fire.

Claude Code Monitor + ScheduleWakeup parity: arm a probe/timer/stream/tmux
source, keep working, and receive one system message when it fires. Events
are delivered through the server wake path (``SessionManager``) when a
server session exists, else queued and drained at STEP_PRE.

Design: knowledge/design/2026-09-10-gptme-monitors-and-completion-events.md
"""

import atexit
import codecs
import io
import logging
import os
import queue
import re
import select
import shlex
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import cast
from uuid import uuid4

from ..guards._shell_heredoc import _blank_heredoc_bodies
from ..message import Message, WatchEventMetadata
from ..util.ask_execute import execute_with_confirmation
from ..util.workspace import current_workspace
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
    get_tool_format,
)
from .shell_validation import is_allowlisted, is_denylisted
from .tmux import _exact_target

logger = logging.getLogger(__name__)

# Storm limits (design §1.2)
_COALESCE_COUNT = 20
_COALESCE_WINDOW = 20.0
_CANCEL_COUNT = 200
_CANCEL_WINDOW = 5 * 60.0
_MAX_EVENTS = 1000
_POLL_INTERVAL = 1.0
# Bound in-flight stream lines so a firehose cannot grow the reader queue
# without limit while the consumer is applying storm guards.
_STREAM_LINE_QUEUE = 256
# Each stream event includes its loss marker within this UTF-8 byte budget.
_STREAM_LINE_BYTES = 64 * 1024
_STREAM_TRUNCATED = " [line truncated at 64 KiB]"
# `run` reports a tail; full sanitized output uses the bounded shell spool.
_RUN_TAIL_CHARS = 1000

# Union of watch option names. Production parsing is verb-specific via
# `_watch_opt_names_for`: a flag the verb does not use stays on the command
# (`watch run pytest --pattern smoke` must run pytest, not strip --pattern).
_WATCH_OPT_NAMES = frozenset({"every", "timeout", "pattern", "stable"})


def _watch_opt_names_for(verb: str) -> frozenset[str]:
    """Watch-option names consumed for this verb; others stay on the command."""
    if verb == "until":
        return frozenset({"every", "timeout"})
    if verb == "tmux":
        return frozenset({"pattern", "stable", "timeout"})
    if verb in ("run", "stream", "timer"):
        return frozenset({"timeout"})
    return _WATCH_OPT_NAMES


@dataclass
class Watch:
    """An armed event source. Fired events are batched and delivered."""

    id: str
    kind: str  # run | until | stream | timer | tmux
    description: str
    created: float
    deadline: float | None = None  # absolute; None = session-length
    events: deque[str] = field(default_factory=deque)
    event_times: deque[float] = field(default_factory=deque)
    cancel_times: deque[float] = field(default_factory=deque)  # never trimmed to 50
    delivered: int = 0
    seen: int = 0  # every recorded event, including coalesced
    cancelled: bool = False
    fired: bool = False
    logdir: Path | None = None  # routing key: conversation logdir at arm time
    proc: subprocess.Popen | None = None  # the latest command; killed on cancel
    # `proc`, and earlier `until` probes that left something running
    procs: list[subprocess.Popen] = field(default_factory=list)
    # Session workspace at arm time. Commands run here, not in the process cwd:
    # a server shares one process (and one cwd) across conversations, and the
    # until-poller re-spawns from a thread outside the session's context.
    cwd: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    branch: str = "main"  # captured when armed, not when the event fires
    # Terminal outcome distinct from a met condition: the deadline passed first.
    # `fired` is also set, so loops that stop on `fired` keep working.
    expired: bool = False

    @property
    def status(self) -> str:
        """armed | fired | expired | cancelled (read under ``self.lock``)."""
        if self.cancelled:
            return "cancelled"
        if self.expired:
            return "expired"
        return "fired" if self.fired else "armed"


@dataclass(frozen=True)
class WatchSnapshot:
    """Immutable, non-destructive view of a watch for UI rendering."""

    id: str
    kind: str
    description: str
    status: str  # armed | fired | expired | cancelled
    created: float
    deadline: float | None
    delivered: int
    branch: str


_watches: dict[str, Watch] = {}
_watches_lock = threading.Lock()
_watch_seq = 0
# Offline fallback queue: (logdir, watch_id, text, branch, event outcome,
# whether the watch keeps running after the event). Shorter records default to
# main/fired/False.
_pending_deliveries: deque[
    tuple[Path | None, str, str]
    | tuple[Path | None, str, str, str]
    | tuple[Path | None, str, str, str, str]
    | tuple[Path | None, str, str, str, str, bool]
] = deque()
_pending_lock = threading.Lock()


def _new_id() -> str:
    global _watch_seq
    with _watches_lock:
        _watch_seq += 1
        return f"w{_watch_seq}"


def _register(watch: Watch) -> None:
    with _watches_lock:
        _watches[watch.id] = watch


def _visible(watch: Watch, logdir: Path | None) -> bool:
    """True if `logdir`'s conversation may see/act on `watch`.

    Strictly per-conversation: a server process hosts many conversations and
    the global registry must not leak IDs, descriptions, or output across
    them. A `None` logdir means "no conversation context" (CLI arming without
    a manager), which sees everything.
    """
    return logdir is None or watch.logdir == logdir


def _get(watch_id: str, logdir: Path | None = None) -> Watch:
    with _watches_lock:
        watch = _watches.get(watch_id)
    if watch is None or not _visible(watch, logdir):
        # Same error whether it is unknown or another conversation's watch,
        # so the message does not confirm the ID exists elsewhere.
        raise ValueError(f"unknown watch id: {watch_id}")
    return watch


def _start(
    watch: Watch, command: str, *, stderr: int = subprocess.STDOUT, **kwargs
) -> subprocess.Popen[str] | None:
    """Start a watched command in a session of its own; None once cancelled.

    The terminal sends Ctrl-C to gptme's whole process group. Interrupting an
    answer must not end a command that was started to run in the background.

    Call it on the watch's own thread: a Ctrl-C lands on the thread that arms
    the watch, and could leave a command running that nothing knows about.
    """
    from .shell import _record_shell_pgid

    # Under the lock, so whoever cancels sees this command or prevents it.
    with watch.lock:
        if watch.cancelled:
            return None
        proc = subprocess.Popen(
            command,
            shell=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            errors="replace",
            cwd=watch.cwd,
            start_new_session=os.name == "posix",
            **kwargs,
        )
        watch.proc = proc
        watch.procs = [p for p in watch.procs if _group_left(p)] + [proc]
    _record_shell_pgid(proc.pid)
    return proc


def _signal_proc(proc: subprocess.Popen, *, force: bool = False) -> None:
    """Signal a command and, if it leads its own process group, its children.

    ``shell=True`` puts a shell in between; signalling only that one leaves the
    command itself running.
    """
    leads_group = False
    if os.name == "posix":
        try:
            leads_group = proc.poll() is not None or os.getpgid(proc.pid) == proc.pid
        except ProcessLookupError:
            leads_group = True  # It ended just now; its children keep the group.
    if leads_group:
        os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
    elif force:
        proc.kill()
    else:
        proc.terminate()


def _group_left(proc: subprocess.Popen) -> bool:
    """Whether the command, or anything in the group it led, still runs."""
    if proc.poll() is None:
        return True
    if os.name != "posix":
        return False
    try:
        os.kill(proc.pid, 0)
    except ProcessLookupError:
        pass
    except OSError:
        return False
    else:
        return False  # The command was reaped, so its PID is another process now.
    try:
        os.killpg(proc.pid, 0)
    except OSError:
        return False
    return True


def _kill_procs(procs: list[subprocess.Popen]) -> None:
    """Best-effort terminate then kill commands, so no worker outlives cancel.

    All get SIGTERM first and share one wait: one after the other, a few that
    ignore it would take longer than a closing terminal leaves gptme.
    """

    def signal_left(*, force: bool) -> None:
        for proc in left:
            try:
                _signal_proc(proc, force=force)
            except Exception:
                logger.debug("failed to kill watched process", exc_info=True)

    left = [proc for proc in procs if _group_left(proc)]
    signal_left(force=False)
    end = time.monotonic() + 2
    while left and time.monotonic() < end:
        time.sleep(0.02)
        left = [proc for proc in left if _group_left(proc)]
    signal_left(force=True)
    end = time.monotonic() + 2
    for proc in left:
        try:
            proc.wait(timeout=max(0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is not None:
        _kill_procs([proc])


def _mark_cancelled(watch: Watch) -> list[subprocess.Popen]:
    """Let no further command start; returns those that may still run."""
    with watch.lock:
        watch.cancelled = True
        watch.cancel_event.set()
        return list(watch.procs)


def _cancel(watch: Watch) -> None:
    """Cancel a watch and stop everything its commands left running."""
    _kill_procs(_mark_cancelled(watch))


def _stop_watches() -> None:
    """Stop what the watches started, as gptme does with background shell jobs."""
    with _watches_lock:
        watches = list(_watches.values())
    _kill_procs([proc for w in watches for proc in _mark_cancelled(w)])


atexit.register(_stop_watches)


def _close_stdout(proc: subprocess.Popen | None) -> None:
    """Close the child's stdout pipe.

    Call this only after any reader thread has stopped: ``TextIOWrapper.close()``
    deadlocks against a concurrent ``read()``. Closing still matters when a
    grandchild inherited the write end — otherwise the fd leaks.
    """
    if proc is None or proc.stdout is None:
        return
    try:
        proc.stdout.close()
    except Exception:
        pass


def _record_event(watch: Watch, text: str, final: bool = False) -> bool:
    """Record an event and apply storm guards.

    Returns True if the event should be delivered, False if the watch is or gets
    cancelled. A burst only shortens the log that ``watch wait`` shows. The
    watch's ``final`` event always passes: nothing follows it that a guard could
    stop.
    """
    now = time.time()
    with watch.lock:
        if watch.cancelled:
            return False
        watch.event_times.append(now)
        watch.cancel_times.append(now)
        watch.events.append(text)
        watch.seen += 1
        while len(watch.events) > 50:
            watch.events.popleft()
            watch.event_times.popleft()
        # Trim cancel window bookkeeping
        while watch.cancel_times and now - watch.cancel_times[0] > _CANCEL_WINDOW:
            watch.cancel_times.popleft()
        if final:
            return True
        # Auto-cancel: runaway source. `seen` is lifetime total (design
        # ">1000 total"); `delivered` only counts events that actually fire.
        recent_cancel = len(watch.cancel_times)
        if recent_cancel > _CANCEL_COUNT or watch.seen > _MAX_EVENTS:
            watch.cancelled = True
            watch.cancel_event.set()
            logger.warning("watch %s auto-cancelled by storm guard", watch.id)
            return False
        # Coalesce: too many events inside the window collapse to one in the log
        recent_window = sum(1 for t in watch.event_times if now - t <= _COALESCE_WINDOW)
        if recent_window > _COALESCE_COUNT:
            # Replace the window's earlier events with a summary marker
            first = watch.events[-recent_window].splitlines()[0][:200]
            watch.events.clear()
            # Reset the window too, not just the pending log: otherwise the
            # burst's timestamps keep `recent_window` above the threshold for
            # the whole coalesce window, so a trickle after a burst keeps
            # coalescing (and `event_times` never trims, since `events` stays
            # small). Clearing keeps both deques in sync.
            watch.event_times.clear()
            watch.events.append(
                f"[{_COALESCE_COUNT}+ events in {_COALESCE_WINDOW:.0f}s "
                f"coalesced; first was: {first}]"
            )
            # This event stays in the log, so it is the first of the next window.
            watch.events.append(text)
            watch.event_times.append(now)
        return True


def watch_snapshots(logdir: Path, *, branch: str | None = None) -> list[WatchSnapshot]:
    """Return snapshots of the watches armed by one conversation.

    Owner-scoped, unlike ``_visible``: ``logdir`` is required, so a UI can
    never render another conversation's watches or stale global entries.
    ``branch`` optionally narrows to watches armed on that branch. Reading
    does not drain the delivery queue or change any watch.
    """
    with _watches_lock:
        owned = [w for w in _watches.values() if w.logdir == logdir]
    snapshots = []
    for w in owned:
        with w.lock:
            if branch is not None and w.branch != branch:
                continue
            snapshots.append(
                WatchSnapshot(
                    id=w.id,
                    kind=w.kind,
                    description=w.description,
                    status=w.status,
                    created=w.created,
                    deadline=w.deadline,
                    delivered=w.delivered,
                    branch=w.branch,
                )
            )
    return sorted(snapshots, key=lambda snap: snap.created)


def format_watch_event(watch_id: str, text: str, status: str = "fired") -> str:
    """Render the event's captured outcome, never the watch's later state."""
    return f"Watch {watch_id} {status}: {text}"


def _screened_event_text(text: str) -> str:
    """Return event text with the injection-screening warning attached, if any.

    The screening hook only sees tool results (TOOL_EXECUTE_POST); watch
    output is delivered later as a system message (server wake, or the
    STEP_PRE queue drained between turns), so it is screened at delivery
    time instead, exactly the way the tool hook would have flagged it.
    """
    from ..hooks.injection_screening import screen_untrusted_text

    if warning := screen_untrusted_text("watch", "watch output", text):
        return f"{text}\n{warning}"
    return text


def _deliver(watch: Watch, text: str, *, status: str = "fired") -> None:
    """Deliver a fired event: server wake if possible, else STEP_PRE queue."""
    # The model sees this text as a system message outside any tool call,
    # so screen it here once; the warning then rides the wake message and
    # the queued record through every downstream delivery path.
    screened = _screened_event_text(text)
    conversation_id = watch.logdir.name if watch.logdir else None
    if conversation_id:
        try:
            from ..server.api_v2_common import WatchEvent
            from ..server.session_models import SessionManager

            SessionManager.add_event(
                conversation_id,
                WatchEvent(
                    type="watch_event",
                    kind=watch.kind,
                    status=status,
                    ref=watch.id,
                    message=text,
                ),
            )
            woke = SessionManager.request_watch_wake(
                conversation_id,
                Message(
                    "system", f"Watch {watch.id} ({watch.kind}) {status}: {screened}"
                ),
                branch=watch.branch,
            )
            if woke:
                return
            # Conversation is busy (generating/tool-active); the event is
            # re-attempted at step completion by retry_deferred_watch_wakes,
            # and drained at STEP_PRE as a fallback.
        except Exception:
            logger.debug("server delivery failed for %s", watch.id, exc_info=True)
    with _pending_lock:
        _pending_deliveries.append(
            # `fired` is set before the event that ends a watch is delivered
            (watch.logdir, watch.id, screened, watch.branch, status, not watch.fired)
        )
    from ..util.notification_ready import signal

    signal(watch.logdir)


def take_queued_watch_events(
    logdir: Path | None, *, branch: str | None = None
) -> list[tuple[str, str, str]]:
    """Pop (watch_id, text, outcome) for a consumer owning its branch."""
    return [
        (watch_id, text, status)
        for watch_id, text, _, status in take_queued_watch_events_with_branches(
            logdir, branch=branch
        )
    ]


def take_queued_watch_events_with_branches(
    logdir: Path | None, *, branch: str | None = None
) -> list[tuple[str, str, str, str]]:
    """Pop (watch_id, text, branch, outcome) for consumers of any branch."""
    return [record[:4] for record in take_queued_watch_records(logdir, branch=branch)]


def take_queued_watch_messages(
    logdir: Path | None, *, branch: str | None = None
) -> list[Message]:
    """Pop one delivery batch as system messages, one per event, in order.

    Adjacent events of a still-running stream share a ``burst`` in their
    metadata, so a UI can show them as one row. Outcomes that end a watch
    (expiry, errors, exits) never join one: they must stay visible.
    """
    messages: list[Message] = []
    for (watch_id, status, ongoing), group in groupby(
        take_queued_watch_records(logdir, branch=branch),
        key=lambda r: (r[0], r[3], r[4]),
    ):
        texts = [record[1] for record in group]
        burst = uuid4().hex if ongoing and len(texts) > 1 else None
        for text in texts:
            event: WatchEventMetadata = {"watch_id": watch_id, "status": status}
            if burst:
                event["burst"] = burst
            messages.append(
                Message(
                    "system",
                    format_watch_event(watch_id, text, status),
                    metadata={"watch_event": event},
                )
            )
    return messages


def take_queued_watch_records(
    logdir: Path | None, *, branch: str | None = None
) -> list[tuple[str, str, str, str, bool]]:
    """Pop (watch_id, text, branch, outcome, ongoing) records in queue order.

    ``requeue_watch_event`` takes the same fields, for lossless server retries.
    """
    returned: list[tuple[str, str, str, str, bool]] = []
    with _pending_lock:
        retained = type(_pending_deliveries)()
        for item in _pending_deliveries:
            item_logdir, watch_id, text, *rest = item
            origin = str(rest[0]) if rest else "main"
            if (logdir is None or item_logdir == logdir) and (
                branch is None or origin == branch
            ):
                status = str(rest[1]) if len(rest) > 1 else "fired"
                ongoing = bool(rest[2]) if len(rest) > 2 else False
                returned.append((watch_id, text, origin, status, ongoing))
            else:
                retained.append(item)
        _pending_deliveries.clear()
        _pending_deliveries.extend(retained)
    return returned


def requeue_watch_event(
    logdir: Path | None,
    watch_id: str,
    text: str,
    *,
    branch: str = "main",
    status: str = "fired",
    ongoing: bool = False,
) -> None:
    """Put an event back at the head of the offline queue after a failed retry."""
    with _pending_lock:
        _pending_deliveries.appendleft(
            (logdir, watch_id, text, branch, status, ongoing)
        )


def _fire(watch: Watch, text: str, once: bool = True) -> None:
    """Mark a watch fired (for `once` sources) and deliver."""
    with watch.lock:
        if watch.cancelled or (once and watch.fired):
            return
        watch.fired = watch.fired or once
    if not _record_event(watch, text, final=once):
        return
    watch.delivered += 1
    _deliver(watch, text)


def _expire(watch: Watch, text: str) -> None:
    """Deliver the deadline outcome as an explicit expiry, not a met condition."""
    with watch.lock:
        if watch.cancelled or watch.fired:
            return
        watch.fired = True
        watch.expired = True
    if not _record_event(watch, text, final=True):
        return
    watch.delivered += 1
    _deliver(watch, text, status="expired")


# --- sources ---------------------------------------------------------------


def _poll_until(watch: Watch, command: str, every: float) -> None:
    """Poll a shell command until it exits 0; fire once.

    ``every`` is the sleep between failed attempts, not a cap on the
    command. A slow probe (``gh pr checks`` taking longer than ``every``)
    must be allowed to finish. A hung probe is stopped only when the watch
    deadline hits or the watch is cancelled.
    """
    while not watch.cancelled and not watch.fired:
        if watch.deadline is not None and time.time() > watch.deadline:
            _expire(watch, f"expired without condition met ({watch.description})")
            return
        proc = _start(watch, command)
        if proc is None:
            return
        # Retain only the displayed prefix, but drain the pipe continuously so
        # verbose probes cannot block on stdout or accumulate in communicate().
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        poller = select.poll()
        poller.register(fd, select.POLLIN | select.POLLHUP)
        decoder = io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder(cast(io.TextIOWrapper, proc.stdout).encoding)(
                errors="replace"
            ),
            translate=True,
        )
        stdout = ""
        seen_chars = 0
        stripped_end = 0
        eof = False
        try:
            while True:
                if watch.cancelled:
                    _kill_proc(proc)
                    return
                if watch.deadline is not None and time.time() > watch.deadline:
                    _kill_proc(proc)
                    _expire(
                        watch, f"expired without condition met ({watch.description})"
                    )
                    return
                if eof:
                    try:
                        proc.wait(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if not poller.poll(200):
                    continue
                piece = os.read(fd, 4096)
                text = decoder.decode(piece, final=not piece)
                if not stdout:
                    text = text.lstrip()
                # Track where the full stream's stripped text ends, without
                # retaining it: spaces at the prefix boundary may be internal.
                if text.rstrip():
                    stripped_end = min(500, seen_chars + len(text.rstrip()))
                seen_chars = min(500, seen_chars + len(text))
                stdout += text[: max(0, 500 - len(stdout))]
                eof = not piece
        finally:
            _close_stdout(proc)
        if proc.returncode == 0:
            out = stdout[:stripped_end] or command
            _fire(watch, f"condition met: {out[:500]}")
            return
        delay = every
        if watch.deadline is not None:
            delay = min(delay, max(0.0, watch.deadline - time.time()))
        if delay:
            watch.cancel_event.wait(timeout=delay)


class _StreamLines:
    """Bound line carry before queueing; discard overflow until the next newline."""

    def __init__(self) -> None:
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.buffer = bytearray()
        self.discarding = False

    def feed(self, piece: bytes, *, final: bool = False) -> Generator[str, None, None]:
        text = self.decoder.decode(piece, final=final)
        parts = text.split("\n")
        for i, part in enumerate(parts):
            if not self.discarding:
                encoded = part.encode("utf-8")
                remaining = _STREAM_LINE_BYTES - len(self.buffer)
                # Slice before extending: even an unterminated line never
                # grows the carry beyond the event budget.
                self.buffer.extend(encoded[:remaining])
                if len(encoded) > remaining:
                    budget = _STREAM_LINE_BYTES - len(_STREAM_TRUNCATED.encode("utf-8"))
                    yield (
                        self.buffer[:budget].decode("utf-8", errors="ignore")
                        + _STREAM_TRUNCATED
                    )
                    self.buffer.clear()
                    self.discarding = True
            if i < len(parts) - 1:
                if not self.discarding:
                    yield self.buffer.decode("utf-8")
                self.buffer.clear()
                self.discarding = False
        if final and self.buffer:
            yield self.buffer.decode("utf-8")
            self.buffer.clear()


def _poll_stream(watch: Watch, proc: subprocess.Popen[str]) -> None:
    """Each stdout line is an event; process exit ends the watch.

    The reader uses ``select`` + ``os.read`` (same as ``_poll_run``) so a
    grandchild that inherited the pipe cannot pin us on blocking
    ``readline``. Parent exit ends the stream even if EOF never arrives.
    The queue is bounded: if the consumer cannot keep up, the watch
    auto-cancels instead of buffering an unbounded firehose. Each line is
    bounded to 64 KiB of UTF-8 including a visible truncation marker; excess
    bytes are discarded until newline without growing the reader carry.
    """
    assert proc.stdout is not None
    stdout = proc.stdout
    lines: queue.Queue[str | None] = queue.Queue(maxsize=_STREAM_LINE_QUEUE)
    # Consumer-done signal, distinct from `watch.cancelled`: the deadline path
    # stops the reader (so its sentinel loop cannot spin on a queue the
    # consumer will never drain) but must NOT mark the watch cancelled, or
    # `_fire` below would drop the expiration wake.
    stop = threading.Event()
    reader_done = threading.Event()

    def _reader() -> None:
        bounded = _StreamLines()
        try:
            fd = stdout.fileno()
            while not stop.is_set() and not watch.cancelled:
                ready, _, _ = select.select([fd], [], [], 0.2)
                if stop.is_set() or watch.cancelled:
                    break
                if not ready:
                    # Parent exited: remaining buf is the last partial line.
                    # A grandchild may still hold the pipe, so EOF never comes.
                    if proc.poll() is not None:
                        break
                    continue
                piece = os.read(fd, 4096)
                if not piece:
                    break
                for line in bounded.feed(piece):
                    try:
                        lines.put(line, timeout=0.5)
                    except queue.Full:
                        with watch.lock:
                            watch.cancelled = True
                            watch.cancel_event.set()
                        logger.warning(
                            "watch %s stream queue full; auto-cancelled", watch.id
                        )
                        return
            if not stop.is_set() and not watch.cancelled:
                for line in bounded.feed(b"", final=True):
                    try:
                        lines.put(line, timeout=0.5)
                    except queue.Full:
                        with watch.lock:
                            watch.cancelled = True
                            watch.cancel_event.set()
                        logger.warning(
                            "watch %s stream queue full; auto-cancelled", watch.id
                        )
                        return
        except Exception:
            logger.debug("watch %s stream reader failed", watch.id, exc_info=True)
        finally:
            # The end-of-stream sentinel must reach the consumer or the watch
            # hangs on lines.get() forever. Retry while the queue is full; the
            # consumer drains steadily, and if it stopped (deadline) or
            # cancelled the watch (queue overflow), exit without the sentinel.
            while not stop.is_set() and not watch.cancelled:
                try:
                    lines.put(None, timeout=0.5)
                    break
                except queue.Full:
                    pass
            reader_done.set()

    def _stop_reader() -> None:
        stop.set()
        reader_done.wait(timeout=2)
        _close_stdout(proc)

    threading.Thread(target=_reader, daemon=True).start()
    while True:
        if watch.cancelled:
            _kill_proc(proc)
            _stop_reader()
            return
        if watch.deadline is not None and time.time() > watch.deadline:
            # Signal the reader that this consumer is done, then deliver the
            # expiration wake while the watch is still live.
            _kill_proc(proc)
            _stop_reader()
            _expire(watch, f"expired without event ({watch.description})")
            return
        parent_dead = proc.poll() is not None
        try:
            line = lines.get(timeout=0.5)
        except queue.Empty:
            if parent_dead:
                # Parent exited; a grandchild may still hold the write end,
                # so EOF never arrives. End the stream after a quiet interval.
                _stop_reader()
                _fire(watch, f"stream ended (rc={proc.poll()})")
                return
            continue
        if line is None:
            break
        line = line.rstrip("\r")
        if line:
            _fire(watch, line, once=False)
    if watch.cancelled:
        _kill_proc(proc)
        _stop_reader()
        return
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        _kill_proc(proc)
    _stop_reader()
    _fire(watch, f"stream ended (rc={proc.returncode})")


def _poll_run(watch: Watch, proc: subprocess.Popen[str]) -> None:
    """Drain a run into the shell's bounded sanitized spool before previewing."""
    from .shell_background import (
        BackgroundJob,
        _omit_evicted_line,
        _sanitize_job_output,
    )

    assert proc.stdout is not None
    stdout = proc.stdout
    capture = BackgroundJob(
        id=0,
        command=watch.description,
        process=proc,
        start_time=watch.created,
        conversation_id=watch.logdir.name if watch.logdir else None,
        log_dir=watch.logdir,
        capture_id=f"watch-{uuid4().hex}",
    )
    capture._capture_origin = "watch-run"
    capture._open_spools(adopted=True)
    read_error: str | None = None
    reader_done = threading.Event()
    # Stop the reader *before* closing stdout: close() vs read() deadlocks
    # on TextIOWrapper. select() timeout lets the reader notice this.
    stop = threading.Event()

    def _reader() -> None:
        nonlocal read_error
        try:
            fd = stdout.fileno()
            while not stop.is_set() and not watch.cancelled:
                ready, _, _ = select.select([fd], [], [], 0.2)
                if stop.is_set() or watch.cancelled:
                    return
                if not ready:
                    continue
                piece = os.read(fd, 4096)
                if not piece and (
                    stop.is_set()
                    or watch.cancelled
                    or "deadline" in capture._partial_reasons
                ):
                    # Killing a source can produce EOF on an unfinished secret.
                    # Keep that line pending rather than flushing it as complete.
                    return
                # Shared capture preserves split UTF-8, sanitizes full lines and
                # continues draining after quota/queue/write failures.
                capture._append_output(fd, fd, piece, final=not piece)
                if not piece:
                    return
        except Exception as exc:
            read_error = str(exc)
            logger.debug("watch %s run reader failed", watch.id, exc_info=True)
        finally:
            # Only EOF closes an incomplete line. Cancellation/drain cutoffs
            # leave it pending in the partial receipt, never publish a possibly
            # unfinished secret as though the source had completed it.
            reader_done.set()

    context = copy_context()
    reader = threading.Thread(target=context.run, args=(_reader,), daemon=True)
    reader.start()
    exited_at: float | None = None
    outcome: str | None = None
    expired = False
    try:
        while True:
            if watch.cancelled:
                capture._note_partial("cancelled")
                _kill_proc(proc)
                return
            if read_error:
                capture._note_partial("reader_error")
                _kill_proc(proc)
                outcome = f"watch errored: {read_error}"
                break
            if proc.poll() is not None:
                # EOF can precede child exit; an inherited write handle can
                # also outlive it. Bound draining only *after* the child exits.
                if exited_at is None:
                    exited_at = time.monotonic()
                if reader_done.is_set():
                    break
                if time.monotonic() - exited_at >= 2:
                    capture._note_partial("post_exit_drain")
                    break
            elif watch.deadline is not None and time.time() > watch.deadline:
                # Completion wins over a deadline crossed between polls. The
                # deadline governs child work, not the bounded post-exit drain.
                capture._note_partial("deadline")
                _kill_proc(proc)
                outcome = f"expired without exit ({watch.description})"
                expired = True
                break
            # Unlike reader_done.wait(), this does not spin after early EOF.
            watch.cancel_event.wait(timeout=0.2)
    finally:
        stop.set()
        reader.join(timeout=2)
        _close_stdout(proc)
        capture._capture_finished.set()
        capture._finalize_spools()
    out, err = _omit_evicted_line(capture, *capture.get_output())
    out, _, _ = _sanitize_job_output(out, err, complete=not capture._capture_partial)
    preview = out[-_RUN_TAIL_CHARS:]
    omitted = capture._stdout_buffer_start > 0 or len(out) > _RUN_TAIL_CHARS
    if omitted or outcome is not None or capture._capture_partial:
        if capture.log_path is not None:
            label = (
                "Partial output (capture omitted data)"
                if capture._capture_partial
                else "Full output"
            )
            preview += f"\n{label}: `{capture.log_path}`"
            if capture.receipt_path is not None:
                preview += f"\nCapture receipt: `{capture.receipt_path}`"
        else:
            preview += "\n[Output omitted from preview; full output not retained.]"
    text = f"{outcome or f'process exited rc={proc.returncode}'} {preview}".strip()
    if expired:
        _expire(watch, text)
    else:
        _fire(watch, text)


def _poll_timer(watch: Watch, seconds: float) -> None:
    end = time.time() + seconds
    while not watch.cancelled:
        now = time.time()
        if (
            watch.deadline is not None
            and watch.deadline <= end
            and now >= watch.deadline
        ):
            _expire(watch, f"expired before timer elapsed ({watch.description})")
            return
        if now >= end:
            _fire(watch, f"timer elapsed ({watch.description})")
            return
        boundary = min(end, watch.deadline) if watch.deadline is not None else end
        watch.cancel_event.wait(timeout=min(_POLL_INTERVAL, boundary - now))


def _poll_tmux(
    watch: Watch, session: str, pattern: re.Pattern[str] | None, stable: float
) -> None:
    """Fire when pane output matches pattern or has been stable for `stable` s."""
    last = None
    last_change = time.time()
    while not watch.cancelled and not watch.fired:
        if watch.deadline is not None and time.time() > watch.deadline:
            _expire(watch, "expired without match")
            return
        try:
            proc = subprocess.run(
                ["tmux", "capture-pane", "-p", "-t", _exact_target(session)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            out = proc.stdout
        except Exception as exc:
            _fire(watch, f"tmux capture failed: {exc}")
            return
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip()[:300]
            _fire(
                watch,
                f"tmux capture failed: exit {proc.returncode}"
                + (f": {detail}" if detail else ""),
            )
            return
        if pattern is not None and pattern.search(out):
            line = next(
                (ln for ln in out.splitlines() if pattern.search(ln)), ""
            ).strip()
            _fire(watch, f"pattern matched: {line[:300]}")
            return
        if out != last:
            last = out
            last_change = time.time()
        elif stable > 0 and time.time() - last_change >= stable:
            _fire(watch, f"pane output stable for {stable:.0f}s")
            return
        watch.cancel_event.wait(timeout=0.5)


def _start_and_poll(
    watch: Watch,
    started: "Future[None]",
    poll: Callable[[Watch, subprocess.Popen[str]], None],
    command: str,
    **kwargs,
) -> None:
    """Start the command of a `run` or `stream`, say how that went, and follow it."""
    try:
        proc = _start(watch, command, **kwargs)
    except BaseException as exc:
        started.set_exception(exc)
        return
    started.set_result(None)
    if proc is not None:
        poll(watch, proc)


def _spawn(
    watch: Watch, target, *args, started: "Future[None] | None" = None, **kwargs
) -> "Message":
    """Arm a watch on a thread of its own.

    With ``started``, wait until the command runs. If it can't start, raise the
    error here and forget the watch, instead of calling it armed.
    """
    context = copy_context()
    if started is not None:
        args = (started, *args)
    t = threading.Thread(
        target=context.run,
        args=(_watch_thread, watch, target, *args),
        kwargs=kwargs,
        daemon=True,
    )
    watch.thread = t
    try:
        _register(watch)
        t.start()
        if started is not None:
            started.result()
    except BaseException as exc:  # also Ctrl-C: leave nothing half started
        _cancel(watch)
        if isinstance(exc, Exception):
            with _watches_lock:
                _watches.pop(watch.id, None)
        raise
    return Message(
        "system",
        (
            f"Armed watch {watch.id} ({watch.kind}): {watch.description}. "
            "You will receive one system message when it fires; keep working "
            "in the meantime (no polling, no sleep). `watch list` to inspect."
        ),
    )


def _watch_thread(watch: Watch, target, *args, **kwargs) -> None:
    try:
        target(watch, *args, **kwargs)
    except Exception as exc:
        if not watch.cancelled:
            try:
                _fire(watch, f"watch errored: {exc}")
            except Exception:
                logger.exception("watch %s delivery failed", watch.id)


# --- delivery hook ---------------------------------------------------------


def _watch_drain_hook(manager, **kwargs) -> "Generator[Message, None, None]":
    """STEP_PRE: drain offline-delivered watch events as system messages.

    Only drains records routed to this manager's logdir, mirroring the
    subagent completion queue's per-conversation scoping.
    """

    manager_logdir = getattr(manager, "logdir", None)
    yield from take_queued_watch_messages(
        manager_logdir, branch=kwargs.get("notification_branch")
    )


# --- duration parsing ------------------------------------------------------


def _parse_duration(text: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m|h)?", text.strip())
    if not m:
        raise ValueError(f"invalid duration: {text!r} (use e.g. 30s, 5m)")
    value = float(m.group(1))
    return value * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}.get(m.group(2) or "s", 1)


def _is_watch_timeout_value(val: str) -> bool:
    """True when ``--timeout`` is a watch duration, not a command flag.

    Watch ``--timeout`` requires an explicit unit (``30s``, ``5m``) so a
    command like ``pytest --timeout 30`` keeps its own flag. Positional
    durations (``watch timer 30``, ``watch wait id 5``) still accept a
    bare number via ``_parse_duration``.
    """
    return bool(re.fullmatch(r"\d+(?:\.\d+)?(?:ms|s|m|h)", val.strip()))


def _parse_opts(
    tokens: list[str], names: frozenset[str] | None = None
) -> tuple[dict[str, str], list[str]]:
    """Split watch options from the command being watched.

    Only ``names`` (default: all watch option names) are consumed; any other
    ``--flag`` stays with the command. Callers pass a verb-specific set so
    ``watch run pytest --pattern smoke`` does not strip pytest's flag.
    ``--timeout`` is consumed only when the value has a unit, so
    ``watch run pytest --timeout 30`` keeps pytest's flag while
    ``--timeout 30s`` still sets the watch deadline.
    """
    allowed = _WATCH_OPT_NAMES if names is None else names
    opts: dict[str, str] = {}
    rest: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            name = tok[2:]
            if "=" in name:
                key, val = name.split("=", 1)
                if key in allowed and (
                    key != "timeout" or _is_watch_timeout_value(val)
                ):
                    opts[key] = val
                    i += 1
                    continue
            elif (
                name in allowed
                and i + 1 < len(tokens)
                and not tokens[i + 1].startswith("--")
            ):
                val = tokens[i + 1]
                if name != "timeout" or _is_watch_timeout_value(val):
                    opts[name] = val
                    i += 2
                    continue
        rest.append(tok)
        i += 1
    return opts, rest


_UNQUOTED_OPERATOR_CHARS = frozenset("|&;><(){}")


def _reject_unquoted_operators(raw: str) -> None:
    """Reject shell operators that are not inside quotes.

    The check runs on the raw text, not on ``shlex.split`` output: splitting
    strips quotes, so a legitimate quoted argument like ``grep '|' file``
    must not be rejected, while an unquoted ``>`` in the raw text still is
    (after splitting, ``shlex.join`` would quote it as a literal argument and
    the watch would report a result for a different command than requested).

    Command substitution also runs inside double quotes, so it is refused there
    too: the approval and the allowlist are about a single command.
    """
    quote = ""
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and quote != "'":
            # Escaped operator (``echo \|``) is a literal, same as quoting.
            i += 2
            continue
        if quote != "'" and (ch == "`" or raw.startswith("$(", i)):
            raise ValueError(
                "watch commands do not support shell operators such as command "
                "substitution (`...` or $(...)); put it in single quotes if it is "
                "meant literally, or wrap the command in a script"
            )
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in _UNQUOTED_OPERATOR_CHARS:
            raise ValueError(
                "watch commands do not support unquoted shell operators "
                "(pipes, redirections); watch a single command, or wrap the "
                "pipeline in a script"
            )
        i += 1


class _Word(str):
    """A word of the watch text without its quotes, and how to pass it on."""

    source: str  # as written, quotes and escapes included


def _split_words(text: str) -> list[str]:
    """``shlex.split`` whose words remember how they were written."""
    tokens = shlex.split(text)  # raises on an unclosed quote
    # The added newline ends the last word like the others: a word's source is
    # then all the lexer read for it, without that one closing whitespace.
    stream = io.StringIO(text + "\n")
    lexer = shlex.shlex(stream, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    words: list[str] = []
    for token in tokens:
        start = stream.tell()
        lexer.get_token()
        word = _Word(token)
        word.source = text[start : stream.tell() - 1].lstrip(lexer.whitespace)
        words.append(word)
    return words


def _shell_acts_on(source: str) -> bool:
    """Whether the shell expands this word: ``~``, ``$HOME``, ``*.log``; or ``!``."""
    if source == "!" or source.startswith("~"):
        return True
    quote = ""
    i = 0
    while i < len(source):
        ch = source[i]
        if ch == "\\" and quote != "'":
            if quote and source[i + 1 : i + 2] in ("$", "`"):
                return True  # the shell drops this backslash, shlex keeps it
            i += 2
            continue
        if ch == "$" and quote != "'":
            return True
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in "*?[":
            return True
        i += 1
    return False


def _join_command(positional: list[str]) -> str:
    """Join command words into the command string run by the worker.

    A word that the shell expands stays as written. Every other word is quoted
    anew, so the checks and the approval read it in its plain form.
    """
    return " ".join(
        word.source
        if isinstance(word, _Word) and _shell_acts_on(word.source)
        else shlex.quote(word)
        for word in positional
    )


@lru_cache(maxsize=1)
def _launch_tracer() -> str | None:
    """Path of ``gptme-sessions`` if its ``launch`` supports ``--only-agents``, else None.

    Asked once per process: an older or missing install leaves watched commands
    exactly as they were.
    """
    exe = shutil.which("gptme-sessions")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (
        str(Path(exe).absolute())
        if out.returncode == 0 and "--only-agents" in out.stdout
        else None
    )


# The wrapper stops its child with SIGTERM, then SIGKILL after this many seconds.
# ``_kill_proc`` kills the wrapper itself 2 s after SIGTERM; a longer grace would
# leave a SIGTERM-ignoring agent running without its wrapper.
_TRACE_KILL_GRACE_S = "1"

# Keep shell builtins/keywords in command position even if PATH also has a binary
# with that name (e.g. dash's echo and /usr/bin/echo disagree about backslashes).
# Include common /bin/sh extensions too; an explicit /bin/echo remains wrappable.
_SHELL_COMMANDS = frozenset(
    "! : . [ [[ ]] alias bg bind break builtin caller case cd command compgen "
    "complete compopt continue coproc declare dirs disown do done echo elif else "
    "enable esac eval exec exit export false fc fg fi for function getopts hash "
    "help history if in jobs kill let local logout mapfile popd printf pushd pwd "
    "read readarray readonly return select set shift shopt source suspend test "
    "then time times trap true type typeset ulimit umask unalias unset until wait "
    "while { }".split()
)


def _starts_an_external_program(command: str, cwd: Path | None = None) -> bool:
    """True if the command's first word is a program the wrapper can exec.

    The wrapper receives the command as arguments, so a leading ``FOO=1``, ``!``
    or a builtin (``export``, ``source``) would stop meaning what the shell gave
    it. Those commands run untraced.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if not words or words[0] in _SHELL_COMMANDS:
        return False
    directory = cwd or current_workspace()
    # Match Popen's cwd for both ./program and relative/empty PATH entries.
    program = str(directory / words[0]) if os.path.dirname(words[0]) else words[0]
    search_path = os.pathsep.join(str(directory / part) for part in os.get_exec_path())
    return shutil.which(program, path=search_path) is not None


def _traced_command(command: str, logdir: Path | None, cwd: Path | None = None) -> str:
    """Prefix *command* so a launched agent (``claude``, ``codex``, ``ssh host claude``...)
    is recorded in the gptme-sessions launch ledger under this conversation.

    ``--only-agents`` makes the wrapper run any other command untouched and write
    nothing, and it never records the command or its arguments. The watch's own
    description and the safety checks keep the plain command.
    """
    exe = _launch_tracer()
    if exe is None or not _starts_an_external_program(command, cwd):
        return command
    caller = ["--caller-harness", "gptme"]
    if logdir is not None:
        caller += ["--caller-session-id", logdir.name]
    # `exec`: dash keeps `sh -c CMD` alive as the parent, so `_kill_proc` would signal
    # the shell and orphan the wrapper. `env` rather than a `VAR=x` prefix keeps the
    # string a plain command that `exec` can take.
    # This needs a single command: after `exec`, the `b` of `a && b` would never run.
    # `_watch` guarantees that with `_reject_unquoted_operators` before it gets here.
    # The shell still expands quotes, globs and variables in the text after the prefix.
    prefix = shlex.join(
        [
            "exec",
            "env",
            f"GPTME_SESSIONS_LAUNCH_GRACE_S={_TRACE_KILL_GRACE_S}",
            exe,
            "launch",
            "--only-agents",
            *caller,
            "--",
        ]
    )
    return f"{prefix} {command}"


def _require_safe_command(command: str) -> None:
    """Reject commands the shell tool would deny, before arming a worker."""
    denied, reason, matched = is_denylisted(command, current_workspace())
    if denied:
        raise ValueError(f"Command denied: `{matched}`\n\n{reason}")


def _command_from_watch_content(content: str) -> str | None:
    """Return the inner shell command for ``run``/``until``/``stream``, else None."""
    try:
        tokens = _split_words(content or "")
    except ValueError:
        return None
    if not tokens or tokens[0] not in ("run", "until", "stream"):
        return None
    _, positional = _parse_opts(tokens[1:], _watch_opt_names_for(tokens[0]))
    try:
        _reject_unquoted_operators(content or "")
        command = _join_command(positional)
    except ValueError:
        # Falls through to the normal confirmation path; `_watch` raises the
        # operator error to the user there.
        return None
    return command or None


def watch_allowlist_hook(
    tool_use,
    preview: str | None = None,
    workspace: Path | None = None,
):
    """Auto-approve allowlisted ``run``/``until``/``stream`` commands.

    Same allowlist as the shell tool, applied to the inner command (not the
    watch verb). Non-command verbs fall through; they never reach confirmation.
    """
    from ..hooks.confirm import ConfirmationResult

    if getattr(tool_use, "tool", None) != "watch":
        return None
    content = (preview or getattr(tool_use, "content", None) or "").strip()
    command = _command_from_watch_content(content)
    if command is None:
        return None
    # Resolve relative sensitive-path rules against the watched child's actual
    # working directory (the session workspace, see ``Watch.cwd``), not the
    # conversation logdir — the two can differ, and a logdir-relative check
    # could auto-approve a relative path the command does not actually resolve
    # against.
    if is_allowlisted(command, cwd=current_workspace()):
        logger.debug("Watch command allowlisted, auto-confirming: %s", command[:50])
        return ConfirmationResult.confirm()
    return None


# Shortest sleep treated as a poll: shorter sleeps are settle delays, not waits.
_SLEEP_POLL_MIN_SECONDS = 5.0
_SLEEP_RE = re.compile(r"^sleep\s+(\d+(?:\.\d+)?)([smhd]?)$")
# Shell keywords that are loop/condition scaffolding, not the polled check.
_CHAIN_FILLER = {"do", "done", "then", "fi", "else", "true", ":", "{", "}"}


def _split_shell_commands(command: str) -> list[str]:
    """Split a shell command on operators outside quoted strings.

    Handles ``&&``, ``||``, ``;``, and newlines without treating quoted
    semicolons (e.g. inside ``echo "a; b"``) as separators. A leading
    ``do`` / ``then`` keyword is stripped from each segment (quote-safe);
    splitting on those words mid-segment is avoided to protect quoted args
    such as ``grep -q "ready then active" status``.
    """
    segments: list[str] = []
    current: list[str] = []
    quote = ""
    i = 0
    while i < len(command):
        ch = command[i]
        if quote:
            current.append(ch)
            if ch == quote:
                quote = ""
        elif ch in ('"', "'"):
            quote = ch
            current.append(ch)
        elif command[i : i + 2] in ("&&", "||"):
            segments.append("".join(current).strip())
            current = []
            i += 1  # skip the second character of the two-char operator
        elif ch in (";", "\n"):
            segments.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        i += 1
    if current:
        segments.append("".join(current).strip())
    result = []
    for seg in segments:
        # Strip a leading `do` / `then` keyword from loop/conditional bodies.
        # Using re.split on the whole segment would break quoted arguments like
        # grep -q "ready then active" status — strip only the leading keyword.
        cleaned = re.sub(r"^(do|then)\s+", "", seg).strip()
        if cleaned:
            result.append(cleaned)
    return result


# Commands that appear after the real check and should not be chosen as the check.
_TRAILING_FILLERS = {"echo", "printf", "print", "true", ":"}


def _find_sleep_poll(command: str) -> tuple[float, str] | None:
    """Return ``(seconds, check)`` if ``command`` is a ``sleep N; check`` chain.

    A chain is a sleep of at least ``_SLEEP_POLL_MIN_SECONDS`` combined with
    another command, in either order or inside a loop. A bare ``sleep`` is
    allowed: there is nothing to poll, so a watch has nothing to replace.

    Here-document bodies are skipped: they are input for a command, such as a
    script for ``ssh host bash``, and don't run in this shell.
    """
    segments = _split_shell_commands(_blank_heredoc_bodies(command))
    seconds = 0.0
    others: list[str] = []
    for seg in segments:
        # `while ! X; do sleep` waits for X to succeed, same as `until X`.
        seg = re.sub(r"^(while\s+!|while|until|if)\s+", "", seg)
        m = _SLEEP_RE.match(seg)
        if m:
            unit = {"s": 1, "m": 60, "h": 3600, "d": 86400}.get(m.group(2) or "s", 1)
            seconds = max(seconds, float(m.group(1)) * unit)
        elif seg not in _CHAIN_FILLER and not seg.startswith("for "):
            others.append(seg)
    if seconds < _SLEEP_POLL_MIN_SECONDS or not others:
        return None
    # Prefer the last segment that is not a trailing message command (e.g.
    # `echo done`), falling back to the last segment if all are message-like.
    # Use exact first-word match, not startswith, so `print` doesn't filter
    # out `printenv READY` as if it were a print/echo call.
    check = next(
        (
            s
            for s in reversed(others)
            if (s.split()[:1] or [""])[0] not in _TRAILING_FILLERS
        ),
        others[-1],
    )
    return seconds, check


def sleep_poll_guard_hook(
    tool_use,
    preview: str | None = None,
    workspace: Path | None = None,
):
    """Refuse ``sleep N; check`` polling in the shell when watches are available.

    Registered only while the watch tool is loaded, so the refusal always
    points at a tool the model can actually call. A command that a person typed
    (``/shell``) or approved before it started runs: the advice is for the model.
    """
    from ..hooks.confirm import ConfirmationResult

    if getattr(tool_use, "tool", None) != "shell":
        return None
    if getattr(tool_use, "_human_approved", False):
        return None
    # Prefer `preview` (the post-edit command) over `content` (the original).
    command = (preview or getattr(tool_use, "content", None) or "").strip()
    found = _find_sleep_poll(command)
    if found is None:
        return None
    seconds, check = found
    # Preserve fractional seconds (e.g. 5.5s); use int only for whole-second
    # values to avoid scientific notation on large durations (e.g. 1.0368e+06s).
    every = f"{int(seconds)}s" if seconds == int(seconds) else f"{seconds}s"
    logger.debug("Refusing sleep-poll chain (%s): %s", every, command[:80])
    # timeout must exceed every so the watch can retry at least once.
    timeout_s = max(int(seconds) * 2, 30 * 60)
    timeout = f"{timeout_s // 60}m" if timeout_s % 60 == 0 else f"{timeout_s}s"
    # `until` refuses any unquoted operator (pipe, redirect, `$(...)`, and the
    # `<<` of a here-document, whose body is not part of `check`); suggest the
    # generic timer unless the check passes the same test `_watch` applies.
    try:
        _reject_unquoted_operators(check)
        until_can_run = True
    except ValueError:
        until_can_run = False
    if not until_can_run:
        watch_hint = f"`watch timer {every}`"
    else:
        # Native calls keep the block: their rendering drops the optional content.
        watch_hint = ToolUse(
            "watch", [], f"until {check} --every {every} --timeout {timeout}"
        ).to_output("xml" if get_tool_format() == "xml" else "markdown")
    return ConfirmationResult.skip(
        f"Refused a `sleep {every}` polling chain. Arm a watch and keep working "
        f"instead of blocking:\n"
        f"{watch_hint}\n"
        f"(or `watch timer {every}` for a plain delay). You will be woken by a "
        f"system message when it fires."
    )


def _get_path_fn(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> Path | None:
    from ..logmanager import LogManager

    manager = LogManager.get_current_log()
    return manager.logdir if manager and manager.logdir else None


def _execute_confirmed(
    content: str, path: Path | None
) -> Generator[Message, None, None]:
    yield _watch(content, None, None)


def execute_watch(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> Generator[Message, None, None]:
    """Arm a watch, confirming ``run``/``until``/``stream`` like the shell tool."""
    content = (
        code if code is not None else (kwargs.get("content", "") if kwargs else "")
    )
    command = _command_from_watch_content(content or "")
    if command is not None:
        yield from execute_with_confirmation(
            code,
            args,
            kwargs,
            execute_fn=_execute_confirmed,
            get_path_fn=_get_path_fn,
            preview_fn=lambda preview, path: preview,
            preview_lang="bash",
            confirm_msg="Arm watch command?",
            allow_edit=True,
            confirmation_workspace=_get_path_fn(code, args, kwargs),
        )
        return
    # Pass the resolved content (code block or `content` kwarg) so structured
    # calls to list/cancel/wait/timer/tmux don't fall through with code=None
    # and raise the usage error.
    yield _watch(content, args, kwargs)


def _deadline(opts: dict[str, str]) -> float | None:
    if "timeout" in opts:
        return time.time() + _parse_duration(opts["timeout"])
    return None


# --- tool ------------------------------------------------------------------


def _watch(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> "Message":
    from ..logmanager import LogManager

    manager = LogManager.get_current_log()
    logdir = getattr(manager, "logdir", None) if manager else None
    branch = getattr(manager, "current_branch", "main")
    tokens = _split_words(code or "")
    if not tokens:
        raise ValueError(
            "usage: watch <run|until|stream|timer|tmux|list|cancel|wait> ..."
        )
    verb, *rest = tokens

    if verb == "list":
        with _watches_lock:
            visible = [w for w in _watches.values() if _visible(w, logdir)]
            if not visible:
                return Message("system", "No armed watches.")
            lines = [
                f"{w.id} [{w.kind}] {w.status}: {w.description} "
                f"(delivered={w.delivered})"
                for w in visible
            ]
            return Message("system", "\n".join(lines))

    if verb == "cancel":
        if not rest:
            raise ValueError("usage: watch cancel <id>")
        w = _get(rest[0], logdir)
        # A cancelled run/stream worker is blocked in communicate/readline;
        # kill the child so the daemon thread and its pipes are released.
        _cancel(w)
        return Message("system", f"Cancelled watch {w.id}.")

    if verb == "wait":
        # Blocking wait for a fired event (design: the explicit escape hatch
        # from "keep working"). Observation-only: never kills the source.
        if not rest:
            raise ValueError("usage: watch wait <id> [timeout]")
        w = _get(rest[0], logdir)
        timeout = _parse_duration(rest[1]) if len(rest) > 1 else 60.0
        end = time.time() + timeout
        while time.time() < end:
            with w.lock:
                if w.fired or w.cancelled:
                    break
            time.sleep(0.2)
        with w.lock:
            if w.cancelled:
                return Message("system", f"Watch {w.id} was cancelled.")
            if not w.fired:
                return Message(
                    "system",
                    f"Watch {w.id} has not fired within {timeout:.0f}s; still armed.",
                )
            return Message(
                "system",
                f"Watch {w.id} {w.status}: {' | '.join(list(w.events)[-3:])}",
            )

    if verb == "timer":
        opts, positional = _parse_opts(rest, _watch_opt_names_for(verb))
        if not positional:
            raise ValueError("usage: watch timer <duration> [description]")
        seconds = _parse_duration(positional[0])
        w = Watch(
            id="",
            kind="timer",
            description=" ".join(positional[1:]) or f"timer {positional[0]}",
            created=time.time(),
            deadline=_deadline(opts),
            logdir=logdir,
        )
        w.id = _new_id()
        w.branch = branch
        return _spawn(w, _poll_timer, seconds)

    if verb in ("run", "until", "stream"):
        if not rest:
            raise ValueError(f"usage: watch {verb} <command> [--every 30s] ...")
        opts, positional = _parse_opts(rest, _watch_opt_names_for(verb))
        _reject_unquoted_operators(code or "")
        command = _join_command(positional)
        if not command:
            raise ValueError(f"usage: watch {verb} <command> [--every 30s] ...")
        _require_safe_command(command)
        w = Watch(
            id="",
            kind=verb,
            description=command,
            created=time.time(),
            deadline=_deadline(opts),
            logdir=logdir,
            cwd=current_workspace(),
        )
        w.id = _new_id()
        w.branch = branch
        if verb == "until":
            every = _parse_duration(opts.get("every", "30s"))
            return _spawn(w, _poll_until, command, every)
        started: Future[None] = Future()
        traced = _traced_command(command, logdir, w.cwd)
        if verb == "run":
            return _spawn(w, _start_and_poll, _poll_run, traced, started=started)
        return _spawn(
            w,
            _start_and_poll,
            _poll_stream,
            traced,
            started=started,
            stderr=subprocess.DEVNULL,
            bufsize=1,
        )

    if verb == "tmux":
        opts, positional = _parse_opts(rest, _watch_opt_names_for(verb))
        if not positional:
            raise ValueError("usage: watch tmux <session> [--pattern re] [--stable 5s]")
        session = positional[0]
        if "pattern" in opts:
            try:
                pattern = re.compile(opts["pattern"])
            except re.error as e:
                raise ValueError(f"invalid --pattern regex: {e}") from e
        else:
            pattern = None
        stable = _parse_duration(opts["stable"]) if "stable" in opts else 0.0
        if pattern is None and stable <= 0:
            raise ValueError(
                "tmux watch needs --pattern <re> or --stable <duration>; "
                "without either it would poll forever without firing"
            )
        w = Watch(
            id="",
            kind="tmux",
            description=f"tmux {session} pattern={opts.get('pattern', '-')} "
            f"stable={stable:.0f}s",
            created=time.time(),
            deadline=_deadline(opts),
            logdir=logdir,
        )
        w.id = _new_id()
        w.branch = branch
        return _spawn(w, _poll_tmux, session, pattern, stable)

    raise ValueError(
        f"unknown watch verb: {verb!r} "
        "(use run|until|stream|timer|tmux|list|cancel|wait)"
    )


def examples(tool_format):
    command = "until gh pr checks 42 --repo gptme/gptme --every 60s --timeout 30m"
    call = ToolUse("watch", [], command, kwargs={"content": command})
    return f"""
> User: Wait for CI on PR 42 without blocking
> Assistant:
{call.to_output(tool_format)}
> System: Watch w1 (until) fired: condition met: All checks passed
""".strip()


tool = ToolSpec(
    name="watch",
    desc="Arm event sources (run/until/stream/timer/tmux) and get woken when they fire",
    instructions=(
        "Use watch whenever you would otherwise poll (`sleep N; check`) or "
        "block on a slow command: arm it, keep working, and get woken by a "
        "system message when the event fires. Prefer keep-working; never "
        "poll with `sleep N; check` (the shell refuses such chains while watch "
        "is loaded). When the user asks for a watcher or to wait for an "
        "event/change, use `watch` rather than spawning a background shell job; "
        "shell background jobs are for long-running work you manage, not "
        "requested event watchers.\n"
        "Arming a source:\n"
        "- `watch until <cmd> --every 30s`: fire once when cmd exits 0 (e.g. `gh pr checks`)\n"
        "- `watch run <cmd>`: fire when the process exits, with rc + a sanitized "
        "1,000-character tail. Omitted output is retained under the conversation's "
        "tool-outputs using shell capture quotas; the event names the file and "
        "capture receipt. Quota, sanitation-window or capture loss is marked partial; "
        "without a logdir or writable storage, omitted output is not recoverable.\n"
        "- `watch stream <cmd>`: each stdout line is an event (Monitor); "
        "lines over 64 KiB of UTF-8 are visibly truncated within that limit, "
        "discarding the remainder until newline\n"
        "- `watch timer 10m [desc]`: fire once after a duration (ScheduleWakeup)\n"
        "- `watch tmux <session> --pattern <re> --stable 5s`: fire on pane match/stability\n"
        "- `watch list`\n"
        "- `watch cancel <id>`: disarm, and stop everything its command started, also "
        "what a finished `run` or `until` command left in the background. Exiting "
        "gptme does the same, so start a server that should stay up outside `watch`.\n"
        "- `watch wait <id> [timeout]`: blocking observation-only wait; never kills.\n"
        "Verb options: --timeout on run/until/stream/timer/tmux (unit "
        "required: 30s, 5m — a bare `--timeout 30` stays on the command, so "
        "`watch run pytest --timeout 30` runs pytest's flag); --every on "
        "until; --pattern/--stable on tmux. Other `--flags` belong to the "
        "watched command (so `watch run pytest --pattern smoke` keeps "
        "--pattern). Set `--timeout` on `until` so a never-met condition "
        "still wakes you. "
        "Runaway sources are auto-cancelled by storm guards. `run`/`until`/"
        "`stream` use the same confirmation and denylist as the shell tool "
        "(allowlisted probes auto-confirm; others prompt). `list`/`cancel`/"
        "`wait`/`timer`/`tmux` do not execute a user command, so they skip it."
    ),
    examples=examples,
    execute=execute_watch,
    block_types=["watch"],
    disabled_by_default=True,
    parameters=[
        Parameter(
            name="content",
            type="string",
            description="The watch command (e.g. 'run <cmd>' or 'until <cmd> --every 30s'). Alternative to providing the command as a code block.",
            required=False,
        ),
    ],
    hooks={
        "drain_step_pre": ("step.pre", _watch_drain_hook, 940),
        "allowlist": ("tool.confirm", watch_allowlist_hook, 10),
        # Above server_confirm (100)/cli_confirm (0) so the refusal lands
        # before any prompt; below guardrails (200).
        "sleep_poll_guard": ("tool.confirm", sleep_poll_guard_hook, 150),
    },
)

__doc__ = tool.get_doc(__doc__)

__all__ = ["tool", "Watch", "WatchSnapshot", "format_watch_event", "watch_snapshots"]
