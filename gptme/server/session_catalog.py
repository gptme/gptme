"""Unified native + external session catalog projection.

One summary row per agent session, whichever harness ran it (gptme, Claude
Code, Codex, agy, ...). Native rows keep their chat route; external rows keep
their read-only transcript route. Transcripts are never copied into native logs.

Identity contract (consumed by Agents/Sessions views and window-title
attribution, see gptme/gptme#5693 and gptme/gptme#5694):

- ``source.key`` is ``"<harness>:<full source session id>"``. It is stable per
  server; clients that talk to several servers must scope it by their own
  server identity (the server cannot know how clients address it).
- ``route`` is the *viewer* identity (``native`` conversation id or opaque
  ``external`` id). It is not the source identity and must not be shortened
  into one. HTTP catalog external routes also carry ``days``; pass it to the
  transcript endpoint so lookup uses the same discovery window as listing.
- Window-title attribution (gptme/gptme#5694) encodes this same identity as
  ``[gptme-session:v1 harness=<h> id=<full-id> server=<server-id>]``:
  ``harness`` is ``source.harness``, ``id`` is the full ``source.session_id``
  (never ``route.id``, never shortened) and ``server`` is the client's own
  server identity. For native rows ``source.session_id`` equals the
  conversation id, so the existing native marker already matches.
- ``agent`` and ``workspace`` are independent. Each carries a ``source``:
  ``metadata`` (recorded by the session), ``override``/``default``
  (configured), or ``unknown``. The default agent fills gaps only; workspace
  overrides explicitly remap recorded path prefixes. Unknown stays explicit.
- ``runtime_state`` needs evidence: ``running``/``idle`` only come from a live
  server session. Transcript recency alone yields ``unknown``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

logger = logging.getLogger(__name__)

UNKNOWN = "unknown"
"""Filter value selecting rows whose agent/workspace is unknown.

Safe as a sentinel: canonical workspaces are absolute paths.
"""

RuntimeState = Literal["running", "idle", "unknown"]
AttributionSource = Literal["metadata", "override", "default", "unknown"]

# Config keys (read via Config.get_env, i.e. env var or [env] in config.toml)
DEFAULT_AGENT_ENV = "SESSION_CATALOG_DEFAULT_AGENT"
WORKSPACE_OVERRIDES_ENV = "SESSION_CATALOG_WORKSPACE_OVERRIDES"


@dataclass(frozen=True)
class NativeSessionInput:
    """The subset of native conversation metadata the catalog needs."""

    id: str
    name: str
    workspace: str | None
    agent_name: str | None
    agent_path: str | None
    model: str | None
    created: float
    modified: float


@dataclass(frozen=True)
class ExternalSessionInput:
    """The subset of an external catalog item the catalog needs."""

    id: str
    session_id: str
    harness: str
    session_name: str | None
    project: str | None
    model: str | None
    started_at: str | None
    last_activity: str | None


@dataclass(frozen=True)
class SessionSummary:
    kind: Literal["native", "external"]
    route_id: str
    harness: str
    source_session_id: str
    name: str | None
    model: str | None
    started_at: str | None
    last_activity: str | None
    workspace: str | None
    workspace_source: AttributionSource
    agent_name: str | None
    agent_path: str | None
    agent_source: AttributionSource
    runtime_state: RuntimeState

    @property
    def source_key(self) -> str:
        return f"{self.harness}:{self.source_session_id}"

    @property
    def agent_key(self) -> str:
        return self.agent_name or self.agent_path or UNKNOWN

    @property
    def workspace_key(self) -> str:
        return self.workspace or UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": {
                "key": self.source_key,
                "harness": self.harness,
                "session_id": self.source_session_id,
            },
            "route": {"kind": self.kind, "id": self.route_id},
            "harness": self.harness,
            "name": self.name,
            "model": self.model,
            "started_at": self.started_at,
            "last_activity": self.last_activity,
            "workspace": {"path": self.workspace, "source": self.workspace_source},
            "agent": {
                "name": self.agent_name,
                "path": self.agent_path,
                "source": self.agent_source,
            },
            "runtime_state": self.runtime_state,
        }


@dataclass(frozen=True)
class AttributionConfig:
    """Default agent gap-filler and explicit workspace prefix remappings.

    Recorded agent metadata always wins over the default. Workspace overrides
    intentionally remap recorded paths and mark their provenance as override.
    """

    default_agent: str | None = None
    workspace_overrides: Mapping[str, str] | None = None

    @classmethod
    def from_config(cls) -> AttributionConfig:
        from ..config import get_config

        config = get_config()
        default_agent = (config.get_env(DEFAULT_AGENT_ENV) or "").strip() or None
        overrides: dict[str, str] = {}
        raw = config.get_env(WORKSPACE_OVERRIDES_ENV)
        if raw:
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("expected a JSON object")
                overrides = {str(k): str(v) for k, v in parsed.items()}
            except ValueError as e:
                logger.warning("Ignoring invalid %s: %s", WORKSPACE_OVERRIDES_ENV, e)
        return cls(default_agent=default_agent, workspace_overrides=overrides)


def canonical_workspace(path: str | None) -> str | None:
    """Normalize a workspace path without requiring it to exist."""
    if not path or not path.strip():
        return None
    try:
        return str(Path(path).expanduser().resolve(strict=False))
    except (OSError, RuntimeError, ValueError):
        return os.path.normpath(path)


def _apply_workspace_override(
    workspace: str, overrides: Mapping[str, str] | None
) -> str | None:
    """Map ``workspace`` through the longest matching override prefix."""
    if not overrides:
        return None
    ws = Path(workspace)
    best: tuple[int, str] | None = None
    for prefix, target in overrides.items():
        canon_prefix = canonical_workspace(prefix)
        if not canon_prefix:
            continue
        if ws == Path(canon_prefix) or ws.is_relative_to(canon_prefix):
            if best is None or len(canon_prefix) > best[0]:
                best = (len(canon_prefix), target)
    if best is None:
        return None
    return canonical_workspace(best[1])


def _resolve_workspace(
    raw: str | None, attribution: AttributionConfig
) -> tuple[str | None, AttributionSource]:
    canon = canonical_workspace(raw)
    if canon is None:
        return None, "unknown"
    overridden = _apply_workspace_override(canon, attribution.workspace_overrides)
    if overridden is not None:
        return overridden, "override"
    return canon, "metadata"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _parse_iso_ts(*values: str | None) -> float:
    """Parse the first valid ISO-8601 timestamp to a UTC POSIX float."""
    for value in values:
        if value:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return (
                    parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
                ).timestamp()
            except (ValueError, OverflowError, OSError):
                continue
    return float("-inf")


def _sort_key(summary: SessionSummary) -> float:
    # Compare instants, not ISO strings with potentially different offsets.
    # Older transcripts may omit the offset; interpret those as UTC rather
    # than letting the server's local timezone change pagination order.
    return _parse_iso_ts(summary.last_activity, summary.started_at)


def _compile_workspace_overrides(
    overrides: Mapping[str, str] | None,
) -> list[tuple[int, Path, str]]:
    """Pre-canonicalize override prefixes and targets once per catalog build."""
    if not overrides:
        return []
    compiled: list[tuple[int, Path, str]] = []
    for prefix, target in overrides.items():
        canon_prefix = canonical_workspace(prefix)
        if not canon_prefix:
            continue
        canon_target = canonical_workspace(target)
        if canon_target is not None:
            compiled.append((len(canon_prefix), Path(canon_prefix), canon_target))
    compiled.sort(key=lambda item: item[0], reverse=True)
    return compiled


def build_catalog(
    native: Iterable[NativeSessionInput],
    external: Iterable[ExternalSessionInput],
    *,
    attribution: AttributionConfig | None = None,
    live_states: Mapping[str, RuntimeState] | None = None,
    external_live_states: Mapping[str, RuntimeState] | None = None,
) -> list[SessionSummary]:
    """Project native and external sessions into one list, newest first.

    ``live_states`` maps native conversation ids to evidence-backed runtime
    states from the server's session manager. ``external_live_states`` maps
    ``"<harness>:<session id>"`` to states reported by installed session
    adapters (``gptme.session_adapters``), which check the harness's own process
    registry. Other external sessions are ``unknown``: a recently-written
    transcript is not proof the run is alive.
    """
    attribution = attribution or AttributionConfig()
    live_states = live_states or {}
    external_live_states = external_live_states or {}
    compiled_overrides = _compile_workspace_overrides(attribution.workspace_overrides)
    ws_cache: dict[str | None, tuple[str | None, AttributionSource]] = {}

    def resolve_ws(raw: str | None) -> tuple[str | None, AttributionSource]:
        cached = ws_cache.get(raw)
        if cached is not None:
            return cached
        canon = canonical_workspace(raw)
        if canon is None:
            res: tuple[str | None, AttributionSource] = (None, "unknown")
        else:
            overridden: str | None = None
            if compiled_overrides:
                ws = Path(canon)
                for _plen, prefix_path, canon_target in compiled_overrides:
                    if ws == prefix_path or ws.is_relative_to(prefix_path):
                        overridden = canon_target
                        break
            res = (
                (overridden, "override")
                if overridden is not None
                else (canon, "metadata")
            )
        ws_cache[raw] = res
        return res

    keyed_rows: list[tuple[float, SessionSummary]] = []
    native_ids: set[str] = set()

    for conv in native:
        native_ids.add(conv.id)
        workspace, ws_source = resolve_ws(conv.workspace)
        agent_name, agent_path = conv.agent_name, conv.agent_path
        agent_source: AttributionSource = "metadata"
        if not (agent_name or agent_path):
            agent_name = attribution.default_agent
            agent_source = "default" if agent_name else "unknown"
        keyed_rows.append(
            (
                conv.modified,
                SessionSummary(
                    kind="native",
                    route_id=conv.id,
                    harness="gptme",
                    source_session_id=conv.id,
                    name=conv.name,
                    model=conv.model,
                    started_at=_iso(conv.created),
                    last_activity=_iso(conv.modified),
                    workspace=workspace,
                    workspace_source=ws_source,
                    agent_name=agent_name,
                    agent_path=agent_path,
                    agent_source=agent_source,
                    runtime_state=live_states.get(conv.id, "unknown"),
                ),
            )
        )

    seen_external: set[str] = set()
    for item in external:
        # A gptme session the server already serves natively must not appear
        # twice (discovery also excludes the server's own logs dir; this
        # covers symlinked/alternate log locations with the same id).
        if item.harness == "gptme" and item.session_id in native_ids:
            continue
        key = f"{item.harness}:{item.session_id}"
        if key in seen_external:
            continue
        seen_external.add(key)
        workspace, ws_source = resolve_ws(item.project)
        agent_name = attribution.default_agent
        keyed_rows.append(
            (
                _parse_iso_ts(item.last_activity, item.started_at),
                SessionSummary(
                    kind="external",
                    route_id=item.id,
                    harness=item.harness,
                    source_session_id=item.session_id,
                    name=item.session_name,
                    model=item.model,
                    started_at=item.started_at,
                    last_activity=item.last_activity,
                    workspace=workspace,
                    workspace_source=ws_source,
                    agent_name=agent_name,
                    agent_path=None,
                    agent_source="default" if agent_name else "unknown",
                    runtime_state=external_live_states.get(key, "unknown"),
                ),
            )
        )

    keyed_rows.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in keyed_rows]


@dataclass(frozen=True)
class CatalogFilters:
    workspace: str | None = None
    agent: str | None = None
    harness: str | None = None
    kind: str | None = None
    _canonical_workspace: str | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        want = (
            UNKNOWN
            if self.workspace == UNKNOWN
            else (
                canonical_workspace(self.workspace)
                if self.workspace is not None
                else None
            )
        )
        object.__setattr__(self, "_canonical_workspace", want)

    def matches(self, row: SessionSummary, *, skip: str | None = None) -> bool:
        if skip != "workspace" and self.workspace is not None:
            if row.workspace_key != self._canonical_workspace:
                return False
        if skip != "agent" and self.agent is not None:
            if self.agent == UNKNOWN:
                if row.agent_key != UNKNOWN:
                    return False
            elif self.agent not in (row.agent_name, row.agent_path):
                return False
        if skip != "harness" and self.harness is not None:
            if row.harness != self.harness:
                return False
        if skip != "kind" and self.kind is not None:
            if row.kind != self.kind:
                return False
        return True


def query_catalog(
    rows: list[SessionSummary],
    filters: CatalogFilters,
    *,
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    """Filter, count and paginate the projection.

    ``total`` and ``facets`` cover the whole filtered inventory, not the
    returned page. Each facet ignores its own filter (so a workspace picker
    still lists sibling workspaces) but applies the others.
    """
    matched = [r for r in rows if filters.matches(r)]
    facets: dict[str, Counter[str]] = {
        "workspace": Counter(
            r.workspace_key for r in rows if filters.matches(r, skip="workspace")
        ),
        "agent": Counter(r.agent_key for r in rows if filters.matches(r, skip="agent")),
        "harness": Counter(
            r.harness for r in rows if filters.matches(r, skip="harness")
        ),
        "kind": Counter(r.kind for r in rows if filters.matches(r, skip="kind")),
    }
    page = matched[offset : offset + limit]
    return {
        "sessions": [r.to_dict() for r in page],
        "total": len(matched),
        "offset": offset,
        "limit": limit,
        "facets": {name: dict(counter) for name, counter in facets.items()},
    }


T = TypeVar("T")


@dataclass
class _ScanEntry(Generic[T]):
    owner: object
    items: list[T]
    scanned_at: float
    refreshing: bool = False
    refresh_error: str | None = None
    retry_at: float = 0.0


class ExternalScanCache(Generic[T]):
    """Single-flight, stale-while-revalidate cache for the external scan.

    Discovering and parsing external transcripts takes minutes on hosts with
    thousands of recent sessions, so the catalog cannot rescan per request.

    - The first request for a ``days`` window scans; concurrent requests for
      the same window share that scan. Background callers get a loading
      response until a slot and then the results are available.
    - Within ``ttl`` seconds the stored scan is returned as-is.
    - After ``ttl`` the stale scan is returned immediately and one background
      refresh starts. A failed refresh keeps the previous scan, reports the
      error and is retried after another ``ttl``. Initial scan failures are
      shared by foreground and background callers for one ``ttl``.
    - An entry belongs to the provider object that produced it, so swapping the
      provider never serves another provider's results.
    """

    def __init__(
        self,
        ttl: float = 120.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        spawn: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        self.ttl = ttl
        self._clock = clock
        self._spawn = spawn or (
            lambda fn: threading.Thread(
                target=fn, name="session-catalog-refresh", daemon=True
            ).start()
        )
        self._lock = threading.Lock()
        self._entries: dict[int, _ScanEntry[T]] = {}
        self._scan_locks: dict[int, threading.Lock] = {}

        # A different days value must not create an unbounded set of workers.
        self._cold_slots = threading.BoundedSemaphore(2)
        self._failures: dict[int, tuple[object, float, str]] = {}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._failures.clear()

    def _current(self, owner: object, days: int) -> _ScanEntry[T] | None:
        entry = self._entries.get(days)
        return entry if entry is not None and entry.owner is owner else None

    def get(
        self,
        owner: object,
        days: int,
        scan: Callable[[], list[T]],
        *,
        background: bool = False,
    ) -> tuple[list[T], dict[str, Any]]:
        """Return ``(items, meta)``; ``meta`` says how fresh the items are."""
        start_refresh = False
        result: tuple[list[T], dict[str, Any]] | None = None
        with self._lock:
            entry = self._current(owner, days)
            if entry is not None:
                now = self._clock()
                start_refresh = (
                    now - entry.scanned_at >= self.ttl
                    and now >= entry.retry_at
                    and not entry.refreshing
                )
                if start_refresh:
                    entry.refreshing = True
                result = entry.items, self._meta(entry, cached=True)
            scan_lock = self._scan_locks.setdefault(days, threading.Lock())
        if result is not None:
            # Outside the lock: the refresh takes it when it finishes.
            if start_refresh and entry is not None:
                stale = entry
                try:
                    self._spawn(lambda: self._refresh(stale, days, scan))
                except Exception as exc:
                    # Thread creation can fail before the worker runs.
                    self._refresh_failed(stale, exc)
                    return stale.items, self._meta(stale, cached=True)
            return result

        if not background:
            with scan_lock:
                if error := self._cold_error(owner, days):
                    return self._pending(error=error)
                try:
                    return self._populate(owner, days, scan)
                except Exception as exc:
                    self._remember_cold_error(owner, days, exc)
                    raise

        if not scan_lock.acquire(blocking=False):
            return self._pending()
        # Recheck after taking the window lock: another scan may have finished.
        with self._lock:
            entry = self._current(owner, days)
        if entry is not None:
            scan_lock.release()
            return entry.items, self._meta(entry, cached=True)
        if error := self._cold_error(owner, days):
            scan_lock.release()
            return self._pending(error=error)
        if not self._cold_slots.acquire(blocking=False):
            scan_lock.release()
            return self._pending()

        def populate() -> None:
            try:
                self._populate(owner, days, scan)
            except Exception as exc:
                logger.warning("Initial external scan failed", exc_info=True)
                self._remember_cold_error(owner, days, exc)
            finally:
                self._cold_slots.release()
                scan_lock.release()

        try:
            self._spawn(populate)
        except Exception:
            self._cold_slots.release()
            scan_lock.release()
            raise
        return self._pending()

    def _cold_error(self, owner: object, days: int) -> str | None:
        with self._lock:
            entry = self._failures.get(days)
        if entry and entry[0] is owner and self._clock() < entry[1]:
            return entry[2]
        return None

    def _remember_cold_error(self, owner: object, days: int, exc: Exception) -> None:
        retry_at = self._clock() + self.ttl
        with self._lock:
            self._failures[days] = (owner, retry_at, type(exc).__name__)

    def _pending(self, error: str | None = None) -> tuple[list[T], dict[str, Any]]:
        return [], {
            "cached": False,
            "age_seconds": None,
            "stale": False,
            "loading": error is None,
            "refreshing": error is None,
            "refresh_error": error,
            "errors": [],
            "truncated": False,
        }

    def _populate(
        self, owner: object, days: int, scan: Callable[[], list[T]]
    ) -> tuple[list[T], dict[str, Any]]:
        with self._lock:
            entry = self._current(owner, days)
            if entry is not None:
                return entry.items, self._meta(entry, cached=True)
        items = scan()
        entry = _ScanEntry(owner=owner, items=items, scanned_at=self._clock())
        with self._lock:
            self._entries[days] = entry
            self._failures.pop(days, None)
        return items, self._meta(entry, cached=False)

    def _refresh_failed(self, entry: _ScanEntry[T], exc: Exception) -> None:
        logger.warning("Background external session refresh failed", exc_info=True)
        with self._lock:
            entry.refreshing = False
            entry.refresh_error = type(exc).__name__
            entry.retry_at = self._clock() + self.ttl

    def _refresh(
        self, entry: _ScanEntry[T], days: int, scan: Callable[[], list[T]]
    ) -> None:
        try:
            items = scan()
        except Exception as exc:
            self._refresh_failed(entry, exc)
            return
        with self._lock:
            # clear() can replace the entry even for the same provider.
            if self._entries.get(days) is entry:
                self._entries[days] = _ScanEntry(
                    owner=entry.owner, items=items, scanned_at=self._clock()
                )

    def _meta(self, entry: _ScanEntry[T], *, cached: bool) -> dict[str, Any]:
        age = max(0.0, self._clock() - entry.scanned_at)
        return {
            "cached": cached,
            "age_seconds": round(age, 1),
            "stale": age >= self.ttl,
            "refreshing": entry.refreshing,
            "refresh_error": entry.refresh_error,
            "errors": list(getattr(entry.items, "errors", [])),
            "truncated": getattr(entry.items, "truncated", False),
        }
