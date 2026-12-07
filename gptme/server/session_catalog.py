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
  into one.
- ``agent`` and ``workspace`` are independent. Each carries a ``source``:
  ``metadata`` (recorded by the session), ``override``/``default``
  (configured, fills gaps only), or ``unknown``. Unknown stays explicit.
- ``runtime_state`` needs evidence: ``running``/``idle`` only come from a live
  server session. Transcript recency alone yields ``unknown``.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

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
    """Configured gap-fillers. Never override recorded metadata."""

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


def _sort_key(summary: SessionSummary) -> str:
    return summary.last_activity or summary.started_at or ""


def build_catalog(
    native: Iterable[NativeSessionInput],
    external: Iterable[ExternalSessionInput],
    *,
    attribution: AttributionConfig | None = None,
    live_states: Mapping[str, RuntimeState] | None = None,
) -> list[SessionSummary]:
    """Project native and external sessions into one list, newest first.

    ``live_states`` maps native conversation ids to evidence-backed runtime
    states from the server's session manager. External sessions are always
    ``unknown``: a recently-written transcript is not proof the run is alive.
    """
    attribution = attribution or AttributionConfig()
    live_states = live_states or {}
    rows: list[SessionSummary] = []
    native_ids: set[str] = set()

    for conv in native:
        native_ids.add(conv.id)
        workspace, ws_source = _resolve_workspace(conv.workspace, attribution)
        agent_name, agent_path = conv.agent_name, conv.agent_path
        agent_source: AttributionSource = "metadata"
        if not (agent_name or agent_path):
            agent_name = attribution.default_agent
            agent_source = "default" if agent_name else "unknown"
        rows.append(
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
        workspace, ws_source = _resolve_workspace(item.project, attribution)
        agent_name = attribution.default_agent
        rows.append(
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
                runtime_state="unknown",
            )
        )

    rows.sort(key=_sort_key, reverse=True)
    return rows


@dataclass(frozen=True)
class CatalogFilters:
    workspace: str | None = None
    agent: str | None = None
    harness: str | None = None
    kind: str | None = None

    def matches(self, row: SessionSummary, *, skip: str | None = None) -> bool:
        if skip != "workspace" and self.workspace is not None:
            want = (
                UNKNOWN
                if self.workspace == UNKNOWN
                else canonical_workspace(self.workspace)
            )
            if row.workspace_key != want:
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
