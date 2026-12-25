"""Optional, read-only gptodo task source for the Tasks view.

gptodo (gptme-contrib) keeps tasks as Markdown files with YAML frontmatter.
This adapter exposes them to the webui *without* copying them into the native
JSON task storage (``tasks_api``) and without writing anything: it reuses
gptodo's own loading, serialization and readiness rules.

Workspaces and task stores are independent. A workspace (canonical project
path) maps to one or more named stores, configured explicitly so central agent
stores and task-only workspaces (no sessions) are discoverable::

    [plugin.gptodo.workspaces."/home/me/Programming/gptme"]
    gptme = "~/Programming/gptme/tasks"
    bob = "~/bob/tasks"            # a central agent store, read as an overlay

A workspace without an explicit mapping falls back to its own ``tasks/``
directory when one exists. Nothing is inferred from agent identity. Workspace
selection is not a filesystem sandbox: authenticated clients may select any
workspace readable by the server process, including unconfigured workspaces.

Availability is reported separately from results, so the UI can tell
"gptodo not installed" / "no store configured" / "store unreadable" apart from
an empty task list.
"""

from __future__ import annotations

import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import flask
from pydantic import BaseModel, RootModel, WithJsonSchema

from ..config import get_config
from .auth import require_auth
from .openapi_docs import ErrorResponse, api_doc_simple

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = logging.getLogger(__name__)

gptodo_api = flask.Blueprint("gptodo_api", __name__)

PLUGIN_KEY = "gptodo"

StoreStatus = Literal["ok", "missing", "error"]
Bucket = Literal["active", "ready", "blocked", "waiting", "review", "backlog", "closed"]
OVERVIEW_BUCKETS: tuple[Bucket, ...] = (
    "active",
    "ready",
    "waiting",
    "blocked",
    "review",
    "backlog",
)


# OpenAPI 3.0 uses enum, not JSON Schema's const for singleton literals.
TrueFlag = Annotated[Literal[True], WithJsonSchema({"type": "boolean", "enum": [True]})]
FalseFlag = Annotated[
    Literal[False], WithJsonSchema({"type": "boolean", "enum": [False]})
]
UnavailableState = Annotated[
    Literal["unavailable"],
    WithJsonSchema({"type": "string", "enum": ["unavailable"]}),
]


# Response models document JSON without changing gptodo's serialized task shape.
class GptodoUnavailableResponse(BaseModel):
    """The optional task source is unavailable."""

    available: FalseFlag
    reason: str | None
    state: UnavailableState


class GptodoStatusResponse(BaseModel):
    """Task source availability and explicitly configured workspaces."""

    available: bool
    reason: str | None
    read_only: TrueFlag
    workspaces: list[dict[str, Any]]


class GptodoTaskList(BaseModel):
    """Loaded tasks, overview and per-store diagnostics for a workspace."""

    available: TrueFlag
    state: Literal["unconfigured", "error", "empty", "ok"]
    workspace: str
    mapping_source: Literal["config", "workspace", "none"]
    stores: list[dict[str, Any]]
    overview: dict[str, int]
    tasks: list[dict[str, Any]]


class GptodoTasksResponse(RootModel[GptodoTaskList | GptodoUnavailableResponse]):
    """Workspace task results, or optional-source unavailability."""


class GptodoTaskDetail(BaseModel):
    """A gptodo-serialized task with its Markdown body and stable store key."""

    model_config = {"extra": "allow"}

    key: str
    id: str
    name: str
    store: str
    path: str
    ready: bool
    blocking_reasons: list[str]
    bucket: Bucket
    title: str | None
    body: str


class GptodoTaskResponse(RootModel[GptodoTaskDetail | GptodoUnavailableResponse]):
    """Task details, or optional-source unavailability."""


# ── availability ────────────────────────────────────────────────────


def gptodo_availability() -> tuple[bool, str | None]:
    """Whether the optional gptodo package is importable, and why not if not."""
    try:
        import gptodo.stores
        import gptodo.utils  # noqa: F401
    except ImportError as e:
        # gptodo.stores (named, read-only store overlays) ships in gptodo 0.2.0.
        return False, f"gptodo>=0.2.0 is not installed ({e})"
    return True, None


# ── workspace → store mapping ───────────────────────────────────────


def canonical_workspace(path: str | Path) -> str:
    """Canonical workspace key: expanded, absolute, symlinks resolved."""
    expanded = Path(path).expanduser()
    try:
        return str(expanded.resolve())
    except OSError:
        # Keep inaccessible paths addressable so store probing reports the error.
        return str(expanded.absolute())


def _plugin_config() -> dict[str, Any]:
    cfg = get_config()
    user_cfg = cfg.user.plugin.get(PLUGIN_KEY, {}) if cfg.user else {}
    return user_cfg if isinstance(user_cfg, dict) else {}


def configured_workspaces() -> dict[str, list[tuple[str, Path]]]:
    """Explicit workspace → named stores mappings; relative stores use the workspace."""
    raw = _plugin_config().get("workspaces", {})
    result: dict[str, list[tuple[str, Path]]] = {}
    if not isinstance(raw, dict):
        logger.warning("plugin.gptodo.workspaces must be a table; ignoring")
        return result
    for workspace, stores in raw.items():
        if not isinstance(stores, dict):
            logger.warning(
                "plugin.gptodo.workspaces.%r must map store names to directories",
                workspace,
            )
            continue
        try:
            key = canonical_workspace(workspace)
        except (RuntimeError, ValueError) as e:
            logger.warning("Invalid gptodo workspace %r: %s; skipping", workspace, e)
            continue
        parsed: list[tuple[str, Path]] = []
        for name, directory in stores.items():
            if not isinstance(name, str) or not name or ":" in name:
                logger.warning("Invalid gptodo store name %r; skipping", name)
                continue
            if not isinstance(directory, str) or not directory:
                logger.warning("gptodo store %r needs a directory path", name)
                continue
            try:
                path = Path(directory).expanduser()
                if not path.is_absolute():
                    path = Path(key) / path
                parsed.append((name, Path(canonical_workspace(path))))
            except (RuntimeError, ValueError) as e:
                logger.warning(
                    "Invalid gptodo store path %r: %s; skipping", directory, e
                )
        if key in result:
            logger.warning(
                "Duplicate canonical gptodo workspace %r from %r; "
                "replacing the earlier store mapping",
                key,
                workspace,
            )
        result[key] = parsed
    return result


@dataclass
class WorkspaceStores:
    workspace: str
    stores: list[tuple[str, Path]]
    source: Literal["config", "workspace", "none"]


def resolve_workspace_stores(workspace: str) -> WorkspaceStores:
    """Stores for a workspace: explicit mapping wins, else ``<workspace>/tasks``."""
    key = canonical_workspace(workspace)
    configured = configured_workspaces()
    if key in configured:
        return WorkspaceStores(key, configured[key], "config")
    local = Path(key) / "tasks"
    try:
        exists = stat.S_ISDIR(local.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        exists = False
    except OSError:
        # Preserve the candidate for the loader's explicit per-store error.
        exists = True
    if exists:
        name = (Path(key).name or "tasks").replace(":", "_")
        return WorkspaceStores(key, [(name, local)], "workspace")
    return WorkspaceStores(key, [], "none")


# ── loading (read-only, reuses gptodo) ──────────────────────────────


@dataclass
class StoreResult:
    name: str
    path: Path
    status: StoreStatus
    error: str | None = None
    load_errors: list[dict[str, str]] | None = None
    count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "status": self.status,
            "error": self.error,
            "load_errors": self.load_errors or [],
            "count": self.count,
        }


def _probe_store(name: str, directory: Path) -> StoreResult:
    """Stat explicitly: Path.is_dir suppresses different errors by Python version."""
    try:
        if stat.S_ISDIR(directory.stat().st_mode):
            return StoreResult(name, directory, "ok")
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError as e:
        return StoreResult(name, directory, "error", error=str(e))
    return StoreResult(name, directory, "missing", error="directory not found")


def _store_discovery(name: str, directory: Path) -> dict[str, Any]:
    probe = _probe_store(name, directory)
    return {**probe.to_dict(), "exists": probe.status == "ok"}


def _load_with_universes(stores: list[tuple[str, Path]]) -> list[tuple[Any, Any]]:
    """Merged ``store:id``-keyed tasks, each paired with the dependency universe.

    Uses gptodo's own multi-store loader, so plain dependency ids resolve
    within the owning store, ``store:id`` resolves across stores and archived
    dependencies resolve, exactly as ``gptodo ready``/``next`` do.
    """
    from gptodo.stores import load_store_keyed_tasks

    tasks, universe = load_store_keyed_tasks(stores)
    return [(task, universe) for task in tasks]


def classify(state: str | None, ready: bool, waiting: bool) -> Bucket:
    """Overview bucket for a task, using gptodo's readiness result."""
    if state in ("done", "cancelled"):
        return "closed"
    if waiting:
        return "waiting"
    if state == "waiting":
        return "ready" if ready else "blocked"
    if state == "ready_for_review":
        return "review"
    if state == "active":
        return "active" if ready else "blocked"
    if state in ("todo", "backlog"):
        return "ready" if ready else "blocked"
    return "backlog"


def _split_key(task: Any, store_names: Iterable[str]) -> tuple[str, str]:
    """(store, bare id) for a task from the keyed loader or the fallback."""
    store = getattr(task, "store", None)
    name: str = task.name
    if store and name.startswith(f"{store}:"):
        return store, name[len(store) + 1 :]
    for candidate in store_names:
        if name.startswith(f"{candidate}:"):
            return candidate, name[len(candidate) + 1 :]
    return store or "", name


def _serialize(task: Any, universe: Any, store_names: list[str]) -> dict[str, Any]:
    from gptodo.utils import (
        get_blocking_reasons,
        is_task_ready,
        task_has_waiting_blocker,
        task_to_dict,
    )

    store, bare = _split_key(task, store_names)
    data = task_to_dict(task)
    waiting = bool(task_has_waiting_blocker(task))
    closed = task.state in ("done", "cancelled")
    # Readiness may shell out to git per dependency; closed tasks never need it.
    ready = False if closed else bool(is_task_ready(task, universe))
    data.update(
        {
            "key": f"{store}:{bare}",
            "id": bare,
            "name": bare,
            "store": store,
            "path": str(task.path),
            "ready": ready,
            "blocking_reasons": [] if closed else get_blocking_reasons(task, universe),
            "bucket": classify(task.state, ready, waiting),
            "title": str(task.metadata["title"])
            if task.metadata.get("title")
            else None,
        }
    )
    return data


@dataclass
class WorkspaceTasks:
    workspace: WorkspaceStores
    stores: list[StoreResult]
    tasks: list[dict[str, Any]]
    raw: dict[str, Any]  # key -> TaskInfo, for detail lookups


def load_workspace_tasks(workspace: str, only_key: str | None = None) -> WorkspaceTasks:
    """Load every store of a workspace. Never writes to the stores.

    With ``only_key``, every store is still loaded (dependencies can cross
    tasks) but only that task is serialized.
    """
    from gptodo.utils import load_tasks

    ws = resolve_workspace_stores(workspace)
    results: list[StoreResult] = []
    readable: list[tuple[str, Path]] = []
    for name, directory in ws.stores:
        probe = _probe_store(name, directory)
        if probe.status != "ok":
            results.append(probe)
            continue
        # Probe each store separately so one broken store does not hide the
        # rest, and collect per-file parse errors instead of only logging them.
        errors: list[tuple[Path, str]] = []
        try:
            # glob() can suppress directory permission errors and look empty.
            with os.scandir(directory):
                pass
            load_tasks(directory, errors_out=errors)
            # Parsing can succeed but keyed dependency conversion can fail
            # (for example depends: [7]). Isolate that store before merging.
            _load_with_universes([(name, directory)])
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to read gptodo store %s: %s", directory, e)
            results.append(StoreResult(name, directory, "error", error=str(e)))
            continue
        results.append(
            StoreResult(
                name,
                directory,
                "ok",
                load_errors=[{"path": str(p), "error": msg} for p, msg in errors],
            )
        )
        readable.append((name, directory))

    tasks: list[dict[str, Any]] = []
    raw: dict[str, Any] = {}
    if readable:
        store_names = [n for n, _ in readable]
        counts: dict[str, int] = {}
        for task, universe in _load_with_universes(readable):
            store, bare = _split_key(task, store_names)
            if only_key is not None and f"{store}:{bare}" != only_key:
                continue
            try:
                data = _serialize(task, universe, store_names)
                # Validate with the response encoder while failures are task-local.
                flask.current_app.json.dumps(data, allow_nan=False)
            except Exception as e:
                # Lazy archive dependencies can fail only during readiness.
                # Report the affected task without hiding unrelated work.
                result = next(r for r in results if r.name == store)
                if result.load_errors is None:
                    result.load_errors = []
                result.load_errors.append({"path": str(task.path), "error": str(e)})
                logger.warning("Failed to serialize gptodo task %s: %s", task.path, e)
                if only_key is not None:
                    raise
                continue
            counts[store] = counts.get(store, 0) + 1
            tasks.append(data)
            raw[data["key"]] = task
        for r in results:
            if r.status == "ok":
                r.count = counts.get(r.name, 0)
    return WorkspaceTasks(ws, results, tasks, raw)


def overview(tasks: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = dict.fromkeys((*OVERVIEW_BUCKETS, "closed"), 0)
    for t in tasks:
        counts[t["bucket"]] = counts.get(t["bucket"], 0) + 1
    return counts


def _source_state(ws: WorkspaceTasks) -> str:
    """Overall source state: unconfigured | error | empty | ok."""
    if not ws.workspace.stores:
        return "unconfigured"
    if not any(s.status == "ok" for s in ws.stores):
        return "error"
    if ws.tasks:
        return "ok"
    return (
        "error"
        if any(s.status != "ok" or s.load_errors for s in ws.stores)
        else "empty"
    )


# ── API ─────────────────────────────────────────────────────────────


def _unavailable(reason: str | None):
    return flask.jsonify({"available": False, "reason": reason, "state": "unavailable"})


def _workspace_arg() -> str | None:
    # Only reject blank input: a path may legitimately end in whitespace, and
    # stripping it would resolve to a different (unspaced) directory.
    workspace = flask.request.args.get("workspace", "")
    if not workspace.strip() or "\x00" in workspace:
        return None
    try:
        if not Path(workspace).expanduser().is_absolute():
            return None
    except (RuntimeError, ValueError):
        return None
    return workspace


def _load_error_for_key(ws: WorkspaceTasks, key: str) -> str | None:
    """Return a recorded file or owning-store error instead of implying absence."""
    for result in ws.stores:
        if result.status != "ok" and key.startswith(f"{result.name}:"):
            return result.error
        for err in result.load_errors or []:
            if f"{result.name}:{Path(err['path']).stem}" == key:
                return err["error"]
    return None


@gptodo_api.route("/api/v2/gptodo/status")
@require_auth
@api_doc_simple(responses={200: GptodoStatusResponse}, tags=["gptodo"])
def api_gptodo_status() -> flask.Response:
    """Report whether the gptodo source is available and which workspaces it knows.

    ``workspaces`` lists explicitly configured mappings so task-only workspaces
    are discoverable even without any sessions.
    """
    available, reason = gptodo_availability()
    workspaces = [
        {
            "workspace": workspace,
            "source": "config",
            "stores": [_store_discovery(name, path) for name, path in stores],
        }
        for workspace, stores in sorted(configured_workspaces().items())
    ]
    return flask.jsonify(
        {
            "available": available,
            "reason": reason,
            "read_only": True,
            "workspaces": workspaces,
        }
    )


@gptodo_api.route("/api/v2/gptodo/tasks")
@require_auth
@api_doc_simple(
    responses={200: GptodoTasksResponse, 400: ErrorResponse, 500: ErrorResponse},
    parameters=[
        {
            "name": "workspace",
            "in": "query",
            "required": True,
            "schema": {"type": "string"},
            "description": "Absolute workspace path; not a filesystem sandbox",
        }
    ],
    tags=["gptodo"],
)
def api_gptodo_tasks() -> flask.Response | tuple[flask.Response, int]:
    """List gptodo tasks for ``?workspace=<absolute path>`` with an overview.

    Response ``state`` is one of ``unavailable`` (gptodo not installed),
    ``unconfigured`` (no store for this workspace), ``error`` (no store
    readable or no tasks could be returned due to load errors), ``empty`` or
    ``ok``. Task bodies are omitted; fetch details
    from ``/api/v2/gptodo/task``.
    """
    available, reason = gptodo_availability()
    if not available:
        return _unavailable(reason)
    workspace = _workspace_arg()
    if workspace is None:
        return flask.jsonify({"error": "workspace must be an absolute path"}), 400
    try:
        ws = load_workspace_tasks(workspace)
    except Exception as e:
        logger.exception("Error loading gptodo tasks for %s", workspace)
        return flask.jsonify({"error": f"Error loading gptodo tasks: {e}"}), 500
    return flask.jsonify(
        {
            "available": True,
            "state": _source_state(ws),
            "workspace": ws.workspace.workspace,
            "mapping_source": ws.workspace.source,
            "stores": [s.to_dict() for s in ws.stores],
            "overview": overview(ws.tasks),
            "tasks": ws.tasks,
        }
    )


@gptodo_api.route("/api/v2/gptodo/task")
@require_auth
@api_doc_simple(
    responses={
        200: GptodoTaskResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    parameters=[
        {
            "name": "workspace",
            "in": "query",
            "required": True,
            "schema": {"type": "string"},
            "description": "Absolute workspace path; not a filesystem sandbox",
        },
        {
            "name": "key",
            "in": "query",
            "required": True,
            "schema": {"type": "string"},
            "description": "Task key in store:id form",
        },
    ],
    tags=["gptodo"],
)
def api_gptodo_task() -> flask.Response | tuple[flask.Response, int]:
    """Details of one task: ``?workspace=<path>&key=<store>:<id>``.

    The key selects a loaded task, never an arbitrary file path. The workspace
    is caller-selected and may use either configured stores or its own tasks/
    directory; this lookup does not restrict filesystem access to an allowlist
    of workspaces. Authentication and the server process's permissions remain
    the access boundary.
    """
    available, reason = gptodo_availability()
    if not available:
        return _unavailable(reason)
    workspace = _workspace_arg()
    key = flask.request.args.get("key", "")
    if workspace is None or ":" not in key:
        return flask.jsonify(
            {"error": "workspace (absolute path) and key (store:id) are required"}
        ), 400
    try:
        ws = load_workspace_tasks(workspace, only_key=key)
        task = ws.raw.get(key)
        if task is None:
            if error := _load_error_for_key(ws, key):
                return flask.jsonify(
                    {"error": f"Error loading gptodo task: {error}"}
                ), 500
            return flask.jsonify({"error": f"Task {key!r} not found"}), 404
        from gptodo.utils import load_task

        post, _ = load_task(Path(task.path))
        return flask.jsonify({**ws.tasks[0], "body": post.content})
    except Exception as e:
        logger.exception("Error loading gptodo task %s", key)
        return flask.jsonify({"error": f"Error loading gptodo task: {e}"}), 500
