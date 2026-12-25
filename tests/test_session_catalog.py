"""Tests for the unified native + external session catalog (gptme/gptme#5693)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    from flask.testing import FlaskClient

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.external_sessions import ExternalSessionProviderStatus
from gptme.server.session_catalog import (
    UNKNOWN,
    AttributionConfig,
    CatalogFilters,
    ExternalScanCache,
    ExternalSessionInput,
    NativeSessionInput,
    build_catalog,
    query_catalog,
)


def _native(conv_id: str, workspace: str | None, *, agent=None, modified=100.0):
    return NativeSessionInput(
        id=conv_id,
        name=conv_id,
        workspace=workspace,
        agent_name=agent,
        agent_path=f"/agents/{agent}" if agent else None,
        model=None,
        created=modified - 10,
        modified=modified,
    )


def _conv(conv_id: str, *, modified: float) -> SimpleNamespace:
    """A stand-in for the ``ConversationMeta`` rows the endpoint scans."""
    return SimpleNamespace(
        **vars(_native(conv_id, None, modified=modified)), messages=1
    )


def _external(ext_id: str, harness: str, session_id: str, project: str | None, ts):
    return ExternalSessionInput(
        id=ext_id,
        session_id=session_id,
        harness=harness,
        session_name=None,
        project=project,
        model=None,
        started_at=ts,
        last_activity=ts,
    )


# One persona across two workspaces and three harnesses, plus unattributed rows.
NATIVE = [
    _native("conv-a", "/work/alpha", agent="bob", modified=1_000.0),
    _native("conv-b", "/work/beta", agent="bob", modified=2_000.0),
    _native("conv-c", None, modified=3_000.0),
]
EXTERNAL = [
    _external("e1", "claude-code", "cc-1", "/work/alpha", "1970-01-01T01:00:00+00:00"),
    _external("e2", "codex", "cx-1", "/work/beta/sub", "1970-01-01T02:00:00+00:00"),
    _external("e3", "agy", "agy-1", None, "1970-01-01T00:10:00+00:00"),
    # Same gptme conversation discovered externally: must be deduplicated.
    _external("e4", "gptme", "conv-a", "/work/alpha", "1970-01-01T00:20:00+00:00"),
]


def test_source_identity_and_routes_are_separate():
    rows = build_catalog(NATIVE, EXTERNAL)
    by_key = {r.source_key: r for r in rows}
    assert set(by_key) == {
        "gptme:conv-a",
        "gptme:conv-b",
        "gptme:conv-c",
        "claude-code:cc-1",
        "codex:cx-1",
        "agy:agy-1",
    }
    cc = by_key["claude-code:cc-1"].to_dict()
    assert cc["source"] == {
        "key": "claude-code:cc-1",
        "harness": "claude-code",
        "session_id": "cc-1",
    }
    assert cc["route"] == {"kind": "external", "id": "e1"}
    assert by_key["gptme:conv-a"].to_dict()["route"] == {
        "kind": "native",
        "id": "conv-a",
    }


def test_native_gptme_sessions_are_not_duplicated():
    rows = build_catalog(NATIVE, EXTERNAL)
    assert [r.kind for r in rows if r.source_session_id == "conv-a"] == ["native"]


def test_attribution_keeps_unknown_explicit_without_defaults():
    rows = {r.source_key: r for r in build_catalog(NATIVE, EXTERNAL)}
    assert rows["gptme:conv-a"].agent_source == "metadata"
    assert rows["gptme:conv-c"].agent_source == "unknown"
    assert rows["gptme:conv-c"].agent_key == UNKNOWN
    assert rows["claude-code:cc-1"].agent_source == "unknown"
    assert rows["agy:agy-1"].workspace is None
    assert rows["agy:agy-1"].workspace_source == "unknown"


def test_default_agent_fills_gaps_but_never_relabels_metadata():
    attribution = AttributionConfig(default_agent="alice")
    rows = {
        r.source_key: r
        for r in build_catalog(NATIVE, EXTERNAL, attribution=attribution)
    }
    assert rows["gptme:conv-a"].agent_name == "bob"
    assert rows["gptme:conv-a"].agent_source == "metadata"
    assert rows["gptme:conv-c"].agent_name == "alice"
    assert rows["gptme:conv-c"].agent_source == "default"
    assert rows["codex:cx-1"].agent_name == "alice"
    assert rows["codex:cx-1"].agent_source == "default"


def test_workspace_override_maps_subdirectories_to_project(tmp_path: Path):
    attribution = AttributionConfig(workspace_overrides={"/work/beta": "/work/beta"})
    rows = {
        r.source_key: r
        for r in build_catalog(NATIVE, EXTERNAL, attribution=attribution)
    }
    assert rows["codex:cx-1"].workspace == str(Path("/work/beta").resolve())
    assert rows["codex:cx-1"].workspace_source == "override"
    # Longest prefix wins; non-matching rows keep recorded metadata.
    attribution = AttributionConfig(
        workspace_overrides={"/work": "/elsewhere", "/work/beta/sub": "/work/beta"}
    )
    rows = {
        r.source_key: r
        for r in build_catalog(NATIVE, EXTERNAL, attribution=attribution)
    }
    assert rows["codex:cx-1"].workspace == str(Path("/work/beta").resolve())
    assert rows["claude-code:cc-1"].workspace == str(Path("/elsewhere").resolve())


def test_runtime_state_requires_live_evidence():
    rows = {
        r.source_key: r
        for r in build_catalog(
            NATIVE, EXTERNAL, live_states={"conv-b": "running", "conv-a": "idle"}
        )
    }
    assert rows["gptme:conv-b"].runtime_state == "running"
    assert rows["gptme:conv-a"].runtime_state == "idle"
    assert rows["gptme:conv-c"].runtime_state == "unknown"
    # Recent external transcripts are never presumed running.
    assert {rows[k].runtime_state for k in ("claude-code:cc-1", "codex:cx-1")} == {
        "unknown"
    }


def test_external_runtime_state_from_session_adapters():
    rows = {
        r.source_key: r
        for r in build_catalog(
            NATIVE,
            EXTERNAL,
            external_live_states={"claude-code:cc-1": "running", "codex:other": "idle"},
        )
    }
    # Only sessions an adapter reports as live get a state; the rest stay unknown.
    assert rows["claude-code:cc-1"].runtime_state == "running"
    assert rows["codex:cx-1"].runtime_state == "unknown"


def test_filters_counts_and_pagination_cover_inventory_not_page():
    attribution = AttributionConfig(workspace_overrides={"/work/beta": "/work/beta"})
    rows = build_catalog(NATIVE, EXTERNAL, attribution=attribution)
    beta = str(Path("/work/beta").resolve())

    page1 = query_catalog(rows, CatalogFilters(workspace=beta), offset=0, limit=1)
    page2 = query_catalog(rows, CatalogFilters(workspace=beta), offset=1, limit=1)
    assert page1["total"] == page2["total"] == 2
    keys = [s["source"]["key"] for s in page1["sessions"] + page2["sessions"]]
    assert sorted(keys) == ["codex:cx-1", "gptme:conv-b"]
    # Workspace facet ignores its own filter so sibling workspaces stay visible.
    assert page1["facets"]["workspace"][beta] == 2
    assert page1["facets"]["workspace"][UNKNOWN] == 2
    assert page1["facets"]["harness"] == {"gptme": 1, "codex": 1}

    unknown_ws = query_catalog(rows, CatalogFilters(workspace=UNKNOWN))
    assert {s["source"]["key"] for s in unknown_ws["sessions"]} == {
        "gptme:conv-c",
        "agy:agy-1",
    }

    bob = query_catalog(rows, CatalogFilters(agent="bob"))
    assert bob["total"] == 2
    assert len(bob["facets"]["workspace"]) == 2
    assert query_catalog(rows, CatalogFilters(agent="/agents/bob"))["total"] == 2
    assert query_catalog(rows, CatalogFilters(agent=UNKNOWN))["total"] == 4
    assert query_catalog(rows, CatalogFilters(harness="agy"))["total"] == 1
    assert query_catalog(rows, CatalogFilters(kind="external"))["total"] == 3


# ---------------------------------------------------------------------------
# HTTP endpoint
# ---------------------------------------------------------------------------


@dataclass
class _FakeItem:
    id: str
    session_id: str
    harness: str
    project: str | None
    last_activity: str
    session_name: str | None = None
    model: str | None = None
    started_at: str | None = None


@dataclass
class _FakeProvider:
    items: list = field(default_factory=list)
    fail: bool = False

    def list_sessions(self, limit: int = 100, days: int = 30):
        if self.fail:
            raise RuntimeError("scan exploded")
        from gptme.server.external_sessions import SessionScan

        result: SessionScan[_FakeItem] = SessionScan()
        result.extend(self.items[:limit])
        result.truncated = len(self.items) > limit
        return result


@pytest.fixture(autouse=True)
def _fresh_scan_cache(monkeypatch):
    # The endpoint caches the external scan and the conversation list
    # process-wide; isolate each test.
    from gptme.server.api_v2 import _invalidate_conversations_cache

    monkeypatch.setattr("gptme.server.api_v2._session_catalog_scan_cache", None)
    _invalidate_conversations_cache()
    yield
    _invalidate_conversations_cache()


def _use_provider(monkeypatch, provider):
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider", lambda: provider
    )


def test_endpoint_lists_external_sessions_with_provider_status(
    client: FlaskClient, monkeypatch
):
    from datetime import datetime, timezone

    now = datetime.now(tz=timezone.utc).isoformat()
    provider = _FakeProvider(
        [
            _FakeItem("e1", "cc-1", "claude-code", "/work/alpha", now),
            _FakeItem("e2", "agy-1", "agy", None, now),
        ]
    )
    _use_provider(monkeypatch, provider)
    resp = client.get("/api/v2/session-catalog?kind=external&limit=1")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["total"] == 2
    assert len(data["sessions"]) == 1
    assert data["facets"]["harness"] == {"claude-code": 1, "agy": 1}
    assert data["providers"][0]["status"] == "available"

    resp = client.get("/api/v2/session-catalog?harness=agy")
    data = resp.get_json()
    assert [s["source"]["key"] for s in data["sessions"]] == ["agy:agy-1"]
    assert data["sessions"][0]["workspace"] == {"path": None, "source": "unknown"}


def test_endpoint_distinguishes_missing_provider_from_empty_history(
    client: FlaskClient, monkeypatch
):
    _use_provider(monkeypatch, None)
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider_status",
        lambda: ExternalSessionProviderStatus(
            None, reason="import_failed", diagnostics=["missing module 'yaml'"]
        ),
    )
    data = client.get("/api/v2/session-catalog?kind=external").get_json()
    assert data["total"] == 0
    assert data["providers"][0]["status"] == "unavailable"
    assert data["providers"][0]["reason"] == "import_failed"

    _use_provider(monkeypatch, _FakeProvider(fail=True))
    data = client.get("/api/v2/session-catalog?kind=external").get_json()
    assert data["providers"][0]["status"] == "error"

    _use_provider(monkeypatch, _FakeProvider())
    data = client.get("/api/v2/session-catalog?kind=external").get_json()
    assert data["total"] == 0
    assert data["providers"][0]["status"] == "available"


def test_endpoint_refresh_reprobes_a_cached_failed_detection(
    client: FlaskClient, monkeypatch
):
    """An install is detected before the cached failure expires only on refresh."""
    from types import SimpleNamespace

    from gptme.server import external_sessions

    # Keep real detection, lookup and reset; simulate installing the Python
    # provider while freezing the clock inside the failed-detection TTL.
    monkeypatch.setattr(external_sessions, "_status_cache", None)
    monkeypatch.setattr(
        external_sessions, "time", SimpleNamespace(monotonic=lambda: 1000.0)
    )
    monkeypatch.setattr(external_sessions.shutil, "which", lambda _: None)
    installed = False
    detections = 0

    def construct_provider() -> _FakeProvider:
        nonlocal detections
        detections += 1
        if not installed:
            raise ModuleNotFoundError(name="gptme_sessions")
        return _FakeProvider()

    monkeypatch.setattr(
        external_sessions, "ExternalSessionProvider", construct_provider
    )
    url = "/api/v2/session-catalog?kind=external"
    missing = client.get(url).get_json()["providers"][0]
    assert missing["status"] == "unavailable"
    assert missing["reason"] == "not_installed"
    assert detections == 1

    installed = True
    assert client.get(url).get_json()["providers"][0]["status"] == "unavailable"
    assert detections == 1  # ordinary requests reuse the failed detection

    recovered = client.get(f"{url}&refresh=1").get_json()["providers"][0]
    assert recovered["status"] == "available"
    assert recovered["reason"] is None
    assert detections == 2
    assert client.get(url).get_json()["providers"][0]["status"] == "available"
    assert detections == 2


@pytest.mark.parametrize(
    "query", ["limit=0", "offset=-1", "days=0", "limit=abc", "days=1.5"]
)
def test_endpoint_rejects_invalid_paging(client: FlaskClient, monkeypatch, query):
    _use_provider(monkeypatch, None)
    assert client.get(f"/api/v2/session-catalog?{query}").status_code == 400


@pytest.mark.parametrize(("count", "truncated"), [(1, False), (2, False), (3, True)])
def test_endpoint_flags_truncated_external_scan(
    client: FlaskClient, monkeypatch, count, truncated
):
    from datetime import datetime, timezone

    now = datetime.now(tz=timezone.utc).isoformat()
    monkeypatch.setattr("gptme.server.api_v2._SESSION_CATALOG_EXTERNAL_CAP", 2)
    items = [
        _FakeItem(f"e{i}", f"cc-{i}", "claude-code", None, now) for i in range(count)
    ]
    _use_provider(monkeypatch, _FakeProvider(items))
    data = client.get("/api/v2/session-catalog?kind=external").get_json()
    assert data["total"] == min(count, 2)
    assert data["providers"][0]["truncated"] is truncated


@pytest.mark.parametrize("output", [None, "not json", '{"sessions": null}'])
@pytest.mark.parametrize("route", ["list", "transcript", "steer"])
def test_existing_external_routes_handle_cli_discovery_failure(
    client: FlaskClient, monkeypatch, route, output
):
    from gptme.server.external_sessions import CLIExternalSessionProvider

    provider = CLIExternalSessionProvider()
    monkeypatch.setattr(provider, "_run_cli", lambda *a, **kw: output)
    _use_provider(monkeypatch, provider)
    if route == "list":
        response = client.get("/api/v2/external-sessions")
    elif route == "transcript":
        response = client.get("/api/v2/external-sessions/test-id")
    else:
        response = client.post(
            "/api/v2/external-sessions/test-id/steer", json={"message": "hello"}
        )
    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "scan_failed"


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _Scanner:
    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_background_read_does_not_wait_for_inflight_scan() -> None:
    from threading import Event

    started, release = Event(), Event()
    cache: ExternalScanCache[str] = ExternalScanCache()
    owner = object()

    def scan() -> list[str]:
        started.set()
        assert release.wait(5)
        return ["complete"]

    try:
        assert cache.get(owner, 7, scan, background=True)[1]["loading"]
        assert started.wait(5)
        assert cache.get(owner, 7, scan, background=True)[1]["loading"]
    finally:
        release.set()
    # A legacy caller joins the same scan and sees the full inventory.
    assert cache.get(owner, 7, lambda: ["duplicate"])[0] == ["complete"]


def test_background_spawn_failure_releases_window_and_capacity() -> None:
    pending: list[Callable[[], None]] = []
    attempts = 0

    def spawn(fn: Callable[[], None]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("no worker available")
        pending.append(fn)

    cache: ExternalScanCache[str] = ExternalScanCache(spawn=spawn)
    owner = object()
    scan = _Scanner(["week"], ["month"])
    with pytest.raises(RuntimeError, match="no worker"):
        cache.get(owner, 7, scan, background=True)
    for days in (7, 30):
        assert cache.get(owner, days, scan, background=True)[1]["loading"]
    assert len(pending) == 2
    for run in pending:
        run()
    assert cache.get(owner, 7, scan)[0] == ["week"]
    assert cache.get(owner, 30, scan)[0] == ["month"]


@pytest.mark.parametrize("background", [True, False])
def test_rechecks_after_another_request_populates_window(
    monkeypatch: pytest.MonkeyPatch,
    background: bool,
) -> None:
    cache: ExternalScanCache[str] = ExternalScanCache()
    owner = object()
    scan = _Scanner(["fresh"])
    original = cache._current

    def race(provider: object, days: int) -> None:
        # Simulate a miss observed just before the other request published.
        monkeypatch.setattr(cache, "_current", original)

    cache.get(owner, 7, scan)
    monkeypatch.setattr(cache, "_current", race)
    items, meta = cache.get(owner, 7, scan, background=background)
    assert items == ["fresh"] and meta["cached"]
    assert not cache._scan_locks[7].locked()
    assert scan.calls == 1


def test_failed_scan_retries_exactly_one_ttl_after_failure() -> None:
    clock = _Clock()
    pending: list[Callable[[], None]] = []
    cache: ExternalScanCache[str] = ExternalScanCache(
        clock=clock, ttl=60, spawn=pending.append
    )
    owner = object()
    scan = _Scanner(OSError("offline"), ["recovered"])
    cache.get(owner, 7, scan, background=True)
    clock.now += 10  # Time spent scanning does not count toward the backoff.
    pending.pop()()
    clock.now += 59
    assert cache.get(owner, 7, scan, background=True)[1]["refresh_error"] == "OSError"
    assert not pending
    clock.now += 1
    assert cache.get(owner, 7, scan, background=True)[1]["loading"]
    pending.pop()()
    assert cache.get(owner, 7, scan, background=True)[0] == ["recovered"]


def test_queued_foreground_requests_share_cold_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock

    started, queued, release = Event(), Event(), Event()
    lock = Lock()

    class ObservedLock:
        def __enter__(self) -> None:
            if lock.locked():
                queued.set()
            lock.acquire()

        def __exit__(self, *_exc: object) -> None:
            lock.release()

    cache: ExternalScanCache[str] = ExternalScanCache()
    monkeypatch.setitem(cache._scan_locks, 7, ObservedLock())
    owner = object()
    scan = _Scanner(OSError("offline"), ["duplicate"])

    def blocked_scan() -> list[str]:
        started.set()
        assert release.wait(5)
        return scan()

    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(cache.get, owner, 7, blocked_scan)
        try:
            assert started.wait(5)
            second = workers.submit(cache.get, owner, 7, scan)
            assert queued.wait(5)
        finally:
            release.set()

        with pytest.raises(OSError, match="offline"):
            first.result(timeout=5)
        items, meta = second.result(timeout=5)

    assert items == []
    assert meta["refresh_error"] == "OSError"
    assert scan.calls == 1
    assert cache.get(object(), 7, scan)[0] == ["duplicate"]


def test_failed_scan_does_not_delay_a_new_provider() -> None:
    cache: ExternalScanCache[str] = ExternalScanCache(spawn=lambda fn: fn())
    scan = _Scanner(RuntimeError("failed"), ["fresh"])
    previous, current = object(), object()
    cache.get(previous, 7, scan, background=True)
    assert cache.get(previous, 7, scan, background=True)[1]["refresh_error"]
    assert cache.get(current, 7, scan, background=True)[1]["loading"]
    assert cache.get(current, 7, scan, background=True)[0] == ["fresh"]
    assert scan.calls == 2


def test_clear_allows_retry_after_failed_background_scan() -> None:
    cache: ExternalScanCache[str] = ExternalScanCache(spawn=lambda fn: fn())
    owner = object()
    scan = _Scanner(RuntimeError("failed"), ["recovered"])
    cache.get(owner, 7, scan, background=True)
    assert cache.get(owner, 7, scan, background=True)[1]["refresh_error"]
    cache.clear()
    cache.get(owner, 7, scan, background=True)
    assert cache.get(owner, 7, scan, background=True)[0] == ["recovered"]


def test_background_windows_share_scans_and_bound_workers() -> None:
    pending: list[Callable[[], None]] = []
    cache: ExternalScanCache[str] = ExternalScanCache(spawn=pending.append)
    owner = object()
    scan = _Scanner(["week"], ["month"], ["quarter"])
    for days in (7, 7, 30, 90):
        rows, meta = cache.get(owner, days, scan, background=True)
        assert not rows and meta["loading"]
    assert len(pending) == 2 and scan.calls == 0
    pending.pop(0)()
    assert cache.get(owner, 7, scan)[0] == ["week"]
    assert cache.get(owner, 90, scan, background=True)[1]["loading"]
    assert len(pending) == 2
    for run in pending:
        run()
    assert cache.get(owner, 30, scan, background=True)[0] == ["month"]
    assert cache.get(owner, 90, scan, background=True)[0] == ["quarter"]
    assert scan.calls == 3


def test_background_catalog_keeps_native_rows_and_recovers(
    client: FlaskClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timezone

    pending: list[Callable[[], None]] = []
    clock = _Clock()
    cache: ExternalScanCache[ExternalSessionInput] = ExternalScanCache(
        clock=clock, ttl=60, spawn=pending.append
    )
    monkeypatch.setattr("gptme.server.api_v2._session_catalog_scan_cache", cache)
    now = datetime.now(timezone.utc)
    provider = _FakeProvider(
        [_FakeItem("e", "cc", "claude-code", None, now.isoformat())]
    )
    _use_provider(monkeypatch, provider)
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_conversations",
        lambda **kw: [_conv("active", modified=now.timestamp())],
    )
    url = "/api/v2/session-catalog?background=true"
    data = client.get(url).get_json()
    assert [s["source"]["key"] for s in data["sessions"]] == ["gptme:active"]
    assert data["providers"][0]["scan"]["loading"]
    provider.fail = True
    pending.pop()()
    for _ in range(2):
        info = client.get(url).get_json()["providers"][0]
        assert info["status"] == "error" and info["reason"] == "RuntimeError"
        assert not info["scan"]["loading"]
    assert not pending
    provider.fail = False
    clock.now += 61
    assert client.get(url).get_json()["providers"][0]["scan"]["loading"]
    pending.pop()()
    data = client.get(url).get_json()
    assert data["total"] == 2
    assert data["providers"][0]["scan"]["cached"]


def test_scan_cache_serves_fresh_scan_without_rescanning():
    clock = _Clock()
    cache: ExternalScanCache[str] = ExternalScanCache(ttl=60, clock=clock)
    owner = object()
    scan = _Scanner(["a"])

    items, meta = cache.get(owner, 7, scan)
    assert items == ["a"]
    assert meta["cached"] is False and meta["stale"] is False

    clock.now += 30
    items, meta = cache.get(owner, 7, scan)
    assert items == ["a"]
    assert meta == {
        "cached": True,
        "age_seconds": 30.0,
        "stale": False,
        "refreshing": False,
        "refresh_error": None,
        "errors": [],
        "truncated": False,
    }
    assert scan.calls == 1


def test_scan_cache_returns_stale_and_refreshes_once_in_background():
    clock = _Clock()
    spawned: list = []
    cache: ExternalScanCache[str] = ExternalScanCache(
        ttl=60, clock=clock, spawn=spawned.append
    )
    owner = object()
    scan = _Scanner(["old"], ["new"])
    cache.get(owner, 7, scan)

    clock.now += 61
    items, meta = cache.get(owner, 7, scan)
    assert items == ["old"]
    assert meta["stale"] is True and meta["refreshing"] is True
    # A second stale read does not start a second refresh.
    cache.get(owner, 7, scan)
    assert len(spawned) == 1

    spawned[0]()
    items, meta = cache.get(owner, 7, scan)
    assert items == ["new"]
    assert meta["stale"] is False and meta["refreshing"] is False
    assert scan.calls == 2


def test_scan_cache_recovers_from_refresh_spawn_failure() -> None:
    clock = _Clock()
    attempts = 0

    def spawn(fn: Callable[[], None]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("cannot start thread")
        fn()

    cache: ExternalScanCache[str] = ExternalScanCache(ttl=60, clock=clock, spawn=spawn)
    owner = object()
    scan = _Scanner(["old"], ["new"])
    cache.get(owner, 7, scan)
    clock.now += 60
    items, meta = cache.get(owner, 7, scan)
    assert items == ["old"] and meta["stale"]
    assert not meta["refreshing"] and meta["refresh_error"] == "RuntimeError"
    clock.now += 59
    cache.get(owner, 7, scan)
    assert attempts == 1
    clock.now += 1
    cache.get(owner, 7, scan)
    items, meta = cache.get(owner, 7, scan)
    assert items == ["new"] and meta["refresh_error"] is None
    assert attempts == 2


@pytest.mark.parametrize("failed", [False, True])
def test_scan_cache_discards_superseded_refresh(failed: bool) -> None:
    clock = _Clock()
    pending: list[Callable[[], None]] = []
    cache: ExternalScanCache[str] = ExternalScanCache(
        ttl=60, clock=clock, spawn=pending.append
    )
    owner = object()
    scan = _Scanner(
        ["old"], ["replacement"], RuntimeError("obsolete") if failed else ["late"]
    )
    cache.get(owner, 7, scan)
    clock.now += 60
    cache.get(owner, 7, scan)
    cache.clear()
    cache.get(owner, 7, scan)
    pending.pop()()
    items, meta = cache.get(owner, 7, scan)
    assert items == ["replacement"]
    assert meta["refresh_error"] is None


def test_scan_cache_keeps_previous_scan_when_refresh_fails():
    clock = _Clock()
    cache: ExternalScanCache[str] = ExternalScanCache(
        ttl=60, clock=clock, spawn=lambda fn: fn()
    )
    owner = object()
    scan = _Scanner(["old"], RuntimeError("disk gone"), ["new"])
    cache.get(owner, 7, scan)

    clock.now += 61
    cache.get(owner, 7, scan)  # inline refresh fails
    items, meta = cache.get(owner, 7, scan)
    assert items == ["old"]
    assert meta["refresh_error"] == "RuntimeError"
    assert meta["refreshing"] is False

    clock.now += 30  # still stale, but failed refreshes back off for a ttl
    cache.get(owner, 7, scan)
    assert scan.calls == 2

    clock.now += 31
    cache.get(owner, 7, scan)
    items, meta = cache.get(owner, 7, scan)
    assert items == ["new"] and meta["refresh_error"] is None


def test_foreground_cold_failure_is_shared_until_retry() -> None:
    clock = _Clock()
    pending: list[Callable[[], None]] = []
    cache: ExternalScanCache[str] = ExternalScanCache(
        clock=clock, ttl=60, spawn=pending.append
    )
    owner = object()
    scan = _Scanner(OSError("offline"), ["recovered"])

    with pytest.raises(OSError, match="offline"):
        cache.get(owner, 7, scan)

    clock.now += 59
    for background in (False, True):
        items, meta = cache.get(owner, 7, scan, background=background)
        assert items == []
        assert meta["refresh_error"] == "OSError"
        assert not meta["loading"]
    assert scan.calls == 1
    assert not pending

    clock.now += 1
    items, meta = cache.get(owner, 7, scan)
    assert items == ["recovered"]
    assert meta["refresh_error"] is None
    assert scan.calls == 2


def test_scan_cache_isolates_windows_and_providers():
    cache: ExternalScanCache[str] = ExternalScanCache(ttl=60, clock=_Clock())
    first, second = object(), object()
    cache.get(first, 7, _Scanner(["week"]))
    assert cache.get(first, 30, _Scanner(["month"]))[0] == ["month"]
    # A swapped provider never sees the previous provider's scan.
    assert cache.get(second, 7, _Scanner(["other"]))[0] == ["other"]


def test_scan_cache_single_flight_for_concurrent_first_requests():
    import threading

    cache: ExternalScanCache[str] = ExternalScanCache(ttl=60)
    owner = object()
    started = threading.Event()
    release = threading.Event()
    calls = 0

    def slow_scan():
        nonlocal calls
        calls += 1
        started.set()
        release.wait(5)
        return ["x"]

    results: list = []
    threads = [
        threading.Thread(target=lambda: results.append(cache.get(owner, 7, slow_scan)))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    assert started.wait(5)
    release.set()
    for t in threads:
        t.join(5)
    assert calls == 1
    assert [items for items, _ in results] == [["x"]] * 4
    assert sum(1 for _, meta in results if not meta["cached"]) == 1


def test_endpoint_reuses_external_scan_and_reports_freshness(
    client: FlaskClient, monkeypatch
):
    from datetime import datetime, timezone

    now = datetime.now(tz=timezone.utc).isoformat()

    class _CountingProvider(_FakeProvider):
        calls = 0

        def list_sessions(self, limit: int = 100, days: int = 30):
            type(self).calls += 1
            return super().list_sessions(limit=limit, days=days)

    _use_provider(
        monkeypatch,
        _CountingProvider([_FakeItem("e1", "cc-1", "claude-code", None, now)]),
    )
    first = client.get("/api/v2/session-catalog?kind=external").get_json()
    second = client.get("/api/v2/session-catalog?harness=claude-code").get_json()
    assert _CountingProvider.calls == 1
    assert first["providers"][0]["scan"]["cached"] is False
    assert second["providers"][0]["scan"]["cached"] is True
    assert second["total"] == 1


@pytest.mark.parametrize(
    "output", [None, "", "not json", "{}", "[]", '{"sessions": null}']
)
def test_endpoint_reports_cli_discovery_failure_without_dropping_native(
    client: FlaskClient, monkeypatch, output
):
    from datetime import datetime, timezone

    from gptme.server.external_sessions import CLIExternalSessionProvider

    provider = CLIExternalSessionProvider()
    monkeypatch.setattr(provider, "_run_cli", lambda *a, **kw: output)
    _use_provider(monkeypatch, provider)
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_conversations",
        lambda **kw: [_conv("active", modified=datetime.now(timezone.utc).timestamp())],
    )
    for _ in range(2):
        data = client.get("/api/v2/session-catalog").get_json()
        assert data["providers"][0]["status"] == "error"
        assert data["providers"][0]["scan"] is None
        assert data["providers"][0]["reason"]
        assert [s["source"]["key"] for s in data["sessions"]] == ["gptme:active"]


@pytest.mark.parametrize("activity", ["tools", "command"])
def test_endpoint_counts_executing_tools_as_running(
    client: FlaskClient, monkeypatch, activity
):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from gptme.server.session_models import SessionManager

    _use_provider(monkeypatch, _FakeProvider())
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_conversations",
        lambda **kw: [_conv("active", modified=datetime.now(timezone.utc).timestamp())],
    )
    command_active = activity == "command"
    monkeypatch.setattr(
        SessionManager, "command_is_active", lambda conv_id: command_active
    )
    working = SimpleNamespace(
        conversation_id="active",
        generating=False,
        _executing_tools={"tool"} if activity == "tools" else set(),
    )
    idle = SimpleNamespace(
        conversation_id="active", generating=False, _executing_tools=set()
    )
    monkeypatch.setattr(
        SessionManager,
        "get_all_sessions",
        lambda: [("worker", working), ("idle", idle)],
    )
    data = client.get("/api/v2/session-catalog").get_json()
    assert data["sessions"][0]["runtime_state"] == "running"
    working._executing_tools.clear()
    command_active = False
    assert (
        client.get("/api/v2/session-catalog").get_json()["sessions"][0]["runtime_state"]
        == "idle"
    )


def test_scan_cache_initialization_is_single_flight(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from gptme.server.api_v2 import _get_session_catalog_scan_cache

    calls = []
    ready = threading.Barrier(4)

    def construct():
        calls.append(1)
        time.sleep(0.05)
        return ExternalScanCache()

    monkeypatch.setattr("gptme.server.session_catalog.ExternalScanCache", construct)

    def get_cache():
        ready.wait(timeout=5)
        return _get_session_catalog_scan_cache()

    with ThreadPoolExecutor(max_workers=4) as pool:
        caches = list(pool.map(lambda _: get_cache(), range(4)))
    assert len(calls) == 1
    assert all(cache is caches[0] for cache in caches)


@pytest.mark.parametrize(
    "timestamp",
    ["1970-01-01T00:30:00-01:00", "1970-01-01T01:30:00Z", "1970-01-01T01:30:00"],
)
def test_catalog_sorts_instants_before_paginating(timestamp):
    rows = build_catalog(
        [_native("native", None, modified=3600)],
        [_external("ext", "codex", "newer", None, timestamp)],
    )
    page = query_catalog(rows, CatalogFilters(), limit=1)
    assert page["sessions"][0]["source"]["key"] == "codex:newer"


@pytest.mark.parametrize("state", ["unavailable", "error", "available"])
def test_endpoint_provider_shape_is_stable(client: FlaskClient, monkeypatch, state):
    _use_provider(
        monkeypatch,
        None if state == "unavailable" else _FakeProvider(fail=state == "error"),
    )
    monkeypatch.setattr(
        "gptme.server.api_v2.get_external_session_provider_status",
        lambda: ExternalSessionProviderStatus(None, reason="not_installed"),
    )
    provider = client.get("/api/v2/session-catalog").get_json()["providers"][0]
    assert provider["status"] == state
    assert provider["truncated"] is False
    assert "scan" in provider
    if state != "available":
        assert provider["scan"] is None


@pytest.mark.parametrize("failure", ["timeout", "exit", "missing"])
def test_endpoint_reports_real_cli_failure(client: FlaskClient, monkeypatch, failure):
    import subprocess

    from gptme.server.external_sessions import CLIExternalSessionProvider

    def run(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("gptme-sessions", 60)
        if failure == "missing":
            raise FileNotFoundError("gptme-sessions")
        return subprocess.CompletedProcess(args[0], 1, "", "discovery failed")

    monkeypatch.setattr("gptme.server.external_sessions.subprocess.run", run)
    _use_provider(monkeypatch, CLIExternalSessionProvider())
    data = client.get("/api/v2/session-catalog").get_json()
    assert data["providers"][0]["status"] == "error"
    assert data["providers"][0]["scan"] is None


def test_catalog_invalid_time_falls_back_to_start_or_sorts_last():
    from dataclasses import replace

    newer = _external("new", "codex", "new", None, "1970-01-01T02:00:00Z")
    rows = build_catalog(
        [_native("native", None, modified=3600)],
        [
            replace(newer, last_activity="invalid"),
            _external("bad", "codex", "bad", None, "invalid"),
            _external("none", "codex", "none", None, None),
        ],
    )
    assert [r.source_session_id for r in rows] == ["new", "native", "bad", "none"]


def test_catalog_routes_carry_the_discovery_window(client: FlaskClient, monkeypatch):
    _use_provider(
        monkeypatch,
        _FakeProvider([_FakeItem("e", "old", "codex", None, "2026-11-20T00:00:00Z")]),
    )
    data = client.get("/api/v2/session-catalog?days=90&kind=external").get_json()
    assert data["sessions"][0]["route"]["days"] == 90


def test_optional_discovery_failure_preserves_partial_rows_and_diagnostic(
    client: FlaskClient, monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from gptme.server.external_sessions import ExternalSessionProvider

    path = tmp_path / "cc.jsonl"
    path.write_text("{}")
    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    provider._discover_gptme_sessions = lambda *a: []
    provider._discover_cc_sessions = lambda *a: [path]
    provider._discover_codex_sessions = lambda *a: []
    provider._discover_copilot_sessions = lambda *a: []

    def discover_pi_sessions(*a):
        raise OSError("private diagnostic must not reach response")

    provider._optional_discoverers = [discover_pi_sessions]
    provider._read_transcript = lambda p: SimpleNamespace(
        to_dict=lambda: {
            "trajectory_path": str(p),
            "session_id": "cc",
            "harness": "claude-code",
        }
    )
    _use_provider(monkeypatch, provider)
    for _ in range(2):
        data = client.get("/api/v2/session-catalog?kind=external").get_json()
        assert data["total"] == 1
        info = data["providers"][0]
        assert info["status"] == "error"
        assert info["scan"]["errors"] == ["discover_pi_sessions: OSError"]
        assert "private diagnostic" not in str(info)


def test_endpoint_reports_failed_refresh_with_cached_rows(
    client: FlaskClient, monkeypatch
):
    clock = _Clock()
    pending: list[Callable[[], None]] = []
    cache: ExternalScanCache[ExternalSessionInput] = ExternalScanCache(
        ttl=60, clock=clock, spawn=pending.append
    )
    monkeypatch.setattr("gptme.server.api_v2._session_catalog_scan_cache", cache)
    provider = _FakeProvider(
        [_FakeItem("e", "cc", "claude-code", None, "2026-12-07T00:00:00Z")]
    )
    _use_provider(monkeypatch, provider)
    client.get("/api/v2/session-catalog?kind=external")
    clock.now += 61
    provider.fail = True
    client.get("/api/v2/session-catalog?kind=external")
    pending.pop()()
    data = client.get("/api/v2/session-catalog?kind=external").get_json()
    assert data["total"] == 1
    assert data["providers"][0]["status"] == "error"
    assert data["providers"][0]["reason"] == "RuntimeError"


def test_endpoint_reports_command_without_live_session(
    client: FlaskClient, monkeypatch
):
    from datetime import datetime, timezone

    from gptme.server.session_models import SessionManager

    _use_provider(monkeypatch, _FakeProvider())
    monkeypatch.setattr(
        "gptme.server.api_v2.get_user_conversations",
        lambda **kw: [_conv("active", modified=datetime.now(timezone.utc).timestamp())],
    )
    monkeypatch.setattr(SessionManager, "get_all_sessions", lambda: [])
    SessionManager.start_command("active")
    try:
        data = client.get("/api/v2/session-catalog").get_json()
        assert data["sessions"][0]["runtime_state"] == "running"
    finally:
        SessionManager.finish_command("active")
    data = client.get("/api/v2/session-catalog").get_json()
    assert data["sessions"][0]["runtime_state"] == "unknown"


def test_build_catalog_memoizes_canonical_workspace(monkeypatch):
    """Repeated identical workspaces in build_catalog only canonicalize once."""
    import gptme.server.session_catalog as sc

    calls = 0
    real_canonical = sc.canonical_workspace

    def counting_canonical(path):
        nonlocal calls
        calls += 1
        return real_canonical(path)

    monkeypatch.setattr(sc, "canonical_workspace", counting_canonical)

    native = [
        NativeSessionInput(
            id=f"c-{i}",
            name=f"conv {i}",
            workspace=f"/tmp/ws_{i % 2}",
            agent_name=None,
            agent_path=None,
            model=None,
            created=1000.0 + i,
            modified=2000.0 + i,
        )
        for i in range(40)
    ]
    rows = build_catalog(native, [])
    assert len(rows) == 40
    assert rows[0].route_id == "c-39"
    assert rows[-1].route_id == "c-0"
    assert calls == 2


def test_empty_override_target_keeps_the_recorded_workspace():
    """An empty target opts a subtree out of a broader override."""
    attribution = AttributionConfig(
        workspace_overrides={"/work": "/elsewhere", "/work/beta": ""}
    )
    rows = build_catalog(
        [_native("a", "/work/beta/sub", modified=2), _native("b", "/work/x")],
        [],
        attribution=attribution,
    )
    by_id = {row.route_id: (row.workspace, row.workspace_source) for row in rows}
    assert by_id == {
        "a": ("/work/beta/sub", "metadata"),
        "b": ("/elsewhere", "override"),
    }


def test_query_catalog_precanonicalizes_workspace_filter(monkeypatch):
    """CatalogFilters canonicalizes its workspace once instead of per row/facet."""
    import gptme.server.session_catalog as sc

    native = [
        NativeSessionInput(
            id=f"c-{i}",
            name=f"conv {i}",
            workspace=f"/tmp/ws_{i % 3}",
            agent_name=None,
            agent_path=None,
            model=None,
            created=1000.0 + i,
            modified=2000.0 + i,
        )
        for i in range(30)
    ]
    rows = build_catalog(native, [])

    calls = 0
    real_canonical = sc.canonical_workspace

    def counting_canonical(path):
        nonlocal calls
        calls += 1
        return real_canonical(path)

    monkeypatch.setattr(sc, "canonical_workspace", counting_canonical)

    filters = CatalogFilters(workspace="/tmp/ws_0")
    assert calls == 1
    result = query_catalog(rows, filters, limit=50)
    assert result["total"] == 10
    assert calls == 1


def test_endpoint_reuses_conversations_cache_and_honors_refresh(
    client: FlaskClient, monkeypatch
):
    """GET /api/v2/session-catalog reuses _conversations_cache until refresh=1."""
    from datetime import datetime, timezone

    import gptme.server.api_v2 as api_v2_mod

    _use_provider(monkeypatch, _FakeProvider())
    calls = 0
    now = datetime.now(timezone.utc).timestamp()

    def counting_convs(**kw):
        nonlocal calls
        calls += 1
        return [_conv(f"conv-{calls}", modified=now)]

    monkeypatch.setattr(api_v2_mod, "get_user_conversations", counting_convs)

    first = client.get("/api/v2/session-catalog").get_json()
    second = client.get("/api/v2/session-catalog").get_json()
    assert calls == 1
    assert first["sessions"][0]["route"]["id"] == "conv-1"
    assert second["sessions"][0]["route"]["id"] == "conv-1"

    refreshed = client.get("/api/v2/session-catalog?refresh=1").get_json()
    assert calls == 2
    assert refreshed["sessions"][0]["route"]["id"] == "conv-2"
