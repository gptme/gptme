"""Unit tests for gptme.server.external_sessions module.

Tests the data layer (ExternalSessionCatalogItem, ID generation, sorting)
and the CLIExternalSessionProvider subprocess wrapper independently of Flask.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

# Skip if flask not installed (server extras required)
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server.external_sessions import (
    CLIExternalSessionProvider,
    ExternalSessionCatalogItem,
    ExternalSessionScanError,
    _cli_has_transcript_command,
    _make_external_session_id,
    get_external_session_provider,
    get_external_session_provider_status,
    reset_external_session_provider_cache,
)

# ---------------------------------------------------------------------------
# ExternalSessionCatalogItem
# ---------------------------------------------------------------------------


class TestExternalSessionCatalogItem:
    """Tests for ExternalSessionCatalogItem dataclass methods."""

    @pytest.fixture
    def full_transcript(self) -> dict[str, Any]:
        return {
            "trajectory_path": "/home/user/.local/share/gptme/sessions/test.jsonl",
            "session_id": "sess-123",
            "harness": "gptme",
            "session_name": "My Session",
            "project": "/home/user/project",
            "model": "claude-sonnet-4-5",
            "started_at": "2026-04-07T10:00:00+00:00",
            "last_activity": "2026-04-07T10:30:00+00:00",
            "capabilities": ["view_transcript"],
        }

    def test_from_transcript_dict_full(self, full_transcript: dict[str, Any]):
        item = ExternalSessionCatalogItem.from_transcript_dict(full_transcript)
        assert item.session_id == "sess-123"
        assert item.harness == "gptme"
        assert item.session_name == "My Session"
        assert item.project == "/home/user/project"
        assert item.model == "claude-sonnet-4-5"
        assert item.started_at == "2026-04-07T10:00:00+00:00"
        assert item.last_activity == "2026-04-07T10:30:00+00:00"
        assert item.capabilities == ["view_transcript"]
        assert item.trajectory_path == full_transcript["trajectory_path"]
        # ID is derived from path
        expected_id = _make_external_session_id(full_transcript["trajectory_path"])
        assert item.id == expected_id

    def test_from_transcript_dict_minimal(self):
        """Only required fields present — optional fields default to None/empty."""
        transcript = {
            "trajectory_path": "/tmp/session.jsonl",
            "session_id": "s1",
            "harness": "claude-code",
        }
        item = ExternalSessionCatalogItem.from_transcript_dict(transcript)
        assert item.session_id == "s1"
        assert item.harness == "claude-code"
        assert item.session_name is None
        assert item.project is None
        assert item.model is None
        assert item.started_at is None
        assert item.last_activity is None
        assert item.capabilities == []

    def test_from_transcript_dict_capabilities_none(self):
        """When capabilities is None, it should become an empty list."""
        transcript = {
            "trajectory_path": "/tmp/s.jsonl",
            "session_id": "s1",
            "harness": "gptme",
            "capabilities": None,
        }
        item = ExternalSessionCatalogItem.from_transcript_dict(transcript)
        assert item.capabilities == []

    def test_to_dict_round_trip(self, full_transcript: dict[str, Any]):
        """to_dict() output should match from_transcript_dict() input (plus ID)."""
        item = ExternalSessionCatalogItem.from_transcript_dict(full_transcript)
        d = item.to_dict()
        assert d["session_id"] == full_transcript["session_id"]
        assert d["harness"] == full_transcript["harness"]
        assert d["trajectory_path"] == full_transcript["trajectory_path"]
        assert d["id"] == item.id
        # Reconstruct from to_dict output
        item2 = ExternalSessionCatalogItem(**d)
        assert item2 == item

    def test_frozen_dataclass(self, full_transcript: dict[str, Any]):
        """Items are immutable (frozen=True)."""
        item = ExternalSessionCatalogItem.from_transcript_dict(full_transcript)
        with pytest.raises(AttributeError):
            item.session_id = "changed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# _make_external_session_id
# ---------------------------------------------------------------------------


class TestMakeExternalSessionId:
    """Tests for the deterministic ID generator."""

    def test_consistent(self):
        """Same path always produces the same ID."""
        path = "/home/user/.local/share/sessions/abc.jsonl"
        assert _make_external_session_id(path) == _make_external_session_id(path)

    def test_different_paths_different_ids(self):
        """Different paths produce different IDs."""
        id1 = _make_external_session_id("/tmp/a.jsonl")
        id2 = _make_external_session_id("/tmp/b.jsonl")
        assert id1 != id2

    def test_length_16_hex(self):
        """ID is exactly 16 hex characters."""
        result = _make_external_session_id("/any/path")
        assert len(result) == 16
        assert all(c in "0123456789abcdef" for c in result)

    def test_empty_path(self):
        """Empty string still produces a valid 16-char hex ID."""
        result = _make_external_session_id("")
        assert len(result) == 16


# ---------------------------------------------------------------------------
# CLIExternalSessionProvider._run_cli
# ---------------------------------------------------------------------------


class TestCLIRunCli:
    """Tests for the subprocess wrapper in CLIExternalSessionProvider."""

    def test_run_cli_success(self):
        provider = CLIExternalSessionProvider()
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=["gptme-sessions", "discover"],
                returncode=0,
                stdout='{"sessions": []}',
                stderr="",
            )
            result = provider._run_cli(["discover", "--json"])
            assert result == '{"sessions": []}'

    def test_run_cli_nonzero_exit(self):
        provider = CLIExternalSessionProvider()
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=["gptme-sessions", "bad"],
                returncode=1,
                stdout="",
                stderr="unknown command",
            )
            result = provider._run_cli(["bad"])
            assert result is None

    def test_run_cli_timeout(self):
        provider = CLIExternalSessionProvider()
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.TimeoutExpired(
                cmd=["gptme-sessions"], timeout=60
            )
            result = provider._run_cli(["discover"], timeout=60)
            assert result is None

    def test_run_cli_file_not_found(self):
        provider = CLIExternalSessionProvider()
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("gptme-sessions")
            result = provider._run_cli(["discover"])
            assert result is None


# ---------------------------------------------------------------------------
# CLIExternalSessionProvider._discover_paths and _read_transcript_cli
# ---------------------------------------------------------------------------


class TestCLIDiscoverAndTranscript:
    """Tests for CLI JSON parsing edge cases."""

    # A failed scan must raise, not return [] — an empty list is reserved for
    # "discovery ran and found nothing" (gptme/gptme#5700).
    def test_discover_paths_invalid_json(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(provider, "_run_cli", lambda args, timeout=60: "not json")
        with pytest.raises(ExternalSessionScanError):
            provider._discover_paths(days=7)

    def test_discover_paths_missing_sessions_key(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider, "_run_cli", lambda args, timeout=60: '{"other": []}'
        )
        with pytest.raises(ExternalSessionScanError):
            provider._discover_paths(days=7)

    def test_discover_paths_cli_failure(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(provider, "_run_cli", lambda args, timeout=60: None)
        with pytest.raises(ExternalSessionScanError):
            provider._discover_paths(days=7)

    def test_discover_paths_allows_slow_heavy_host_scans(self, monkeypatch):
        """Discovery on a heavy host takes minutes (gptme/gptme#5726); the
        transcript/steer timeouts are far too short for it."""
        calls: list[tuple[list[str], int]] = []

        def fake_run_cli(args, timeout=60):
            calls.append((args, timeout))
            return '{"sessions": []}'

        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(provider, "_run_cli", fake_run_cli)
        assert provider._discover_paths(days=1) == []
        assert calls[0][0][0] == "discover"
        assert calls[0][1] >= 300

    def test_discover_paths_genuinely_empty(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider, "_run_cli", lambda args, timeout=60: '{"sessions": []}'
        )
        assert provider._discover_paths(days=7) == []

    def test_list_sessions_raises_when_no_transcript_readable(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider,
            "_discover_paths",
            lambda days: [{"path": "/tmp/a.jsonl"}, {"path": "/tmp/b.jsonl"}],
        )
        monkeypatch.setattr(provider, "_read_transcript_cli", lambda path: None)
        with pytest.raises(ExternalSessionScanError, match="none could be read"):
            provider.list_sessions(limit=10, days=7)

    def test_read_transcript_cli_invalid_json(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider, "_run_cli", lambda args, timeout=30: "not valid json"
        )
        result = provider._read_transcript_cli("/tmp/s.jsonl")
        assert result is None

    def test_read_transcript_cli_success(self, monkeypatch):
        expected = {"session_id": "abc", "messages": []}
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider, "_run_cli", lambda args, timeout=30: json.dumps(expected)
        )
        result = provider._read_transcript_cli("/tmp/s.jsonl")
        assert result == expected


# ---------------------------------------------------------------------------
# _cli_has_transcript_command
# ---------------------------------------------------------------------------


class TestCliHasTranscriptCommand:
    """Tests for the CLI feature-detection helper."""

    def test_returns_true_on_success(self):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=["gptme-sessions", "transcript", "--help"],
                returncode=0,
                stdout="Usage: ...",
                stderr="",
            )
            assert _cli_has_transcript_command() is True

    def test_returns_false_on_nonzero_exit(self):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=["gptme-sessions", "transcript", "--help"],
                returncode=2,
                stdout="",
                stderr="no such command",
            )
            assert _cli_has_transcript_command() is False

    def test_returns_false_on_timeout(self):
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.TimeoutExpired(
                cmd=["gptme-sessions"], timeout=10
            )
            assert _cli_has_transcript_command() is False

    def test_returns_false_on_file_not_found(self):
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("gptme-sessions")
            assert _cli_has_transcript_command() is False


# ---------------------------------------------------------------------------
# list_sessions sorting
# ---------------------------------------------------------------------------


class TestListSessionsSorting:
    """Tests for sort order and limit enforcement in list_sessions."""

    def test_sorted_by_last_activity_descending(self):
        """Sessions should be sorted by last_activity, most recent first."""
        from gptme.server.external_sessions import ExternalSessionProvider

        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        paths = [
            Path("/tmp/old.jsonl"),
            Path("/tmp/new.jsonl"),
            Path("/tmp/mid.jsonl"),
        ]
        provider._discover_paths = lambda days: paths  # type: ignore[method-assign]

        transcripts = {
            "/tmp/old.jsonl": {
                "trajectory_path": "/tmp/old.jsonl",
                "session_id": "old",
                "harness": "gptme",
                "last_activity": "2026-04-01T00:00:00+00:00",
            },
            "/tmp/new.jsonl": {
                "trajectory_path": "/tmp/new.jsonl",
                "session_id": "new",
                "harness": "gptme",
                "last_activity": "2026-04-07T00:00:00+00:00",
            },
            "/tmp/mid.jsonl": {
                "trajectory_path": "/tmp/mid.jsonl",
                "session_id": "mid",
                "harness": "gptme",
                "last_activity": "2026-04-04T00:00:00+00:00",
            },
        }

        class _FakeTranscript:
            def __init__(self, d: dict):
                self._d = d

            def to_dict(self) -> dict:
                return self._d

        provider._read_transcript = lambda p: _FakeTranscript(transcripts[str(p)])

        items = provider.list_sessions(limit=10, days=30)
        assert [i.session_id for i in items] == ["new", "mid", "old"]

    def test_limit_enforced(self):
        """list_sessions respects the limit parameter."""
        from gptme.server.external_sessions import ExternalSessionProvider

        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        paths = [Path(f"/tmp/s{i}.jsonl") for i in range(5)]
        provider._discover_paths = lambda days: paths  # type: ignore[method-assign]

        class _FakeTranscript:
            def __init__(self, path: Path):
                self._path = path

            def to_dict(self) -> dict:
                return {
                    "trajectory_path": str(self._path),
                    "session_id": self._path.stem,
                    "harness": "gptme",
                    "last_activity": "2026-04-07T00:00:00+00:00",
                }

        provider._read_transcript = lambda p: _FakeTranscript(p)

        items = provider.list_sessions(limit=2, days=30)
        assert len(items) == 2

    def test_sorting_with_none_last_activity(self):
        """Sessions with None last_activity fall back to started_at."""
        from gptme.server.external_sessions import ExternalSessionProvider

        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        paths = [Path("/tmp/with.jsonl"), Path("/tmp/without.jsonl")]
        provider._discover_paths = lambda days: paths  # type: ignore[method-assign]

        transcripts = {
            "/tmp/with.jsonl": {
                "trajectory_path": "/tmp/with.jsonl",
                "session_id": "with",
                "harness": "gptme",
                "last_activity": "2026-04-05T00:00:00+00:00",
            },
            "/tmp/without.jsonl": {
                "trajectory_path": "/tmp/without.jsonl",
                "session_id": "without",
                "harness": "gptme",
                "started_at": "2026-04-06T00:00:00+00:00",
                # no last_activity
            },
        }

        class _FakeTranscript:
            def __init__(self, d: dict):
                self._d = d

            def to_dict(self) -> dict:
                return self._d

        provider._read_transcript = lambda p: _FakeTranscript(transcripts[str(p)])

        items = provider.list_sessions(limit=10, days=30)
        # "without" has started_at=Apr 6, "with" has last_activity=Apr 5
        # "without" should come first (more recent fallback)
        assert items[0].session_id == "without"
        assert items[1].session_id == "with"


# ---------------------------------------------------------------------------
# get_external_session_provider — neither available
# ---------------------------------------------------------------------------


class TestGetProviderNeitherAvailable:
    """Test get_external_session_provider when neither Python nor CLI is available."""

    @pytest.fixture(autouse=True)
    def _reset_cache(self):
        reset_external_session_provider_cache()
        yield
        reset_external_session_provider_cache()

    @staticmethod
    def _missing_package(monkeypatch, name: str = "gptme_sessions") -> None:
        def _raise_import_error():
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)

        monkeypatch.setattr(
            "gptme.server.external_sessions.ExternalSessionProvider",
            _raise_import_error,
        )

    def test_returns_none(self, monkeypatch):
        self._missing_package(monkeypatch)
        monkeypatch.setattr(
            "gptme.server.external_sessions.shutil.which", lambda cmd: None
        )

        assert get_external_session_provider() is None
        status = get_external_session_provider_status()
        assert status.reason == "not_installed"
        error = status.unavailable_error()
        assert error["code"] == "not_installed"
        assert "gptme-sessions" in error["hint"]

    def test_install_hints_name_the_git_source(self):
        """gptme-sessions is not on PyPI: no hint may tell users to install it by bare name."""
        from gptme.server.external_sessions import (
            _UNAVAILABLE_HINTS,
            GPTME_SESSIONS_SOURCE,
        )

        for reason, hint in _UNAVAILABLE_HINTS.items():
            assert "install gptme-sessions" not in hint, reason
            assert "install --reinstall gptme-sessions" not in hint, reason
        assert GPTME_SESSIONS_SOURCE in _UNAVAILABLE_HINTS["not_installed"]

    def test_broken_dependency_reported_as_import_failed(self, monkeypatch):
        """gptme_sessions present but `yaml` missing is not "not installed"."""
        self._missing_package(monkeypatch, name="yaml")
        monkeypatch.setattr(
            "gptme.server.external_sessions.shutil.which", lambda cmd: None
        )

        status = get_external_session_provider_status()
        assert status.provider is None
        assert status.reason == "import_failed"
        assert any("'yaml'" in d for d in status.diagnostics)

    def test_broken_cli_reported_as_cli_broken(self, monkeypatch):
        self._missing_package(monkeypatch)
        monkeypatch.setattr(
            "gptme.server.external_sessions.shutil.which",
            lambda cmd: "/usr/bin/gptme-sessions",
        )
        stderr = (
            "Traceback (most recent call last):\n"
            "ModuleNotFoundError: No module named 'yaml'\n"
        )
        with patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr=stderr
            ),
        ):
            status = get_external_session_provider_status()
        assert status.provider is None
        assert status.reason == "cli_broken"
        assert status.diagnostics[-1] == (
            "gptme-sessions CLI cannot import module 'yaml'"
        )

    def test_outdated_cli_reported_as_cli_outdated(self, monkeypatch):
        self._missing_package(monkeypatch)
        monkeypatch.setattr(
            "gptme.server.external_sessions.shutil.which",
            lambda cmd: "/usr/bin/gptme-sessions",
        )
        with patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=[],
                returncode=2,
                stdout="",
                stderr="Usage: gptme-sessions\nError: No such command 'transcript'.",
            ),
        ):
            status = get_external_session_provider_status()
        assert status.reason == "cli_outdated"

    def test_failed_detection_is_retried_after_ttl(self, monkeypatch):
        """Installing gptme-sessions later is picked up without a restart."""
        calls = {"n": 0}

        def _raise_import_error():
            calls["n"] += 1
            raise ModuleNotFoundError(
                "No module named 'gptme_sessions'", name="gptme_sessions"
            )

        monkeypatch.setattr(
            "gptme.server.external_sessions.ExternalSessionProvider",
            _raise_import_error,
        )
        monkeypatch.setattr(
            "gptme.server.external_sessions.shutil.which", lambda cmd: None
        )
        clock = {"t": 1000.0}
        monkeypatch.setattr(
            "gptme.server.external_sessions.time.monotonic", lambda: clock["t"]
        )

        assert get_external_session_provider() is None
        assert get_external_session_provider() is None
        assert calls["n"] == 1  # within TTL: cached

        clock["t"] += 31
        assert get_external_session_provider() is None
        assert calls["n"] == 2  # TTL expired: re-probed

        get_external_session_provider_status(refresh=True)
        assert calls["n"] == 3  # explicit refresh bypasses the TTL

    def test_successful_detection_is_cached(self, monkeypatch):
        sentinel = object()
        calls = {"n": 0}

        def _provider():
            calls["n"] += 1
            return sentinel

        monkeypatch.setattr(
            "gptme.server.external_sessions.ExternalSessionProvider", _provider
        )
        clock = {"t": 1000.0}
        monkeypatch.setattr(
            "gptme.server.external_sessions.time.monotonic", lambda: clock["t"]
        )
        assert get_external_session_provider() is sentinel
        clock["t"] += 3600
        assert get_external_session_provider() is sentinel
        assert calls["n"] == 1

    @staticmethod
    def _gated_detection(monkeypatch):
        """Patch detection to block on an event; returns (gate, entered, calls)."""
        import threading

        from gptme.server.external_sessions import ExternalSessionProviderStatus

        gate = threading.Event()
        entered = threading.Event()
        calls = {"n": 0}

        def _detect():
            calls["n"] += 1
            if calls["n"] > 1:
                entered.set()
                assert gate.wait(5), "test gate never opened"
            return ExternalSessionProviderStatus(
                None, reason="cli_broken", diagnostics=[f"probe {calls['n']}"]
            )

        monkeypatch.setattr(
            "gptme.server.external_sessions._detect_external_session_provider",
            _detect,
        )
        return gate, entered, calls

    def test_slow_reprobe_does_not_block_stale_failure(self, monkeypatch):
        """A caller with an expired failed detection is not held by a slow probe."""
        import threading

        gate, entered, calls = self._gated_detection(monkeypatch)
        clock = {"t": 1000.0}
        monkeypatch.setattr(
            "gptme.server.external_sessions.time.monotonic", lambda: clock["t"]
        )
        assert get_external_session_provider_status().diagnostics == ["probe 1"]
        clock["t"] += 31  # failed detection expired

        prober = threading.Thread(target=get_external_session_provider_status)
        prober.start()
        assert entered.wait(5)
        try:
            # Probe 2 is in flight: return the stale failure instead of waiting.
            status = get_external_session_provider_status()
            assert status.diagnostics == ["probe 1"]
            assert calls["n"] == 2
        finally:
            gate.set()
            prober.join(5)
        assert get_external_session_provider_status().diagnostics == ["probe 2"]

    def test_first_detection_is_shared_by_concurrent_callers(self, monkeypatch):
        """Callers with no detection yet wait for one probe instead of starting more."""
        import queue
        import threading

        from gptme.server import external_sessions as mod

        gate, entered, calls = self._gated_detection(monkeypatch)
        calls["n"] = 1  # gate the very first probe
        results: list = []
        waiting: queue.Queue = queue.Queue()
        lock = threading.Lock()

        class ObservedProbeLock:
            def acquire(self, blocking=True):
                if lock.locked():
                    waiting.put(True)
                return lock.acquire(blocking)

            def release(self):
                lock.release()

        monkeypatch.setattr(mod, "_probe_lock", ObservedProbeLock())

        def _call():
            results.append(get_external_session_provider_status().diagnostics)

        threads = [threading.Thread(target=_call) for _ in range(3)]
        threads[0].start()
        try:
            assert entered.wait(5)
            for t in threads[1:]:
                t.start()
            # Both followers must reach acquire while the first probe holds
            # the lock; merely starting the threads does not guarantee this.
            waiting.get(timeout=5)
            waiting.get(timeout=5)
            assert results == []
        finally:
            gate.set()
            for t in threads:
                if t.ident is not None:
                    t.join(5)
        assert all(not t.is_alive() for t in threads)
        assert calls["n"] == 2  # one probe for three callers
        assert results == [["probe 2"]] * 3

    def test_refresh_reusing_newer_probe_clears_steer_cache(self, monkeypatch):
        """Refresh invalidates CLI capabilities even when it shares a newer probe."""
        import threading

        from gptme.server import external_sessions as mod

        requested = threading.Event()
        resume = threading.Event()
        lock = threading.Lock()

        class DelayedRefreshLock:
            def acquire(self, blocking=True):
                if threading.current_thread() is refresher:
                    requested.set()
                    assert resume.wait(5), "refresh was never resumed"
                return lock.acquire(blocking)

            def release(self):
                lock.release()

        monkeypatch.setattr(mod, "_probe_lock", DelayedRefreshLock())
        status = mod.ExternalSessionProviderStatus(
            CLIExternalSessionProvider(), kind="cli"
        )
        detect = Mock(return_value=status)
        monkeypatch.setattr(mod, "_detect_external_session_provider", detect)
        results: list = []
        refresher = threading.Thread(
            target=lambda: results.append(
                get_external_session_provider_status(refresh=True)
            )
        )
        with patch("subprocess.run") as run:
            run.return_value.returncode = 1
            assert not mod._cli_has_steer_command()
            run.return_value.returncode = 0  # CLI upgraded; the cached answer is stale
            refresher.start()
            try:
                assert requested.wait(5)
                # This non-refresh probe starts after the refresh's snapshot,
                # but finishes before the refresh acquires the probe lock.
                assert get_external_session_provider_status() is status
            finally:
                resume.set()
                refresher.join(5)
            assert not refresher.is_alive()
            assert results == [status]
            assert detect.call_count == 1
            assert mod._cli_has_steer_command()
            assert run.call_count == 2

    def test_reset_during_probe_is_not_overwritten(self, monkeypatch):
        """A probe that straddles a cache reset does not re-cache its older result."""
        import threading

        gate, entered, calls = self._gated_detection(monkeypatch)
        calls["n"] = 1
        prober = threading.Thread(target=get_external_session_provider_status)
        prober.start()
        assert entered.wait(5)
        reset_external_session_provider_cache()  # does not wait for the probe
        gate.set()
        prober.join(5)
        get_external_session_provider_status()
        assert calls["n"] == 3  # the reset forced a fresh probe


# ---------------------------------------------------------------------------
# Catalog/detail ID consistency + own-logs filtering (regressions)
# ---------------------------------------------------------------------------


def _cli_responses(discover_json: dict, transcript_json: dict):
    """Build a _run_cli mock serving discover + transcript subcommands."""

    def run_cli(args, timeout=60):
        if args[0] == "discover":
            return json.dumps(discover_json)
        if args[0] == "transcript":
            return json.dumps(transcript_json)
        return None

    return run_cli


class TestCLIProviderIdConsistency:
    """Listed session IDs must be fetchable via get_session.

    Regression: list ids were derived from the transcript's trajectory_path
    (which may be symlink-resolved, e.g. ~/.claude -> ~/dotfiles/home/.claude)
    while get_session hashed the discover path — every listed session 404'd
    on detail lookup.
    """

    def test_list_id_matches_get_id_when_transcript_path_differs(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        discover = {
            "sessions": [
                {"path": "/tmp/proj/cc-session.jsonl", "harness": "claude-code"}
            ]
        }
        transcript = {
            # Reported path differs from the discovered path (symlinks resolved)
            "trajectory_path": "/private/tmp/proj/cc-session.jsonl",
            "session_id": "sess-cc",
            "harness": "claude-code",
        }
        monkeypatch.setattr(provider, "_run_cli", _cli_responses(discover, transcript))
        monkeypatch.setattr(
            "gptme.server.external_sessions._own_logs_dir", lambda: None
        )

        items = provider.list_sessions()
        assert len(items) == 1
        item = items[0]
        assert item.id == _make_external_session_id("/tmp/proj/cc-session.jsonl")
        assert item.trajectory_path == "/tmp/proj/cc-session.jsonl"

        detail = provider.get_session(item.id)
        assert detail is not None
        assert detail["id"] == item.id
        assert detail["transcript"]["trajectory_path"] == item.trajectory_path


class TestCLIProviderOwnLogsFilter:
    """gptme sessions under this server's own logs dir are native conversations
    and must not be listed again as external (they duplicate every chat)."""

    def test_own_logs_sessions_excluded(self, monkeypatch, tmp_path: Path):
        own_logs = tmp_path / "logs"
        native = own_logs / "2026-07-23-native-convo"
        native.mkdir(parents=True)
        (native / "conversation.jsonl").write_text("{}\n")

        external_dir = tmp_path / "other-host-logs" / "2026-07-22-remote-convo"
        external_dir.mkdir(parents=True)
        (external_dir / "conversation.jsonl").write_text("{}\n")

        provider = CLIExternalSessionProvider()
        discover = {
            "sessions": [
                {"path": str(native), "harness": "gptme"},
                {"path": str(external_dir), "harness": "gptme"},
            ]
        }
        monkeypatch.setattr(
            provider, "_run_cli", _cli_responses(discover, {"sessions": []})
        )
        monkeypatch.setattr(
            "gptme.server.external_sessions._own_logs_dir",
            lambda: own_logs.resolve(),
        )

        sessions = provider._discover_paths(days=30)
        paths = [s["path"] for s in sessions]
        assert str(native) not in paths
        assert str(native / "conversation.jsonl") not in paths
        # The non-native gptme session dir is normalized to its jsonl file
        assert paths == [str(external_dir / "conversation.jsonl")]


class TestCLIProviderGptmeDirNormalization:
    """gptme discovery yields session *dirs*; the transcript subcommand only
    accepts files. Dirs must be normalized to conversation.jsonl (or dropped),
    not passed through to fail with a CLI usage error."""

    def test_dir_without_jsonl_dropped(self, monkeypatch, tmp_path: Path):
        empty_dir = tmp_path / "2026-07-04-jumping-funny-jellyfish"
        empty_dir.mkdir()

        provider = CLIExternalSessionProvider()
        discover = {"sessions": [{"path": str(empty_dir), "harness": "gptme"}]}
        monkeypatch.setattr(
            provider, "_run_cli", _cli_responses(discover, {"sessions": []})
        )
        monkeypatch.setattr(
            "gptme.server.external_sessions._own_logs_dir", lambda: None
        )

        assert provider._discover_paths(days=30) == []


class TestPythonProviderIdConsistency:
    """Same list/get ID consistency for the gptme_sessions-backed provider."""

    def _make_provider(self, jsonl: Path, transcript: dict):
        from gptme.server.external_sessions import ExternalSessionProvider

        class _Transcript:
            def __init__(self, d: dict):
                self._d = d

            def to_dict(self) -> dict:
                return dict(self._d)

        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        provider._discover_gptme_sessions = lambda start, end: []
        provider._discover_cc_sessions = lambda start, end: [jsonl]
        provider._discover_codex_sessions = lambda start, end: []
        provider._discover_copilot_sessions = lambda start, end: []
        provider._optional_discoverers = []
        provider._read_transcript = lambda path: _Transcript(transcript)
        return provider

    def test_list_id_matches_get_id(self, monkeypatch, tmp_path: Path):
        jsonl = tmp_path / "cc-session.jsonl"
        jsonl.write_text("{}\n")
        transcript = {
            "trajectory_path": "/some/other/normalization.jsonl",
            "session_id": "sess-py",
            "harness": "claude-code",
        }
        provider = self._make_provider(jsonl, transcript)
        monkeypatch.setattr(
            "gptme.server.external_sessions._own_logs_dir", lambda: None
        )

        items = provider.list_sessions()
        assert len(items) == 1
        item = items[0]
        assert item.id == _make_external_session_id(str(jsonl.resolve()))

        detail = provider.get_session(item.id)
        assert detail is not None
        assert detail["id"] == item.id

    def test_own_logs_gptme_sessions_excluded(self, monkeypatch, tmp_path: Path):
        own_logs = tmp_path / "logs"
        native = own_logs / "2026-07-23-native-convo"
        native.mkdir(parents=True)
        (native / "conversation.jsonl").write_text("{}\n")

        from gptme.server.external_sessions import ExternalSessionProvider

        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        provider._discover_gptme_sessions = lambda start, end: [native]
        provider._discover_cc_sessions = lambda start, end: []
        provider._discover_codex_sessions = lambda start, end: []
        provider._discover_copilot_sessions = lambda start, end: []
        provider._optional_discoverers = []
        monkeypatch.setattr(
            "gptme.server.external_sessions._own_logs_dir",
            lambda: own_logs.resolve(),
        )

        assert provider._discover_paths(days=30) == []


class TestPythonProviderOptionalHarnesses:
    """agy/Pi discovery is included when the installed gptme-sessions has it."""

    def test_agy_paths_included_and_failures_isolated(
        self, monkeypatch, tmp_path: Path
    ):
        from gptme.server.external_sessions import ExternalSessionProvider

        agy = tmp_path / "brain" / "uuid" / "transcript.jsonl"
        agy.parent.mkdir(parents=True)
        agy.write_text("{}\n")

        def discover_agy_sessions(start, end):
            return [agy]

        def discover_pi_sessions(start, end):
            raise OSError("pi settings unreadable")

        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        provider._discover_gptme_sessions = lambda start, end: []
        provider._discover_cc_sessions = lambda start, end: []
        provider._discover_codex_sessions = lambda start, end: []
        provider._discover_copilot_sessions = lambda start, end: []
        provider._optional_discoverers = [discover_agy_sessions, discover_pi_sessions]
        monkeypatch.setattr(
            "gptme.server.external_sessions._own_logs_dir", lambda: None
        )

        assert provider._discover_paths(days=30) == [agy.resolve()]

    @pytest.mark.parametrize("name", ["discover_agy_sessions", "discover_pi_sessions"])
    def test_real_constructor_wires_optional_harness_when_available(self, name):
        discovery = pytest.importorskip("gptme_sessions.discovery")
        from gptme.server.external_sessions import ExternalSessionProvider

        if not hasattr(discovery, name):
            pytest.skip(f"installed gptme-sessions lacks {name}")
        provider = ExternalSessionProvider()
        assert getattr(discovery, name) in provider._optional_discoverers


class TestCLIProviderOptionalHarnesses:
    """CLI-mode parity with the Python provider: agy/Pi sessions reported by
    ``gptme-sessions discover`` reach the catalog with their own harness."""

    def test_agy_and_pi_listed_with_harness(self, monkeypatch):
        provider = CLIExternalSessionProvider()
        discover = {
            "sessions": [
                {"path": "/tmp/brain/uuid-1/transcript.jsonl", "harness": "agy"},
                {"path": "/tmp/pi/session-2.jsonl", "harness": "pi"},
            ]
        }

        def run_cli(args, timeout=60):
            if args[0] == "discover":
                return json.dumps(discover)
            if args[0] == "transcript":
                path = args[1]
                harness = "agy" if "brain" in path else "pi"
                return json.dumps(
                    {
                        "trajectory_path": path,
                        "session_id": f"{harness}-sess",
                        "harness": harness,
                        "last_activity": "2026-12-07T00:00:00+00:00",
                    }
                )
            return None

        monkeypatch.setattr(provider, "_run_cli", run_cli)
        monkeypatch.setattr(
            "gptme.server.external_sessions._own_logs_dir", lambda: None
        )

        items = provider.list_sessions()
        assert sorted((i.harness, i.session_id) for i in items) == [
            ("agy", "agy-sess"),
            ("pi", "pi-sess"),
        ]
        agy = next(i for i in items if i.harness == "agy")
        assert provider.get_session(agy.id) is not None


class TestProviderStatus:
    def test_unavailable_reason_reported(self, monkeypatch):
        import builtins

        from gptme.server import external_sessions as mod

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name.startswith("gptme_sessions"):
                raise ImportError("No module named 'yaml'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
        mod.reset_external_session_provider_cache()
        try:
            assert mod.get_external_session_provider() is None
            status = mod.get_external_session_provider_status()
            assert status.to_dict() == {
                "name": "gptme-sessions",
                "status": "unavailable",
                "mode": None,
                "reason": "import_failed",
            }
            assert any("yaml" in diagnostic for diagnostic in status.diagnostics)
            assert any("not found" in diagnostic for diagnostic in status.diagnostics)
        finally:
            mod.reset_external_session_provider_cache()


@pytest.mark.parametrize("mode", ["python", "cli"])
def test_catalog_item_after_2000_unreadable_paths_is_reachable(mode, monkeypatch):
    from types import SimpleNamespace

    from gptme.server.external_sessions import ExternalSessionProvider

    paths = [Path(f"/synthetic/{i}.jsonl") for i in range(2001)]
    target = str(paths[-1])
    transcript = {
        "trajectory_path": target,
        "session_id": "readable",
        "harness": "codex",
    }
    provider: ExternalSessionProvider | CLIExternalSessionProvider
    if mode == "python":
        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        monkeypatch.setattr(provider, "_discover_paths", lambda days: paths.copy())
        monkeypatch.setattr(provider, "_mtime", lambda p: 0)

        def read(path):
            if str(path) != target:
                raise OSError("unreadable")
            return SimpleNamespace(to_dict=lambda: dict(transcript))

        provider._read_transcript = read
    else:
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider, "_discover_paths", lambda days: [{"path": str(p)} for p in paths]
        )
        monkeypatch.setattr(provider, "_cli_mtime", lambda p: 0)
        monkeypatch.setattr(
            provider,
            "_read_transcript_cli",
            lambda p: dict(transcript) if p == target else None,
        )
    items = provider.list_sessions(limit=1000, days=30)
    assert len(items) == 1
    session = provider.get_session(items[0].id, days=30)
    assert session is not None
    assert session["transcript"]["session_id"] == "readable"


@pytest.mark.parametrize("mode", ["python", "cli"])
def test_scan_reports_exhausted_path_budget(mode, monkeypatch):
    from types import SimpleNamespace

    from gptme.server.external_sessions import ExternalSessionProvider

    reads = []

    def transcript(path):
        reads.append(str(path))
        if str(path) != "/synthetic/0":
            raise OSError("unreadable")
        return {
            "trajectory_path": str(path),
            "session_id": str(path),
            "harness": "codex",
        }

    provider: ExternalSessionProvider | CLIExternalSessionProvider
    if mode == "python":
        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        monkeypatch.setattr(
            provider,
            "_discover_paths",
            lambda days: [Path(f"/synthetic/{i}") for i in range(3001)],
        )
        monkeypatch.setattr(provider, "_mtime", lambda p: 0)
        provider._read_transcript = lambda p: SimpleNamespace(
            to_dict=lambda: transcript(p)
        )
    else:
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider,
            "_discover_paths",
            lambda days: [{"path": f"/synthetic/{i}"} for i in range(3001)],
        )
        monkeypatch.setattr(provider, "_cli_mtime", lambda p: 0)
        monkeypatch.setattr(provider, "_read_transcript_cli", transcript)
    items = provider.list_sessions(limit=1000)
    assert len(items) == 1
    assert items.truncated is True
    assert len(reads) == 3000
    assert "/synthetic/3000" not in reads


@pytest.mark.parametrize("mode", ["python", "cli"])
def test_provider_selects_newest_instant_before_item_cap(mode, monkeypatch):
    from types import SimpleNamespace

    from gptme.server.external_sessions import ExternalSessionProvider

    paths = [Path("/synthetic/older"), Path("/synthetic/newer")]

    def transcript(path):
        newer = str(path).endswith("newer")
        return {
            "trajectory_path": str(path),
            "session_id": "newer" if newer else "older",
            "harness": "codex",
            "last_activity": (
                "2026-12-07T00:30:00-10:00" if newer else "2026-12-07T09:00:00+00:00"
            ),
        }

    provider: ExternalSessionProvider | CLIExternalSessionProvider
    if mode == "python":
        provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
        monkeypatch.setattr(provider, "_discover_paths", lambda days: paths.copy())
        monkeypatch.setattr(provider, "_mtime", lambda p: 0)
        provider._read_transcript = lambda p: SimpleNamespace(
            to_dict=lambda: transcript(p)
        )
    else:
        provider = CLIExternalSessionProvider()
        monkeypatch.setattr(
            provider, "_discover_paths", lambda days: [{"path": str(p)} for p in paths]
        )
        monkeypatch.setattr(provider, "_cli_mtime", lambda p: 0)
        monkeypatch.setattr(provider, "_read_transcript_cli", transcript)
    items = provider.list_sessions(limit=1)
    assert [item.session_id for item in items] == ["newer"]
    assert items.truncated is True
