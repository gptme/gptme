"""External session discovery asks for no more transcripts than it uses."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

# Skip if flask not installed (server extras required), as tests/test_external_sessions.py does
pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from gptme.server import external_sessions
from gptme.server.external_sessions import (
    CLIExternalSessionProvider,
    ExternalSessionProvider,
    _make_external_session_id,
)

if TYPE_CHECKING:
    from datetime import date

HELP_NEW = "Options:\n  --cc-newest N  ...\n  --cc-undated  ...\n"
HELP_OLD = "Options:\n  --since TEXT\n"


def _transcript(path: object) -> dict:
    return {"trajectory_path": str(path), "session_id": "s", "harness": "claude-code"}


@pytest.fixture
def transcripts(tmp_path: Path) -> list[Path]:
    paths = [tmp_path / f"{i}.jsonl" for i in range(3)]
    for i, path in enumerate(paths):
        path.write_text("{}\n")
        os.utime(path, (1_000_000 - i, 1_000_000 - i))
    return paths


@pytest.mark.parametrize("new_cli", [True, False])
def test_cli_provider_limits_discovery(monkeypatch, transcripts, new_cli):
    """An older CLI without the options gets the same command as before."""
    provider = CLIExternalSessionProvider()
    calls: list[list[str]] = []

    def run_cli(args, timeout=60):
        calls.append(args)
        if args == ["discover", "--help"]:
            return HELP_NEW if new_cli else HELP_OLD
        if args[0] == "discover":
            return json.dumps({"sessions": [{"path": str(p)} for p in transcripts]})
        return json.dumps(_transcript(args[1]))

    monkeypatch.setattr(provider, "_run_cli", run_cli)
    listed = provider.list_sessions(limit=100, days=30)
    assert [i.trajectory_path for i in listed] == [str(p) for p in transcripts]
    found = provider.get_session(listed[2].id, days=30)
    assert found is not None
    assert found["transcript"]["trajectory_path"] == str(transcripts[2])

    scans = [c for c in calls if "--json" in c and c[0] == "discover"]
    base = ["discover", "--since", "30d", "--json"]
    if new_cli:
        assert scans == [[*base, "--cc-newest", "501"], [*base, "--cc-undated"]]
    else:
        assert scans == [base, base]
    assert calls.count(["discover", "--help"]) == 1
    # Opening one session reads one transcript.
    assert calls[-1] == ["transcript", str(transcripts[2]), "--json"]


def test_cli_provider_remembers_failed_help_for_a_while(monkeypatch, transcripts):
    """A failed `discover --help` is not retried on every request, but is retried later."""
    provider = CLIExternalSessionProvider()
    calls: list[list[str]] = []

    def run_cli(args, timeout=60):
        calls.append(args)
        if args == ["discover", "--help"]:
            return help_output
        if args[0] == "discover":
            return json.dumps({"sessions": [{"path": str(p)} for p in transcripts]})
        return json.dumps(_transcript(args[1]))

    help_output = None
    now = 1000.0
    monkeypatch.setattr(
        external_sessions, "time", SimpleNamespace(monotonic=lambda: now)
    )
    monkeypatch.setattr(provider, "_run_cli", run_cli)
    listed = provider.list_sessions(limit=100, days=30)
    assert [i.trajectory_path for i in listed] == [str(p) for p in transcripts]
    found = provider.get_session(listed[2].id, days=30)
    assert found is not None

    scans = [c for c in calls if "--json" in c and c[0] == "discover"]
    base = ["discover", "--since", "30d", "--json"]
    assert scans == [base, base]
    assert calls.count(["discover", "--help"]) == 1

    # The probe only timed out on a busy machine: the options come back later.
    help_output = "--cc-newest N"
    now += external_sessions._CLI_HELP_RETRY_SECONDS - 1
    provider.list_sessions(limit=100, days=30)
    assert calls.count(["discover", "--help"]) == 1
    now += 1
    provider.list_sessions(limit=100, days=30)
    assert calls.count(["discover", "--help"]) == 2
    assert "--cc-newest" in calls[-len(transcripts) - 1]


def test_cli_provider_requests_share_one_help_call(monkeypatch):
    provider = CLIExternalSessionProvider()
    calls = []

    def run_cli(args, timeout=60):
        calls.append(args)
        time.sleep(0.2)
        return "--cc-newest N"

    monkeypatch.setattr(provider, "_run_cli", run_cli)
    with ThreadPoolExecutor(4) as pool:
        supported = list(pool.map(provider._discover_supports, ["--cc-newest"] * 4))
    assert supported == [True] * 4
    assert calls == [["discover", "--help"]]


@pytest.mark.parametrize("new_package", [True, False])
def test_python_provider_limits_discovery(monkeypatch, transcripts, new_package):
    provider = ExternalSessionProvider.__new__(ExternalSessionProvider)
    calls: list[object] = []

    def discover(start: date, end: date, **kwargs) -> list[Path]:
        calls.append(kwargs)
        return list(transcripts)

    def undated(start: date) -> list[Path]:
        calls.append("undated")
        return list(transcripts)

    def nothing(start: date, end: date) -> list[Path]:
        return []

    provider._discover_cc_sessions = discover
    provider._discover_gptme_sessions = nothing
    provider._discover_codex_sessions = nothing
    provider._discover_copilot_sessions = nothing
    provider._optional_discoverers = []
    provider._read_transcript = lambda p: SimpleNamespace(
        to_dict=lambda: _transcript(p)
    )
    if new_package:
        provider._cc_takes_newest = True
        provider._list_cc_transcripts = undated

    listed = provider.list_sessions(limit=200, days=30)
    assert len(listed) == 3
    assert provider.get_session(listed[1].id, days=30) is not None
    assert calls == ([{"newest": 601}, "undated"] if new_package else [{}, {}])


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def _list_with_reads(monkeypatch, paths: list[Path], activity: dict[str, float], limit):
    """List through the CLI provider; return the scan and the names read."""
    provider = CLIExternalSessionProvider()
    read: list[str] = []

    def read_transcript(path: str) -> dict:
        name = Path(path).name
        read.append(name)
        return {
            **_transcript(path),
            "session_id": name,
            "last_activity": _iso(activity[name]),
        }

    monkeypatch.setattr(
        provider,
        "_discover_paths",
        lambda days, **kw: [{"path": str(p)} for p in paths],
    )
    monkeypatch.setattr(provider, "_read_transcript_cli", read_transcript)
    return provider.list_sessions(limit=limit), read


def _files(tmp_path: Path, count: int) -> list[Path]:
    """Transcripts, newest first, one second apart."""
    paths = [tmp_path / f"{i}.jsonl" for i in range(count)]
    for i, path in enumerate(paths):
        path.write_text("{}\n")
        os.utime(path, (1_000_000 - i, 1_000_000 - i))
    return paths


def test_listing_stops_reading_when_no_older_file_can_enter(monkeypatch, tmp_path):
    paths = _files(tmp_path, 60)
    activity = {p.name: p.stat().st_mtime for p in paths}
    items, read = _list_with_reads(monkeypatch, paths, activity, limit=10)
    assert [i.session_id for i in items] == [p.name for p in paths[:10]]
    assert items.truncated
    assert len(read) < 10 + external_sessions._CLI_READERS


def test_listing_reads_on_past_files_touched_later(monkeypatch, tmp_path):
    """A copied or touched file is newer than its last event."""
    paths = _files(tmp_path, 30)
    activity = {p.name: p.stat().st_mtime for p in paths}
    for path in paths[:5]:
        activity[path.name] -= 1000
    items, _ = _list_with_reads(monkeypatch, paths, activity, limit=5)
    assert [i.session_id for i in items] == [p.name for p in paths[5:10]]


def test_listing_stops_early_beside_a_directory_and_a_vanished_file(
    monkeypatch, tmp_path
):
    """Neither has a usable file time: appending to a file inside a directory
    does not change the directory's time. Both are read, the rest still stops."""
    paths = _files(tmp_path, 60)
    activity = {p.name: p.stat().st_mtime for p in paths}
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    os.utime(session_dir, (1000, 1000))
    activity["session"] = 2_000_000
    gone = tmp_path / "gone.jsonl"
    activity["gone.jsonl"] = 5
    items, read = _list_with_reads(
        monkeypatch, [*paths, session_dir, gone], activity, limit=3
    )
    assert [i.session_id for i in items] == ["session", "0.jsonl", "1.jsonl"]
    assert len(read) < 5 + external_sessions._CLI_READERS


def test_listing_with_limit_zero_is_empty(monkeypatch, tmp_path):
    paths = _files(tmp_path, 3)
    activity = {p.name: p.stat().st_mtime for p in paths}
    items, _ = _list_with_reads(monkeypatch, paths, activity, limit=0)
    assert items == []
    assert items.truncated


def test_id_lookup_is_not_limited_to_the_newest_paths(monkeypatch):
    """Paths are only hashed, so an old session stays reachable by its id."""
    provider = CLIExternalSessionProvider()
    paths = [f"/synthetic/{i}.jsonl" for i in range(5000)]
    monkeypatch.setattr(
        provider, "_discover_paths", lambda days, **kw: [{"path": p} for p in paths]
    )
    reads: list[str] = []

    def read(path: str) -> dict:
        reads.append(path)
        return _transcript(path)

    monkeypatch.setattr(provider, "_read_transcript_cli", read)
    assert provider.get_session(_make_external_session_id(paths[-1])) is not None
    assert reads == [paths[-1]]


@pytest.mark.skipif(sys.platform != "linux", reason="uses PR_SET_PDEATHSIG")
def test_killed_server_leaves_no_cli_process(tmp_path):
    """A scan must not keep reading the disk after its server was SIGKILLed."""
    pid_file = tmp_path / "pid"
    fake = tmp_path / "bin" / "gptme-sessions"
    fake.parent.mkdir()
    fake.write_text(
        f"#!/bin/sh\necho $$ > '{pid_file}.tmp'\nmv '{pid_file}.tmp' '{pid_file}'\nexec sleep 60\n"
    )
    fake.chmod(0o755)
    code = (
        "from gptme.server.external_sessions import CLIExternalSessionProvider as P\n"
        "P()._run_cli(['discover'])\n"
    )
    env = {**os.environ, "PATH": f"{fake.parent}{os.pathsep}{os.environ['PATH']}"}
    server = subprocess.Popen([sys.executable, "-c", code], env=env)
    child = 0
    try:
        deadline = time.monotonic() + 30
        while not pid_file.exists():
            assert server.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        child = int(pid_file.read_text())
        assert _running(child)
        server.kill()
        server.wait()
        deadline = time.monotonic() + 10
        while _running(child) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _running(child)
    finally:
        server.kill()
        if child and _running(child):
            os.kill(child, signal.SIGKILL)


def _running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"  # a zombie has ended
