"""External session discovery asks for no more transcripts than it uses."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
