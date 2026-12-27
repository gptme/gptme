#!/usr/bin/env python3
"""Smoke-test a frozen (PyInstaller) gptme-server: start it and check its log.

``gptme-server --help`` only exercises argument parsing. Hooks and plugin
entrypoints are imported by string at startup, so PyInstaller's static analysis
can miss them and the binary still passes ``--help`` (v0.34.0 shipped with 18
missing modules, see gptme/gptme#3883). This starts the server on a free
loopback port, waits for the API to answer, and fails if the startup log shows
a missing-module error.

Usage: smoke_frozen_server.py dist/gptme-server [--timeout 60]
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Missing-code errors in the startup log. The log is wrapped by a rich table,
# so match against whitespace-collapsed text rather than line by line.
MISSING_MODULE = re.compile(r"No module named '([\w.]+)'")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def api_answers(port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v2", timeout=2)
    except urllib.error.HTTPError:
        return True  # any HTTP response means the server is up
    except OSError:
        return False
    return True


def _plant_test_trajectory(home: Path) -> str:
    """Create a minimal Claude Code JSONL trajectory under ``home``."""
    session_id = "smoke-test-session-001"
    proj_dir = home / ".claude" / "projects" / "-tmp-smoke-test"
    proj_dir.mkdir(parents=True, exist_ok=True)
    traj = proj_dir / f"{session_id}.jsonl"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Pad content past CC_MIN_SESSION_SIZE (4096 B) so discovery does not skip it.
    padding = " " + ("smoke-test " * 300)
    records = [
        {
            "type": "user",
            "sessionId": session_id,
            "cwd": "/tmp/smoke-test",
            "timestamp": now,
            "message": {"role": "user", "content": "smoke test prompt" + padding},
        },
        {
            "type": "assistant",
            "sessionId": session_id,
            "cwd": "/tmp/smoke-test",
            "timestamp": now,
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "smoke test reply" + padding}],
            },
        },
    ]
    traj.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return session_id


def _verify_external_sessions(port: int, session_id: str, token: str) -> str | None:
    """Verify /api/v2/external-sessions list and detail against the planted trajectory.

    Returns an error string on failure, or None on success.
    """
    base = f"http://127.0.0.1:{port}"
    headers = {"Authorization": f"Bearer {token}"}
    try:
        req = urllib.request.Request(
            f"{base}/api/v2/external-sessions?refresh=1", headers=headers
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return f"external-sessions list returned HTTP {resp.status}"
            listing = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        return f"external-sessions list failed with HTTP {exc.code}: {body}"
    except Exception as exc:
        return f"external-sessions list error: {exc}"

    sessions = listing.get("sessions", [])
    match = next(
        (
            s
            for s in sessions
            if session_id in str(s.get("id", ""))
            or session_id in str(s.get("session_id", ""))
        ),
        None,
    )
    if match is None:
        return (
            f"planted trajectory {session_id!r} not found in "
            f"/api/v2/external-sessions ({len(sessions)} session(s) returned)"
        )

    ext_id = urllib.parse.quote(str(match["id"]), safe="")
    try:
        req = urllib.request.Request(
            f"{base}/api/v2/external-sessions/{ext_id}", headers=headers
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                return f"external-sessions detail returned HTTP {resp.status}"
            detail = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        return f"external-sessions detail failed with HTTP {exc.code}: {body}"
    except Exception as exc:
        return f"external-sessions detail error: {exc}"

    transcript = detail.get("transcript")
    if not isinstance(transcript, dict) or not (
        transcript.get("messages") or transcript.get("log")
    ):
        return f"external-sessions detail for {match['id']!r} returned no transcript messages"
    return None


def run_server(binary: Path, timeout: float) -> tuple[bool, str, str | None]:
    """Start the server, return (api_came_up, combined output, external_sessions_error)."""
    port = free_port()
    with (
        tempfile.TemporaryDirectory() as home,
        tempfile.NamedTemporaryFile("w+", encoding="utf-8", suffix=".log") as log,
    ):
        planted_id = _plant_test_trajectory(Path(home))
        token = "smoke-test-token"
        # Scrubbed env: a clean HOME and no provider keys, like a fresh install.
        env = {
            "HOME": home,
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LANG": "C.UTF-8",
            "GPTME_SERVER_TOKEN": token,
        }
        proc = subprocess.Popen(
            [
                str(binary.resolve()),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=home,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        served = False
        ext_err: str | None = None
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and proc.poll() is None:
                if api_answers(port):
                    served = True
                    time.sleep(2)  # let deferred startup registration log
                    ext_err = _verify_external_sessions(port, planted_id, token)
                    break
                time.sleep(0.5)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.seek(0)
        return served, log.read(), ext_err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("--timeout", type=float, default=60)
    args = ap.parse_args()

    served, output, ext_err = run_server(args.binary, args.timeout)
    text = " ".join(output.split())
    if "No module named" in text:
        # Names can be split by table wrapping, so the count is the reliable part.
        names = sorted(set(MISSING_MODULE.findall(text)))
        print(
            f"FAIL: {text.count('No module named')} missing-module error(s) "
            "in the startup log:"
        )
        for name in names:
            print(f"  {name}")
        return 1
    if not served:
        print(f"FAIL: API did not answer within {args.timeout:.0f}s. Log tail:")
        print(output[-2000:])
        return 1
    if ext_err is not None:
        print(f"FAIL: external-sessions end-to-end check failed: {ext_err}")
        return 1
    print(
        "OK: server started, no missing-module errors, external-sessions list/detail verified"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
