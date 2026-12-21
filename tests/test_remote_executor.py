"""Tests for the opt-in remote tool executor (GPTME_TOOL_EXECUTOR)."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from gptme.tools.remote_executor import (
    ENV_VAR,
    RemoteExecutor,
    RemoteExecutorError,
    get_remote_executor,
    parse_executor_address,
    recv_frame,
    send_frame,
)

SECRET = "server-secret-do-not-leak"


def _clean_env() -> dict[str, str]:
    """Executor env: what a separate container would have, minus server secrets."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "VIRTUAL_ENV", "PYTHONPATH", "TMPDIR")
    return {k: v for k, v in os.environ.items() if k in keep}


@pytest.fixture
def executor(tmp_path: Path) -> Iterator[tuple[RemoteExecutor, Path]]:
    # AF_UNIX paths are length-limited; keep it short under /tmp
    sock = Path(f"/tmp/gptme-exec-{os.getpid()}-{time.monotonic_ns()}.sock")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    proc = subprocess.Popen(
        [sys.executable, "-m", "gptme.tools.remote_executor", "--socket", str(sock)],
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        client = RemoteExecutor(sock)
        deadline = time.monotonic() + 30
        while True:
            try:
                client.ping()
                break
            except RemoteExecutorError:
                if time.monotonic() > deadline or proc.poll() is not None:
                    raise
                time.sleep(0.1)
        yield client, workspace
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        sock.unlink(missing_ok=True)


def test_parse_address():
    assert parse_executor_address("unix:///run/x.sock") == Path("/run/x.sock")
    with pytest.raises(RemoteExecutorError):
        parse_executor_address("tcp://host:1")
    with pytest.raises(RemoteExecutorError):
        parse_executor_address("unix://relative.sock")


def test_default_off(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert get_remote_executor() is None
    monkeypatch.setenv(ENV_VAR, "unix:///tmp/x.sock")
    assert get_remote_executor() is not None


def test_secret_not_visible_to_executor_tools(executor, monkeypatch):
    client, ws = executor
    monkeypatch.setenv("GPTME_SERVER_TOKEN", SECRET)
    monkeypatch.setenv("LLM_PROXY_API_KEY", SECRET)
    # Sanity: a local subprocess of this (server) process does see the secret.
    local = subprocess.run(
        ["sh", "-c", "echo $GPTME_SERVER_TOKEN"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert SECRET in local.stdout
    res = client.run_shell(
        "t1",
        str(ws),
        'echo "tok=[$GPTME_SERVER_TOKEN] key=[$LLM_PROXY_API_KEY]"; '
        "cat /proc/$PPID/environ 2>/dev/null | tr '\\0' '\\n' | grep -c SECRET=; true",
        timeout=30,
    )
    assert res.returncode == 0
    assert "tok=[] key=[]" in res.stdout
    assert SECRET not in res.stdout + res.stderr


def test_shell_roundtrip_state_and_exit_code(executor):
    client, ws = executor
    r = client.run_shell("s", str(ws), "export FOO=bar; echo hi", timeout=30)
    assert (r.returncode, r.stdout.strip()) == (0, "hi")
    r = client.run_shell("s", str(ws), "echo $FOO; pwd", timeout=30)
    assert r.stdout.split() == ["bar", str(ws.resolve())]
    r = client.run_shell("s", str(ws), "exit 3", timeout=30)
    assert r.returncode == 3
    # Sessions are isolated
    r = client.run_shell("other", str(ws), "echo [$FOO]", timeout=30)
    assert "[]" in r.stdout


def test_shell_timeout(executor):
    client, ws = executor
    t0 = time.monotonic()
    r = client.run_shell("to", str(ws), "sleep 30", timeout=1)
    assert time.monotonic() - t0 < 15
    assert r.returncode == -124


def test_shell_cancellation_kills_command(executor, tmp_path):
    client, ws = executor
    pidfile = tmp_path / "pid"
    s = socket.socket(socket.AF_UNIX)
    s.connect(str(client.socket_path))
    send_frame(
        s,
        {
            "op": "shell",
            "session": "cancel",
            "cwd": str(ws),
            "command": f"sleep 60 & echo $! > {pidfile}; wait",
            "timeout": 120,
        },
    )
    deadline = time.monotonic() + 15
    while not (pidfile.exists() and pidfile.read_text().strip()):
        assert time.monotonic() < deadline, "command never started"
        time.sleep(0.05)
    pid = int(pidfile.read_text())
    os.kill(pid, 0)  # alive
    s.close()  # cancel
    deadline = time.monotonic() + 15
    while True:
        try:
            os.kill(pid, 0)
            # zombie children still answer kill(0); check state
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
            if state == "Z":
                break
        except (ProcessLookupError, FileNotFoundError):
            break
        assert time.monotonic() < deadline, "command survived cancellation"
        time.sleep(0.1)


def test_workspace_root_enforced(tmp_path):
    from gptme.tools.remote_executor import _Executor

    ex = _Executor(tmp_path)
    assert ex._check_cwd(str(tmp_path / "a")) == str(tmp_path / "a")
    with pytest.raises(ValueError, match="outside executor workspace root"):
        ex._check_cwd("/etc")
    with pytest.raises(ValueError, match="absolute"):
        ex._check_cwd("relative")


def test_unreachable_executor_reports_error(tmp_path):
    client = RemoteExecutor(tmp_path / "nope.sock")
    with pytest.raises(RemoteExecutorError):
        client.run_shell("x", str(tmp_path), "true", timeout=1)


def test_frame_roundtrip():
    a, b = socket.socketpair()
    send_frame(a, {"x": "é", "n": [1, 2]})
    assert recv_frame(b) == {"x": "é", "n": [1, 2]}


def test_shell_tool_dispatches_to_executor(executor, monkeypatch):
    """The shell tool, configured via env, runs remotely and formats normally."""
    from gptme.tools.shell import execute_shell_impl

    client, ws = executor
    monkeypatch.setenv(ENV_VAR, f"unix://{client.socket_path}")
    monkeypatch.setenv("GPTME_SERVER_TOKEN", SECRET)
    monkeypatch.chdir(ws)
    msgs = list(execute_shell_impl('echo "t=[$GPTME_SERVER_TOKEN]"', None, 30))
    assert "t=[]" in msgs[-1].content
    assert SECRET not in msgs[-1].content


def test_background_shell_refused_with_executor(executor, monkeypatch):
    from gptme.tools.shell import execute_shell

    client, ws = executor
    monkeypatch.setenv(ENV_VAR, f"unix://{client.socket_path}")
    monkeypatch.chdir(ws)
    msgs = list(
        execute_shell("echo hi", None, {"command": "echo hi", "background": "true"})
    )
    assert any("GPTME_TOOL_EXECUTOR" in m.content for m in msgs)


def test_python_roundtrip_and_secret_isolation(executor, monkeypatch):
    pytest.importorskip("ipykernel")
    pytest.importorskip("jupyter_client")
    client, ws = executor
    monkeypatch.setenv("GPTME_SERVER_TOKEN", SECRET)
    r = client.run_python(
        "py",
        str(ws),
        "import os; print(repr(os.environ.get('GPTME_SERVER_TOKEN'))); 1+1",
        timeout=60,
    )
    assert "None" in r.stdout
    assert r.result_text == "2"
    r = client.run_python("py", str(ws), "x = 41", timeout=60)
    r = client.run_python("py", str(ws), "x + 1", timeout=60)
    assert r.result_text == "42"  # state persists per session
    r = client.run_python("py", str(ws), "import time; time.sleep(30)", timeout=2)
    assert r.error is not None or "imeout" in (r.stderr + str(r.error))
