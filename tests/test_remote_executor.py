"""Tests for the opt-in remote tool executor (GPTME_TOOL_EXECUTOR)."""

import os
import socket
import struct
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
    # ``$PPID`` inside the executor shell is the daemon process itself, so this
    # reads the environment a tool would reach through /proc. Grep the real
    # variable names and assert on the outcome: a wrong name or an ignored exit
    # status would make this test pass no matter what the daemon inherited.
    res = client.run_shell(
        "t1",
        str(ws),
        'echo "tok=[$GPTME_SERVER_TOKEN] key=[$LLM_PROXY_API_KEY]"; '
        "tr '\\0' '\\n' < /proc/$PPID/environ "
        '| grep -E "^(GPTME_SERVER_TOKEN|LLM_PROXY_API_KEY)=" '
        "|| echo no-server-secrets-in-daemon-environ",
        timeout=30,
    )
    assert res.returncode == 0
    assert "tok=[] key=[]" in res.stdout
    assert "no-server-secrets-in-daemon-environ" in res.stdout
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


def test_close_session_releases_the_executor_shell(executor):
    """A finished conversation must not leave a bash behind in the executor."""
    client, ws = executor
    r = client.run_shell("closer", str(ws), "echo $$", timeout=30)
    pid = int(r.stdout.strip())
    os.kill(pid, 0)  # alive
    client.close_session("closer")
    deadline = time.monotonic() + 15
    while True:
        try:
            os.kill(pid, 0)
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
            if state == "Z":
                break
        except (ProcessLookupError, FileNotFoundError):
            break
        assert time.monotonic() < deadline, "shell survived close_session"
        time.sleep(0.1)


def test_close_session_is_idempotent(executor):
    client, _ws = executor
    client.close_session("never-seen")
    client.close_session("never-seen")


def test_session_cwd_tracks_remote_cd(executor, tmp_path):
    """The server needs the executor's cwd to make confirmation decisions."""
    client, ws = executor
    sub = ws / "sub"
    sub.mkdir()
    assert client.session_cwd("cwdtrack", str(ws)) == str(ws)
    client.run_shell("cwdtrack", str(ws), "cd sub", timeout=30)
    assert client.session_cwd("cwdtrack", str(ws)) == str(sub.resolve())


def test_confirmation_workspace_follows_remote_cd(executor, monkeypatch):
    """Regression: the confirmation cwd must be the executor's, not the server's.

    With the executor configured the persistent shell does the ``cd``, so a
    later ``cat passwd`` runs in the executor's directory. Deciding the
    allowlist from the server shell's cwd would auto-approve a path that is not
    in the workspace at all.
    """
    from gptme.tools.shell import _confirmation_workspace, execute_shell_impl

    client, ws = executor
    monkeypatch.setenv(ENV_VAR, f"unix://{client.socket_path}")
    monkeypatch.chdir(ws)
    list(execute_shell_impl("cd /etc", None, 30))
    assert _confirmation_workspace() == Path("/etc")


def test_confirmation_workspace_is_local_shell_without_executor(monkeypatch, tmp_path):
    from gptme.tools.shell import _confirmation_workspace, get_shell

    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    assert _confirmation_workspace() == get_shell().get_cwd()


def test_misconfigured_executor_reports_a_tool_error(monkeypatch, tmp_path):
    """A malformed GPTME_TOOL_EXECUTOR must not raise out of the tool."""
    from gptme.tools.shell import execute_shell, execute_shell_impl

    monkeypatch.setenv(ENV_VAR, "unix://relative.sock")
    monkeypatch.chdir(tmp_path)
    msgs = list(execute_shell_impl("echo hi", None, 30))
    assert "Error:" in msgs[-1].content
    assert ENV_VAR in msgs[-1].content
    msgs = list(
        execute_shell("echo hi", None, {"command": "echo hi", "background": "true"})
    )
    assert any("Error:" in m.content for m in msgs)


def test_misconfigured_executor_reports_a_python_tool_error(monkeypatch, tmp_path):
    from gptme.tools.python import execute_python

    monkeypatch.setenv(ENV_VAR, "unix://relative.sock")
    monkeypatch.chdir(tmp_path)
    msgs = list(execute_python("1 + 1", [], {}))
    assert any("Error:" in m.content for m in msgs)


def test_executor_handle_ops(tmp_path):
    from gptme.tools.remote_executor import _Executor

    ex = _Executor(tmp_path)
    a, b = socket.socketpair()
    try:
        assert ex.handle(a, {"op": "ping"}) == {"ok": True}
        # No cwd needed to release a session.
        assert ex.handle(a, {"op": "close_session", "session": "s"}) == {"ok": True}
        with pytest.raises(ValueError, match="unknown op"):
            ex.handle(a, {"op": "nope", "cwd": str(tmp_path)})
    finally:
        a.close()
        b.close()


def test_handler_serves_one_request(tmp_path):
    from types import SimpleNamespace

    from gptme.tools.remote_executor import _Executor, _Handler

    ex = _Executor(tmp_path)
    a, b = socket.socketpair()
    try:
        # The client writes on one end; the handler serves the other.
        send_frame(b, {"op": "ping"})
        handler = _Handler.__new__(_Handler)
        handler.request = a
        handler.server = SimpleNamespace(executor=ex)  # type: ignore[assignment]
        handler.handle()
        assert recv_frame(b) == {"ok": True}
    finally:
        a.close()
        b.close()


def test_handler_swallows_an_oversized_response(tmp_path, monkeypatch):
    """A response over MAX_FRAME_BYTES must not escape the handler."""
    from types import SimpleNamespace

    import gptme.tools.remote_executor as remote_executor

    ex = remote_executor._Executor(tmp_path)
    # The request fits under the cap; only the response exceeds it.
    monkeypatch.setattr(ex, "handle", lambda conn, req: {"ok": True, "out": "x" * 256})
    monkeypatch.setattr(remote_executor, "MAX_FRAME_BYTES", 64)
    a, b = socket.socketpair()
    try:
        send_frame(b, {"op": "ping"})
        handler = remote_executor._Handler.__new__(remote_executor._Handler)
        handler.request = a
        handler.server = SimpleNamespace(executor=ex)  # type: ignore[assignment]
        handler.handle()  # must not raise
        b.settimeout(0.5)
        with pytest.raises(socket.timeout):
            b.recv(4)
    finally:
        a.close()
        b.close()


def test_recv_frame_rejects_bad_frames():
    a, b = socket.socketpair()
    try:
        a.sendall(struct.pack(">I", 1_000_000_000))
        with pytest.raises(RemoteExecutorError, match="frame too large"):
            recv_frame(b)
    finally:
        a.close()
        b.close()
    a, b = socket.socketpair()
    try:
        send_frame(a, [1, 2])  # type: ignore[arg-type]
        with pytest.raises(RemoteExecutorError, match="not a JSON object"):
            recv_frame(b)
    finally:
        a.close()
        b.close()
    a, b = socket.socketpair()
    b.close()
    with pytest.raises(ConnectionError, match="closed mid-frame"):
        recv_frame(a)
    a.close()


def test_serve_creates_a_private_socket_and_cleans_up(tmp_path, monkeypatch):
    import gptme.tools.remote_executor as remote_executor

    sock = tmp_path / "nested" / "exec.sock"
    seen: dict[str, object] = {}

    def fake_serve_forever(self) -> None:
        seen["mode"] = oct(sock.stat().st_mode & 0o777)
        seen["executor"] = type(self.executor).__name__

    monkeypatch.setattr(remote_executor._Server, "serve_forever", fake_serve_forever)
    remote_executor.serve(sock, tmp_path)
    assert seen == {"mode": "0o600", "executor": "_Executor"}
    assert not sock.exists()  # unlinked on shutdown


def test_main_parses_mode_and_workspace_root(tmp_path, monkeypatch):
    import gptme.tools.remote_executor as remote_executor

    seen: dict[str, object] = {}

    def fake_serve(socket_path, workspace_root=None, mode=0o600) -> None:
        seen.update(socket_path=socket_path, workspace_root=workspace_root, mode=mode)

    monkeypatch.setattr(remote_executor, "serve", fake_serve)
    rc = remote_executor.main(
        [
            "--socket",
            str(tmp_path / "s.sock"),
            "--workspace-root",
            str(tmp_path),
            "--mode",
            "640",
        ]
    )
    assert rc == 0
    assert seen == {
        "socket_path": tmp_path / "s.sock",
        "workspace_root": tmp_path,
        "mode": 0o640,
    }


def test_sessions_close_all_and_close_session_survive_close_errors():
    from gptme.tools.remote_executor import _Sessions

    class _Boom:
        def close(self) -> None:
            raise RuntimeError("close failed")

        def shutdown(self) -> None:
            raise RuntimeError("shutdown failed")

    sessions = _Sessions()
    sessions._shells["a"] = _Boom()
    sessions._kernels["a"] = _Boom()
    sessions.session_lock("a")
    sessions.close_session("a")  # errors swallowed
    assert sessions._shells == {} and sessions._kernels == {}
    sessions._shells["b"] = _Boom()
    sessions._kernels["b"] = _Boom()
    sessions.close_all()  # errors swallowed
    assert sessions._shells == {} and sessions._kernels == {}


def test_release_remote_session_noop_and_errors(monkeypatch):
    from gptme.tools.remote_executor import release_remote_session

    monkeypatch.delenv(ENV_VAR, raising=False)
    release_remote_session("s")  # unconfigured: no-op
    monkeypatch.setenv(ENV_VAR, "unix://relative.sock")
    release_remote_session("s")  # malformed: swallowed
    monkeypatch.setenv(ENV_VAR, "unix:///tmp/definitely-not-a-socket.sock")
    release_remote_session("s")  # unreachable: swallowed
