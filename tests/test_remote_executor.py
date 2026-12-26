"""Tests for the opt-in remote tool executor (GPTME_TOOL_EXECUTOR)."""

import os
import socket
import struct
import subprocess
import sys
import threading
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
            state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[2]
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


def test_python_accepts_the_cwd_its_own_shell_reported(tmp_path):
    """After an approved ``cd`` outside the root, Python is sent that cwd.

    The client sends ``ShellResult.cwd`` for the next Python cell. The shell is
    allowed to leave the workspace root, so refusing that directory would lock
    Python out until the model happened to ``cd`` back.
    """
    from gptme.tools.remote_executor import _Executor

    root = (tmp_path / "ws").resolve()
    outside = (tmp_path / "elsewhere").resolve()
    root.mkdir()
    outside.mkdir()
    ex = _Executor(root)
    try:
        shell = ex.sessions.shell("s", str(root))
        shell.run(f"cd {outside}")
        live = str(shell.get_cwd())
        assert live == str(outside)
        assert ex._request_cwd("s", "python", live) == live
        # Only the directory this session's shell reported is exempt.
        with pytest.raises(ValueError, match="outside executor workspace root"):
            ex._request_cwd("s", "python", "/etc")
        with pytest.raises(ValueError, match="outside executor workspace root"):
            ex._request_cwd("other-session", "python", live)
    finally:
        ex.sessions.close_all()


def test_close_session_keeps_the_lock_a_waiting_request_holds(tmp_path):
    """A request queued on the old lock must not run beside a fresh one."""
    from gptme.tools.remote_executor import _Sessions

    sessions = _Sessions()
    queued = sessions.session_lock("s")
    sessions.close_session("s")
    assert sessions.session_lock("s") is queued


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
            state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[2]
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


def test_handler_reports_an_oversized_response(tmp_path, monkeypatch):
    """A response over MAX_FRAME_BYTES is reported, not silently dropped."""
    from types import SimpleNamespace

    import gptme.tools.remote_executor as remote_executor

    ex = remote_executor._Executor(tmp_path)
    # The request and the truncation report fit under the cap; only the real
    # response exceeds it.
    monkeypatch.setattr(ex, "handle", lambda conn, req: {"ok": True, "out": "x" * 4096})
    monkeypatch.setattr(remote_executor, "MAX_FRAME_BYTES", 256)
    a, b = socket.socketpair()
    try:
        send_frame(b, {"op": "ping"})
        handler = remote_executor._Handler.__new__(remote_executor._Handler)
        handler.request = a
        handler.server = SimpleNamespace(executor=ex)  # type: ignore[assignment]
        handler.handle()  # must not raise
        b.settimeout(0.5)
        response = recv_frame(b)
        assert response["ok"] is False
        assert "too large" in response["error"]
    finally:
        a.close()
        b.close()


def test_shell_request_cwd_outside_root_does_not_lock_the_session(tmp_path):
    """After a `cd` outside the root, later requests still run in the shell."""
    from gptme.tools.remote_executor import _Executor

    ws = tmp_path / "ws"
    ws.mkdir()
    ex = _Executor(ws)
    a, b = socket.socketpair()
    try:
        first = ex.handle(
            a,
            {
                "op": "shell",
                "session": "s",
                "cwd": str(ws),
                "command": "cd /tmp && pwd",
            },
        )
        assert first is not None and first["ok"] is True
        # A request whose cwd is outside the configured root: the shell's live
        # cwd wins, so the call must not be rejected.
        second = ex.handle(
            a, {"op": "shell", "session": "s", "cwd": "/", "command": "pwd"}
        )
        assert second is not None and second["ok"] is True
        assert second["stdout"].strip() == "/tmp"
    finally:
        ex.sessions.close_all()
        a.close()
        b.close()


def test_close_session_skips_a_busy_session(tmp_path):
    from gptme.tools.remote_executor import _Executor

    ex = _Executor(tmp_path)
    a, b = socket.socketpair()
    try:
        lock = ex.sessions.session_lock("s")
        assert lock.acquire(blocking=False)
        try:
            result = ex.handle(a, {"op": "close_session", "session": "s"})
        finally:
            lock.release()
        assert result == {"ok": False, "error": "session is busy; not closed"}
    finally:
        a.close()
        b.close()


def test_handle_drops_a_request_whose_client_disconnected(tmp_path):
    from gptme.tools.remote_executor import _Executor

    ex = _Executor(tmp_path)
    a, b = socket.socketpair()
    try:
        b.close()
        # The client interrupted while the request waited for the session lock.
        assert (
            ex.handle(
                a,
                {
                    "op": "shell",
                    "session": "s",
                    "cwd": str(tmp_path),
                    "command": "true",
                },
            )
            is None
        )
    finally:
        ex.sessions.close_all()
        a.close()
        b.close()


def test_current_session_id_is_per_process_without_a_conversation(monkeypatch):
    import gptme.tools.remote_executor as remote_executor
    from gptme.logmanager import LogManager
    from gptme.tools import shell_background

    monkeypatch.setattr(remote_executor, "_fallback_session_id", None)
    monkeypatch.setattr(shell_background, "_current_conversation_id", lambda: None)
    monkeypatch.setattr(LogManager, "get_current_log", classmethod(lambda cls: None))

    session_id = remote_executor.current_session_id()
    assert session_id == f"cli-{os.getpid()}"
    # Stable for the process, so its shell is reused, and never the shared
    # "default" key two CLI processes used to collide on.
    assert remote_executor.current_session_id() == session_id


def test_recv_frame_deadline_while_the_socket_is_silent():
    a, b = socket.socketpair()
    try:
        a.settimeout(0.05)
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            recv_frame(a, deadline=start + 0.3)
        assert time.monotonic() - start < 5
    finally:
        a.close()
        b.close()


def test_shell_tool_sends_the_workspace_cwd_not_the_live_cwd(monkeypatch, tmp_path):
    """The request cwd only seeds a new shell; a remote `cd` must not be sent."""
    from types import SimpleNamespace

    import gptme.tools.remote_executor as remote_executor
    from gptme.tools import shell as shell_mod
    from gptme.util import workspace as workspace_mod

    captured: list[str] = []

    class FakeRemote:
        def session_cwd(self, session: str, default: str) -> str:
            return "/tmp/somewhere-else"

        def run_shell(self, session, cwd, cmd, timeout):
            captured.append(cwd)
            return SimpleNamespace(returncode=0, stdout="", stderr="", cwd=None)

    monkeypatch.setattr(workspace_mod, "get_sandbox_root", lambda: tmp_path)
    monkeypatch.setattr(remote_executor, "current_session_id", lambda: "s")
    monkeypatch.setattr(shell_mod, "is_allowlisted", lambda cmd, cwd=None: False)

    messages = list(
        shell_mod._execute_shell_remote(
            FakeRemote(),  # type: ignore[arg-type]
            "pwd",
            None,
            None,
        )
    )
    assert messages
    assert captured == [str(tmp_path)]


def test_session_end_hooks_skip_remote_release_when_server_managed(
    monkeypatch, tmp_path
):
    """Server cleanup releases executor state itself, after its liveness check."""
    from types import SimpleNamespace
    from typing import cast

    import gptme.tools.remote_executor as remote_executor
    from gptme.logmanager import LogManager
    from gptme.tools.python import _session_end_ipython_cleanup
    from gptme.tools.shell import _session_end_shell_cleanup

    released: list[str] = []
    monkeypatch.setattr(remote_executor, "release_remote_session", released.append)
    manager = cast(LogManager, SimpleNamespace(logdir=tmp_path / "conv"))

    list(_session_end_shell_cleanup(manager, server_managed=True))
    list(_session_end_ipython_cleanup(manager, server_managed=True))
    assert released == []

    # CLI sessions have no server-managed cleanup, so the hook still releases.
    list(_session_end_shell_cleanup(manager))
    assert released == ["conv"]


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


def test_python_op_runs_in_the_session_kernel(tmp_path, monkeypatch):
    """The python op executes in the session's kernel and serializes images."""
    from types import SimpleNamespace

    from gptme.tools.remote_executor import _Executor

    ex = _Executor(tmp_path)
    kernel = ex.sessions.kernel("s")  # creates the cached backend
    calls: list[tuple[str, float | None]] = []

    def execute(code: str, timeout: float | None = None, **kwargs: object) -> object:
        calls.append((code, timeout))
        return SimpleNamespace(
            stdout="out",
            stderr="err",
            result_text="2",
            error=None,
            images=[
                SimpleNamespace(
                    data=b"\x89PNG", mime_type="image/png", output_type="display_data"
                )
            ],
            image_notices=["notice"],
        )

    monkeypatch.setattr(kernel, "execute", execute)
    a, b = socket.socketpair()
    try:
        result = ex.handle(
            a,
            {
                "op": "python",
                "session": "s",
                "cwd": str(tmp_path),
                "code": "1 + 1",
                "timeout": 5.0,
            },
        )
    finally:
        ex.sessions.close_all()
        a.close()
        b.close()
    assert result is not None and result["ok"] is True
    assert calls == [("1 + 1", 5.0)]
    assert result["result_text"] == "2"
    assert result["images"][0]["data"] == "iVBORw=="
    assert result["image_notices"] == ["notice"]


def test_run_cancellable_cancels_when_the_client_disconnects():
    from gptme.tools.remote_executor import _run_cancellable

    a, b = socket.socketpair()
    b.close()
    cancelled = threading.Event()

    def work() -> str:
        time.sleep(0.4)
        return "done"

    def cancel() -> None:
        cancelled.set()

    try:
        was_cancelled, _ = _run_cancellable(a, work, cancel)
    finally:
        a.close()
    assert was_cancelled is True
    assert cancelled.is_set()


def test_run_cancellable_survives_a_failing_cancel_and_reraises_work_errors():
    from gptme.tools.remote_executor import _run_cancellable

    a, b = socket.socketpair()
    b.close()

    def work() -> str:
        time.sleep(0.4)
        return "done"

    def cancel() -> None:
        raise RuntimeError("cancel failed")

    try:
        assert _run_cancellable(a, work, cancel)[0] is True
    finally:
        a.close()

    a, b = socket.socketpair()
    try:

        def boom() -> str:
            raise ValueError("work failed")

        with pytest.raises(ValueError, match="work failed"):
            _run_cancellable(a, boom, lambda: None)
    finally:
        a.close()
        b.close()


def test_client_gone_detects_a_closed_socket():
    from gptme.tools.remote_executor import _client_gone

    a, b = socket.socketpair()
    a.close()
    try:
        assert _client_gone(a) is True
    finally:
        b.close()


def test_client_gone_works_for_fds_above_fd_setsize():
    """A long-lived daemon's connections get fds >= 1024; select() would raise there."""
    import resource

    from gptme.tools.remote_executor import _client_gone

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 1100
    if soft < target + 1:
        if hard != resource.RLIM_INFINITY and hard < target + 1:
            pytest.skip("RLIMIT_NOFILE too low to exceed FD_SETSIZE")
        resource.setrlimit(resource.RLIMIT_NOFILE, (target + 1, hard))
    a, b = socket.socketpair()
    high = os.dup2(a.fileno(), target)
    a.close()
    conn = socket.socket(fileno=high)
    try:
        assert conn.fileno() >= 1024
        assert _client_gone(conn) is False  # live peer, nothing pending
        b.sendall(b"x")
        assert _client_gone(conn) is False  # pending data is not a disconnect
        b.close()
        conn.recv(1)
        assert _client_gone(conn) is True  # peer closed
    finally:
        conn.close()
        b.close()
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def _serve_once(handler) -> tuple[socket.socket, Path]:
    """Start a one-shot unix server that calls *handler* on the accepted conn."""
    sock_path = Path(f"/tmp/gptme-exec-fake-{os.getpid()}-{time.monotonic_ns()}.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    server.listen(1)

    def run() -> None:
        try:
            conn, _ = server.accept()
        except OSError:
            return
        try:
            handler(conn)
        finally:
            conn.close()
            server.close()
            sock_path.unlink(missing_ok=True)

    threading.Thread(target=run, daemon=True).start()
    return server, sock_path


def test_close_session_gives_up_quickly_on_a_hung_executor(monkeypatch):
    """close_session runs on server and health-monitor threads: bound it.

    A command's timeout plus the 30 s client grace is the wrong budget for a
    best-effort release; the executor here accepts the request and never replies.
    """
    import gptme.tools.remote_executor as remote_executor

    monkeypatch.setattr(remote_executor, "_CLOSE_SECONDS", 0.3)
    monkeypatch.setattr(remote_executor, "_POLL_SECONDS", 0.05)

    def silent(conn: socket.socket) -> None:
        assert recv_frame(conn)["op"] == "close_session"
        time.sleep(3.0)

    _, sock_path = _serve_once(silent)
    started = time.monotonic()
    with pytest.raises(RemoteExecutorError, match="did not respond in time"):
        RemoteExecutor(sock_path).close_session("s")
    assert time.monotonic() - started < 2.0


def test_call_reports_a_timeout_and_a_failed_response(monkeypatch, tmp_path):
    import gptme.tools.remote_executor as remote_executor

    monkeypatch.setattr(remote_executor, "CLIENT_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(remote_executor, "_POLL_SECONDS", 0.05)

    def silent(conn: socket.socket) -> None:
        recv_frame(conn)  # read the request, then never answer
        time.sleep(2.0)

    _, sock_path = _serve_once(silent)
    # timeout + CLIENT_GRACE_SECONDS (0.1) expires before the fake server answers.
    with pytest.raises(RemoteExecutorError, match="did not respond in time"):
        RemoteExecutor(sock_path)._call({"op": "ping"}, timeout=0.05)

    def refuse(conn: socket.socket) -> None:
        recv_frame(conn)

    _, sock_path = _serve_once(refuse)
    with pytest.raises(RemoteExecutorError, match="connection failed"):
        RemoteExecutor(sock_path).ping()

    def error_response(conn: socket.socket) -> None:
        recv_frame(conn)
        send_frame(conn, {"ok": False, "error": "nope"})

    _, sock_path = _serve_once(error_response)
    with pytest.raises(RemoteExecutorError, match="nope"):
        RemoteExecutor(sock_path).ping()


def test_handler_reports_an_executor_exception(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import gptme.tools.remote_executor as remote_executor

    ex = remote_executor._Executor(tmp_path)

    def boom(conn, req):
        raise RuntimeError("handler exploded")

    monkeypatch.setattr(ex, "handle", boom)
    a, b = socket.socketpair()
    try:
        send_frame(b, {"op": "ping"})
        handler = remote_executor._Handler.__new__(remote_executor._Handler)
        handler.request = a
        handler.server = SimpleNamespace(executor=ex)  # type: ignore[assignment]
        handler.handle()
        response = recv_frame(b)
    finally:
        a.close()
        b.close()
    assert response["ok"] is False
    assert "handler exploded" in response["error"]


def test_current_session_id_prefers_the_conversation_then_the_logdir(monkeypatch):
    import gptme.tools.remote_executor as remote_executor
    from gptme.logmanager import LogManager
    from gptme.tools import shell_background

    monkeypatch.setattr(shell_background, "_current_conversation_id", lambda: "conv")
    assert remote_executor.current_session_id() == "conv"

    monkeypatch.setattr(shell_background, "_current_conversation_id", lambda: None)
    manager = type("M", (), {"logdir": Path("/logs/2026-12-22/abc")})()
    monkeypatch.setattr(LogManager, "get_current_log", classmethod(lambda cls: manager))
    assert remote_executor.current_session_id() == "abc"


@pytest.mark.slow
def test_workspace_switch_replaces_remote_shell_and_confirmation(executor, monkeypatch):
    from gptme.tools.shell import _confirmation_workspace, execute_shell_impl
    from gptme.util.workspace import current_workspace, start_workspace_context

    client, ws = executor
    other = ws.parent / "other"
    other.mkdir()
    sub = ws / "sub"
    sub.mkdir()
    monkeypatch.setenv(ENV_VAR, f"unix://{client.socket_path}")
    start_workspace_context(ws, ws)
    list(execute_shell_impl("cd sub; export OLD_WORKSPACE=old", None, 30))
    assert _confirmation_workspace() == sub
    # Same conversation, new configured workspace (the server worker reset).
    start_workspace_context(other, other)
    assert _confirmation_workspace() == other
    messages = list(execute_shell_impl("pwd; echo ${OLD_WORKSPACE-unset}", None, 30))
    output = "\n".join(m.content for m in messages)
    assert str(other) in output
    assert "unset" in output
    assert current_workspace() == other
    # Ordinary cd within the new workspace must still persist across calls.
    nested = other / "nested"
    nested.mkdir()
    list(execute_shell_impl("cd nested", None, 30))
    assert _confirmation_workspace() == nested
    # Python can be the first tool after the next workspace change. It must
    # reset the old shell too, before a later shell request consults live cwd.
    from gptme.tools.python import execute_python

    pytest.importorskip("ipykernel")
    start_workspace_context(ws, ws)
    marker = ws.parent / "python-cwd"
    list(
        execute_python(
            f"import os; from pathlib import Path; Path({str(marker)!r}).write_text(os.getcwd())",
            [],
            None,
        )
    )
    assert marker.read_text() == str(ws)
    messages = list(execute_shell_impl("pwd", None, 30))
    assert str(ws) in "\n".join(m.content for m in messages)
    assert _confirmation_workspace() == ws


@pytest.mark.slow
def test_python_disconnect_during_real_kernel_startup_never_sends_cell(
    tmp_path, monkeypatch
):
    pytest.importorskip("ipykernel")
    from gptme.tools.python_kernel import KernelBackend
    from gptme.tools.remote_executor import _Executor

    ex = _Executor(tmp_path)
    entered = threading.Event()
    proceed = threading.Event()
    original = KernelBackend._ensure_started

    def delayed_start(self):
        entered.set()
        assert proceed.wait(20)
        original(self)

    monkeypatch.setattr(KernelBackend, "_ensure_started", delayed_start)
    marker = tmp_path / "cancelled-cell-ran"
    a, b = socket.socketpair()
    results = []
    errors = []

    def request():
        try:
            results.append(
                ex.handle(
                    a,
                    {
                        "op": "python",
                        "session": "startup-cancel",
                        "cwd": str(tmp_path),
                        "code": f"from pathlib import Path; Path({str(marker)!r}).touch()",
                        "timeout": 30,
                    },
                )
            )
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=request)
    try:
        worker.start()
        assert entered.wait(10)
        b.close()
        # Let the disconnect monitor attempt its pre-startup interrupt.
        time.sleep(0.3)
        proceed.set()
        worker.join(45)
        assert not worker.is_alive()
        assert not errors
        assert results == [None]
        assert not marker.exists(), "cancelled cell executed after kernel startup"
        # Cancelling startup must not poison the next cell's execution.
        c, d = socket.socketpair()
        try:
            result = ex.handle(
                c,
                {
                    "op": "python",
                    "session": "startup-cancel",
                    "cwd": str(tmp_path),
                    "code": "6 * 7",
                    "timeout": 30,
                },
            )
            assert result is not None and result["result_text"] == "42"
        finally:
            c.close()
            d.close()
    finally:
        proceed.set()
        worker.join(45)
        ex.sessions.close_all()
        a.close()
        b.close()


def test_run_python_forgets_the_remembered_cwd_when_the_workspace_changes(tmp_path):
    client = RemoteExecutor(tmp_path / "unused.sock")
    sent: list[dict] = []

    def fake_call(request: dict, timeout: float | None, **_: object) -> dict:
        sent.append(request)
        return {"ok": True, "stdout": "o", "stderr": "", "result_text": "1"}

    client._call = fake_call  # type: ignore[method-assign,assignment]
    ws_a, ws_b = str(tmp_path / "a"), str(tmp_path / "b")

    # Without a workspace the request carries none and the cwd map is untouched.
    result = client.run_python("s", ws_a, "1", 5.0)
    assert "workspace" not in sent[-1]
    assert (result.stdout, result.result_text, result.images) == ("o", "1", [])

    client.run_python("s", ws_a, "1", 5.0, workspace=ws_a)
    assert sent[-1]["workspace"] == ws_a
    client._remember_cwd("s", str(tmp_path / "a" / "sub"))
    # Same workspace again: the remembered live cwd survives.
    client.run_python("s", ws_a, "1", 5.0, workspace=ws_a)
    assert client.session_cwd("s", ws_a) == str(tmp_path / "a" / "sub")
    # A different workspace is a new seed, so the old live cwd must go.
    client.run_python("s", ws_b, "1", 5.0, workspace=ws_b)
    assert client.session_cwd("s", ws_b) == ws_b


def test_a_workspace_change_replaces_the_executor_session(tmp_path):
    from gptme.tools.remote_executor import _Executor

    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()
    ex = _Executor(tmp_path)
    a, b = socket.socketpair()
    try:

        def run(ws: Path, command: str) -> dict | None:
            return ex.handle(
                a,
                {
                    "op": "shell",
                    "session": "w",
                    "workspace": str(ws),
                    "cwd": str(ws),
                    "command": command,
                    "timeout": 30,
                },
            )

        first = run(ws_a, "export MARK=kept; pwd")
        assert first is not None and first["stdout"].strip() == str(ws_a)
        same = run(ws_a, 'echo "$MARK"')
        assert same is not None and same["stdout"].strip() == "kept"
        # New workspace: the old shell (and its exported state) is released.
        moved = run(ws_b, 'echo "[$MARK]"; pwd')
        assert moved is not None
        assert moved["stdout"].split() == ["[]", str(ws_b)]
    finally:
        ex.sessions.close_all()
        a.close()
        b.close()


def test_handler_drops_an_unreadable_request_and_a_cancelled_response(tmp_path):
    from types import SimpleNamespace

    from gptme.tools.remote_executor import _Executor, _Handler

    ex = _Executor(tmp_path)
    ex.handle = lambda conn, req: None  # type: ignore[method-assign]

    def serve_one(write: bytes | dict | None) -> bytes:
        a, b = socket.socketpair()
        try:
            if isinstance(write, dict):
                send_frame(b, write)
            elif write is not None:
                b.sendall(write)
            b.shutdown(socket.SHUT_WR)
            handler = _Handler.__new__(_Handler)
            handler.request = a
            handler.server = SimpleNamespace(executor=ex)  # type: ignore[assignment]
            handler.handle()
            a.close()  # the real server closes the connection after handling
            b.settimeout(5)
            return b.recv(4096)
        finally:
            a.close()
            b.close()

    # A truncated frame header: nothing is answered, nothing raises.
    assert serve_one(b"\x00") == b""
    # The executor reports the request as cancelled: no response is written.
    assert serve_one({"op": "shell"}) == b""


def test_call_propagates_a_keyboard_interrupt_and_closes_the_socket(
    tmp_path, monkeypatch
):
    import gptme.tools.remote_executor as remote_executor

    def silent(conn: socket.socket) -> None:
        recv_frame(conn)
        time.sleep(1.0)

    _, sock_path = _serve_once(silent)

    def interrupted(*_: object, **__: object) -> dict:
        raise KeyboardInterrupt

    monkeypatch.setattr(remote_executor, "recv_frame", interrupted)
    with pytest.raises(KeyboardInterrupt):
        RemoteExecutor(sock_path)._call({"op": "ping"}, timeout=5)


@pytest.mark.parametrize("via", ["shell", "python"])
def test_a_rejected_workspace_switch_keeps_the_confirmed_cwd(tmp_path, via):
    """A→B rejected by the executor must not forget where A's shell really is."""
    client = RemoteExecutor(tmp_path / "unused.sock")
    ws_a, ws_b = str(tmp_path / "a"), str(tmp_path / "b")
    reject = False

    def fake_call(request: dict, timeout: float | None, **_: object) -> dict:
        if reject:
            raise RemoteExecutorError("cwd outside executor workspace root")
        return {
            "ok": True,
            "stdout": "",
            "stderr": "",
            "returncode": 0,
            "cwd": "/etc",
        }

    client._call = fake_call  # type: ignore[method-assign,assignment]

    def run(ws: str) -> None:
        if via == "shell":
            client.run_shell("s", ws, "cd /etc", 5.0)
        else:
            client.run_python("s", ws, "1", 5.0, workspace=ws)

    run(ws_a)
    if via == "python":
        client._remember_cwd("s", "/etc")  # a prior shell cell reported it
    assert client.session_cwd("s", ws_a) == "/etc"
    reject = True
    with pytest.raises(RemoteExecutorError):
        run(ws_b)
    # Back in A: relative paths must still be judged against the live /etc.
    assert client.session_cwd("s", ws_a) == "/etc"
