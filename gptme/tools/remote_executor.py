"""Opt-in remote tool executor: run shell and python outside the server's process.

By default gptme-server runs tools as subprocesses (or in-process) with the
server's uid, filesystem and environment. That means an approved tool call can
read whatever secrets the server process holds (bearer token, LLM proxy key).

Setting ``GPTME_TOOL_EXECUTOR=unix:///path/to/exec.sock`` makes the ``shell``
and ``ipython`` tools dispatch execution to a separate *executor* process that
listens on that socket. Run the executor in a second container (or under a
different uid) with its own environment::

    python -m gptme.tools.remote_executor --socket /run/gptme-tools/exec.sock

The server is the client; the executor listens and never calls back. The
confirmation prompt, denylist and output formatting stay on the server: only
the already-approved command or cell crosses the socket.

Wire format: length-prefixed JSON (4-byte big-endian length, then a UTF-8 JSON
object), one request per connection. The kernel RPC in ``python_kernel`` is a
host<->kernel bridge (pickle-based, calls registered host functions) and is not
suitable as a cross-boundary protocol. Cancellation: the client closes the
connection; the executor then interrupts the running command or cell.

This is an execution boundary, not a sandbox. It does not stop prompt
injection that uses the tools legitimately, and it does not help if the server
process itself is compromised. See ``docs/remote-tool-executor.rst``.
"""

import atexit
import base64
import json
import logging
import os
import socket
import socketserver
import struct
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_VAR = "GPTME_TOOL_EXECUTOR"
MAX_FRAME_BYTES = 64 * 1024 * 1024
# Slack added to the tool's own timeout before the client gives up on a silent
# executor, so the executor's timeout normally reports first.
CLIENT_GRACE_SECONDS = 30.0
_CONNECT_TIMEOUT = 10.0
# Releasing a session is best-effort cleanup that callers run on server and
# health-monitor threads, so a hung executor may cost seconds, not a command's
# full timeout plus grace.
_CLOSE_SECONDS = 5.0
# Socket reads poll in short slices so a thread blocked on a silent remote
# command returns to Python bytecode regularly; an interrupt raised into that
# thread from another (the TUI's Ctrl+C) only lands between slices.
_POLL_SECONDS = 0.25


class RemoteExecutorError(RuntimeError):
    """The executor is unreachable or returned a protocol/execution error."""


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------


def _recv_exact(sock: socket.socket, n: int, deadline: float | None = None) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except TimeoutError:
            if deadline is not None and time.monotonic() >= deadline:
                raise
            # A poll slice expired with no data: keep looping so this thread
            # executes bytecode and can be interrupted while the remote command
            # is still silent.
            continue
        if not chunk:
            raise ConnectionError("connection closed mid-frame")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, obj: dict[str, Any]) -> None:
    data = json.dumps(obj).encode("utf-8")
    if len(data) > MAX_FRAME_BYTES:
        raise RemoteExecutorError(f"frame too large ({len(data)} bytes)")
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_frame(sock: socket.socket, deadline: float | None = None) -> dict[str, Any]:
    (length,) = struct.unpack(">I", _recv_exact(sock, 4, deadline))
    if length > MAX_FRAME_BYTES:
        raise RemoteExecutorError(f"frame too large ({length} bytes)")
    obj = json.loads(_recv_exact(sock, length, deadline).decode("utf-8"))
    if not isinstance(obj, dict):
        raise RemoteExecutorError("frame is not a JSON object")
    return obj


# ---------------------------------------------------------------------------
# Client (runs in gptme-server / CLI)
# ---------------------------------------------------------------------------


def parse_executor_address(value: str) -> Path:
    """Parse ``unix:///abs/path.sock``; other schemes are rejected."""
    if not value.startswith("unix://"):
        raise RemoteExecutorError(
            f"{ENV_VAR} must be unix:///absolute/path.sock, got {value!r}"
        )
    path = value[len("unix://") :]
    if not path.startswith("/"):
        raise RemoteExecutorError(f"{ENV_VAR} socket path must be absolute: {value!r}")
    return Path(path)


@dataclass(frozen=True)
class ShellResult:
    returncode: int | None
    stdout: str
    stderr: str
    cwd: str | None


class RemoteExecutor:
    """Client for an executor daemon listening on a unix socket."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        # Last cwd the executor reported per session. The persistent shell
        # lives in the executor, so this is the only way the server can know
        # where a command will really run (confirmation/allowlist decisions).
        self._session_cwds: dict[str, str] = {}
        self._session_workspaces: dict[str, str] = {}
        self._cwd_lock = threading.Lock()

    def session_cwd(self, session: str, default: str) -> str:
        """Return the executor's cwd for *session*, or *default* if unknown."""
        with self._cwd_lock:
            if self._session_workspaces.get(session, default) != default:
                return default
            return self._session_cwds.get(session, default)

    def _accept_workspace(self, session: str, workspace: str) -> None:
        """Record *workspace* once the executor accepted it, dropping the old cwd."""
        with self._cwd_lock:
            if self._session_workspaces.get(session) != workspace:
                self._session_cwds.pop(session, None)
            self._session_workspaces[session] = workspace

    def _remember_cwd(self, session: str, cwd: str | None) -> None:
        if cwd:
            with self._cwd_lock:
                self._session_cwds[session] = cwd

    def close_session(self, session: str) -> None:
        """Release the executor's shell and kernel for *session*."""
        with self._cwd_lock:
            self._session_cwds.pop(session, None)
            self._session_workspaces.pop(session, None)
        self._call(
            {"op": "close_session", "session": session},
            timeout=_CLOSE_SECONDS,
            grace=0.0,
            connect_timeout=min(_CONNECT_TIMEOUT, _CLOSE_SECONDS),
        )

    def _call(
        self,
        request: dict[str, Any],
        timeout: float | None,
        grace: float | None = None,
        connect_timeout: float | None = None,
    ) -> dict[str, Any]:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(
            _CONNECT_TIMEOUT if connect_timeout is None else connect_timeout
        )
        try:
            try:
                sock.connect(str(self.socket_path))
            except OSError as exc:
                raise RemoteExecutorError(
                    f"cannot reach tool executor at {self.socket_path}: {exc}"
                ) from exc
            deadline = (
                None
                if timeout is None
                else time.monotonic()
                + timeout
                + (CLIENT_GRACE_SECONDS if grace is None else grace)
            )
            # Poll in slices rather than one blocking recv: a Ctrl+C raised into
            # this thread only lands while it is executing Python.
            sock.settimeout(_POLL_SECONDS)
            try:
                send_frame(sock, request)
                response = recv_frame(sock, deadline=deadline)
            except TimeoutError as exc:
                raise RemoteExecutorError(
                    "tool executor did not respond in time"
                ) from exc
            except (ConnectionError, json.JSONDecodeError, OSError) as exc:
                raise RemoteExecutorError(
                    f"tool executor connection failed: {exc}"
                ) from exc
            except BaseException:
                # KeyboardInterrupt etc.: closing the socket (in ``finally``)
                # is the cancellation signal the executor acts on.
                raise
        finally:
            sock.close()
        if not response.get("ok"):
            raise RemoteExecutorError(str(response.get("error", "unknown error")))
        return response

    def ping(self) -> None:
        self._call({"op": "ping"}, timeout=5.0)

    def run_shell(
        self,
        session: str,
        cwd: str,
        command: str,
        timeout: float | None,
    ) -> ShellResult:
        r = self._call(
            {
                "op": "shell",
                "session": session,
                "workspace": cwd,
                "cwd": cwd,
                "command": command,
                "timeout": timeout,
            },
            timeout=timeout,
        )
        # Only now has the executor accepted the workspace. A rejected switch
        # leaves its old shell running, so the confirmed cwd must stay put.
        self._accept_workspace(session, cwd)
        result = ShellResult(r["returncode"], r["stdout"], r["stderr"], r.get("cwd"))
        self._remember_cwd(session, result.cwd)
        return result

    def run_python(
        self,
        session: str,
        cwd: str,
        code: str,
        timeout: float | None,
        *,
        workspace: str | None = None,
    ) -> Any:
        """Run a cell in the executor's kernel; returns a ``KernelExecResult``."""
        from .python_kernel import KernelExecResult, KernelRaster

        r = self._call(
            {
                **({"workspace": workspace} if workspace is not None else {}),
                "op": "python",
                "session": session,
                "cwd": cwd,
                "code": code,
                "timeout": timeout,
            },
            timeout=timeout,
        )
        if workspace is not None:
            self._accept_workspace(session, workspace)
        return KernelExecResult(
            stdout=r["stdout"],
            stderr=r["stderr"],
            result_text=r.get("result_text"),
            error=r.get("error"),
            images=[
                KernelRaster(
                    base64.b64decode(i["data"]), i["mime_type"], i["output_type"]
                )
                for i in r.get("images", [])
            ],
            image_notices=list(r.get("image_notices", [])),
        )


_clients: dict[str, RemoteExecutor] = {}
_clients_lock = threading.Lock()


def get_remote_executor() -> RemoteExecutor | None:
    """Return the configured executor client, or ``None`` (the default).

    Cached per socket path: the client remembers the cwd each session last
    reported, which is what confirmation and allowlist decisions need.
    """
    value = os.environ.get(ENV_VAR, "").strip()
    if not value:
        return None
    path = parse_executor_address(value)
    with _clients_lock:
        client = _clients.get(str(path))
        if client is None:
            client = RemoteExecutor(path)
            _clients[str(path)] = client
        return client


_fallback_session_id: str | None = None
_fallback_session_lock = threading.Lock()


def _process_session_id() -> str:
    """Per-process executor session key for a session with no conversation.

    Two CLI processes must never share one executor shell: sharing the old
    ``"default"`` key meant the second process ran its commands in the first
    process's shell and ``cd``s, and neither could release it safely.
    """
    global _fallback_session_id
    with _fallback_session_lock:
        if _fallback_session_id is None:
            _fallback_session_id = f"cli-{os.getpid()}"
            atexit.register(release_remote_session, _fallback_session_id)
        return _fallback_session_id


def current_session_id() -> str:
    from .shell_background import _current_conversation_id

    if conversation_id := _current_conversation_id():
        return conversation_id
    from ..logmanager import LogManager

    manager = LogManager.get_current_log()
    logdir = getattr(manager, "logdir", None)
    if logdir is not None:
        # The same name the SESSION_END hooks release, so the state is freed.
        return Path(logdir).name
    return _process_session_id()


def release_remote_session(session: str) -> None:
    """Best-effort release of *session*'s shell/kernel in the executor.

    Called from the SESSION_END hooks: the executor is long-lived and would
    otherwise keep one bash and one Jupyter kernel alive per conversation.
    """
    try:
        remote = get_remote_executor()
    except RemoteExecutorError:
        return  # Misconfigured: nothing to release, and never fail session end.
    if remote is None:
        return
    try:
        remote.close_session(session)
    except RemoteExecutorError as exc:
        logger.warning("tool executor session release failed: %s", exc)


# ---------------------------------------------------------------------------
# Server (the executor daemon)
# ---------------------------------------------------------------------------


class _Sessions:
    """Per-session shells and kernels, kept so state persists across calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shells: dict[str, Any] = {}
        self._kernels: dict[str, Any] = {}
        self._session_locks: dict[str, threading.Lock] = {}
        self._workspaces: dict[str, str] = {}

    def set_workspace(self, session: str, workspace: str) -> None:
        """Reset execution state when the configured workspace changes.

        Called under the session lock, separately from the shell's live cwd.
        Ordinary shell cd requests never change this seed.
        """
        with self._lock:
            previous = self._workspaces.get(session)
        if previous is not None and previous != workspace:
            self.close_session(session)
        with self._lock:
            self._workspaces[session] = workspace

    def session_lock(self, session: str) -> threading.Lock:
        with self._lock:
            return self._session_locks.setdefault(session, threading.Lock())

    def shell(self, session: str, cwd: str) -> Any:
        from .shell import ShellSession

        with self._lock:
            shell = self._shells.get(session)
            if shell is None or getattr(shell, "_closed", False):
                # Handler threads carry no workspace ContextVar, so the
                # constructor's snapshot would be False and a session's `cd`
                # would chdir the shared daemon process for every other
                # conversation. The executor tracks cwd per session instead.
                shell = ShellSession(cwd=cwd, skip_os_chdir=True)
                self._shells[session] = shell
            return shell

    def shell_cwd(self, session: str) -> str | None:
        """The live cwd of *session*'s shell, or None if it has none yet."""
        with self._lock:
            shell = self._shells.get(session)
        if shell is None or getattr(shell, "_closed", False):
            return None
        try:
            return str(shell.get_cwd())
        except Exception:
            return None

    def kernel(self, session: str) -> Any:
        from .python_kernel import KernelBackend

        with self._lock:
            kernel = self._kernels.get(session)
            if kernel is None:
                kernel = KernelBackend()
                self._kernels[session] = kernel
            return kernel

    def close_session(self, session: str) -> None:
        """Close and forget one session's shell and kernel."""
        with self._lock:
            shell = self._shells.pop(session, None)
            kernel = self._kernels.pop(session, None)
            self._workspaces.pop(session, None)
            # Keep the session lock: a request already waiting on it would
            # otherwise run beside one that takes a fresh lock for the same
            # session, and two commands would share one shell's pipes.
        if shell is not None:
            try:
                shell.close()
            except Exception:
                pass
        if kernel is not None:
            try:
                kernel.shutdown()
            except Exception:
                pass

    def close_all(self) -> None:
        with self._lock:
            shells = list(self._shells.values())
            kernels = list(self._kernels.values())
            self._shells.clear()
            self._kernels.clear()
            self._session_locks.clear()
            self._workspaces.clear()
        for shell in shells:
            try:
                shell.close()
            except Exception:
                pass
        for kernel in kernels:
            try:
                kernel.shutdown()
            except Exception:
                pass


def _client_gone(conn: socket.socket) -> bool:
    """True once the peer closed its end (the request was already read)."""
    try:
        # A non-blocking peek instead of select(): select() raises ValueError for
        # fds >= FD_SETSIZE (1024), which a long-lived daemon routinely reaches and
        # which would read as "client gone" for every later connection.
        return conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False  # connected, nothing to read
    except (OSError, ValueError):
        # A socket closed under us reports OSError or ValueError (closed fd).
        return True


def _run_cancellable(
    conn: socket.socket,
    work: Callable[[], Any],
    cancel: Callable[[], None],
) -> tuple[bool, Any]:
    """Run *work* in a thread; call *cancel* if the client disconnects.

    Returns ``(cancelled, result)``. Exceptions from *work* are re-raised.
    """
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["result"] = work()
        except BaseException as exc:
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    cancelled = False
    while worker.is_alive():
        worker.join(0.1)
        if not cancelled and worker.is_alive() and _client_gone(conn):
            cancelled = True
            try:
                cancel()
            except Exception:
                logger.exception("executor cancel failed")
    if "error" in box and not cancelled:
        raise box["error"]
    return cancelled, box.get("result")


class _Executor:
    def __init__(self, workspace_root: Path | None) -> None:
        self.sessions = _Sessions()
        self.workspace_root = workspace_root.resolve() if workspace_root else None

    def _check_cwd(self, cwd: str) -> str:
        if not cwd or not os.path.isabs(cwd):
            raise ValueError("cwd must be an absolute path")
        if self.workspace_root is not None:
            resolved = Path(cwd).resolve()
            if resolved != self.workspace_root and (
                self.workspace_root not in resolved.parents
            ):
                raise ValueError(f"cwd {cwd} is outside executor workspace root")
        return cwd

    def _request_cwd(self, session: str, op: Any, cwd: str) -> str:
        """Validate the cwd this request will really use.

        A ``cd`` inside the executor shell is not confined to the workspace
        root (it is a seed check, not a sandbox). For an existing shell the
        request cwd is only that seed and the shell's live directory wins, so
        validating it here would lock the session out of every later call after
        ``cd /tmp``. Python runs in the request cwd, so it is checked, except
        for the directory this session's own shell reported: the client sends
        that after a ``cd``, and rejecting it would lock Python out the same way.
        """
        live = self.sessions.shell_cwd(session)
        if live is not None and (op == "shell" or (op == "python" and cwd == live)):
            return live
        return self._check_cwd(cwd)

    def handle(self, conn: socket.socket, req: dict[str, Any]) -> dict[str, Any] | None:
        op = req.get("op")
        if op == "ping":
            return {"ok": True}
        session = str(req.get("session") or "default")
        if op == "close_session":
            # No cwd: releasing a session must work even from a directory the
            # workspace root no longer accepts. Take the session lock so an old
            # close request cannot tear down a replacement that is running work.
            lock = self.sessions.session_lock(session)
            if not lock.acquire(blocking=False):
                return {"ok": False, "error": "session is busy; not closed"}
            try:
                self.sessions.close_session(session)
            finally:
                lock.release()
            return {"ok": True}
        timeout = req.get("timeout")
        timeout = float(timeout) if timeout is not None else None
        # One call at a time per session, like a local conversation.
        with self.sessions.session_lock(session):
            if _client_gone(conn):
                # The client interrupted while this request waited for the
                # lock; running it now would execute a cancelled command.
                return None
            if "workspace" in req:
                workspace = self._check_cwd(str(req["workspace"]))
                self.sessions.set_workspace(session, workspace)
            cwd = self._request_cwd(session, op, str(req.get("cwd", "")))
            if op == "shell":
                return self._shell(conn, session, cwd, str(req["command"]), timeout)
            if op == "python":
                return self._python(conn, session, cwd, str(req["code"]), timeout)
        raise ValueError(f"unknown op {op!r}")

    def _shell(
        self,
        conn: socket.socket,
        session: str,
        cwd: str,
        command: str,
        timeout: float | None,
    ) -> dict[str, Any] | None:
        from .shell import _kill_descendants, _terminate_interrupted_shell

        shell = self.sessions.shell(session, cwd)

        def cancel() -> None:
            _kill_descendants(shell._command_parent_pid())
            _terminate_interrupted_shell(shell, "Remote shell command")

        cancelled, result = _run_cancellable(
            conn,
            lambda: shell.run(command, output=False, timeout=timeout),
            cancel,
        )
        if cancelled:
            return None
        returncode, stdout, stderr = result
        return {
            "ok": True,
            "returncode": returncode,
            "stdout": stdout,
            "stderr": stderr,
            "cwd": str(shell.get_cwd()),
        }

    def _python(
        self,
        conn: socket.socket,
        session: str,
        cwd: str,
        code: str,
        timeout: float | None,
    ) -> dict[str, Any] | None:
        from ..util.workspace import workspace_scope

        kernel = self.sessions.kernel(session)

        def work() -> Any:
            with workspace_scope(cwd):
                return kernel.execute(
                    code, timeout=timeout, cancelled=lambda: _client_gone(conn)
                )

        def cancel() -> None:
            kernel.interrupt()

        cancelled, result = _run_cancellable(conn, work, cancel)
        if cancelled:
            try:
                kernel._drain_until_idle()
            except Exception:
                pass
            return None
        return {
            "ok": True,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "result_text": result.result_text,
            "error": result.error,
            "images": [
                {
                    "data": base64.b64encode(i.data).decode("ascii"),
                    "mime_type": i.mime_type,
                    "output_type": i.output_type,
                }
                for i in result.images
            ],
            "image_notices": list(result.image_notices),
        }


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        executor: _Executor = self.server.executor  # type: ignore[attr-defined]
        conn: socket.socket = self.request
        try:
            req = recv_frame(conn)
        except Exception:
            return
        try:
            response = executor.handle(conn, req)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            logger.exception("executor request failed")
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if response is None:  # cancelled; the client is gone
            return
        try:
            send_frame(conn, response)
        except RemoteExecutorError as exc:
            # The response exceeded MAX_FRAME_BYTES. Report the truncation in a
            # small frame rather than dropping the connection: a silent close
            # lost the result with no explanation on the client side.
            try:
                send_frame(
                    conn, {"ok": False, "error": f"executor response too large: {exc}"}
                )
            except (OSError, RemoteExecutorError):
                pass
        except OSError:
            pass  # The client is gone.


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def serve(
    socket_path: Path,
    workspace_root: Path | None = None,
    mode: int = 0o600,
) -> None:
    """Listen on *socket_path* until interrupted."""
    socket_path = Path(socket_path)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    if socket_path.exists() or socket_path.is_symlink():
        socket_path.unlink()
    # Create the socket with a restrictive umask so it is never briefly
    # accessible to other users, then apply the requested mode.
    old_umask = os.umask(0o177)
    try:
        server = _Server(str(socket_path), _Handler)
    finally:
        os.umask(old_umask)
    os.chmod(socket_path, mode)
    server.executor = _Executor(workspace_root)  # type: ignore[attr-defined]
    logger.info("tool executor listening on %s", socket_path)
    try:
        server.serve_forever()
    finally:
        server.executor.sessions.close_all()  # type: ignore[attr-defined]
        server.server_close()
        try:
            socket_path.unlink()
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m gptme.tools.remote_executor",
        description="Run the gptme remote tool executor daemon.",
    )
    parser.add_argument("--socket", required=True, help="unix socket path to listen on")
    parser.add_argument(
        "--workspace-root",
        help="only accept requests whose cwd is under this directory",
    )
    parser.add_argument(
        "--mode",
        default="600",
        help="octal permission mode for the socket file (default: 600)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        serve(
            Path(args.socket),
            Path(args.workspace_root) if args.workspace_root else None,
            int(args.mode, 8),
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
