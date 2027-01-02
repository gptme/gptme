"""
Tests for the Jupyter kernel backend (GPTME_IPYTHON_BACKEND=kernel).

These tests require jupyter_client and ipykernel.  They are skipped if those
packages are not installed.  They start a real kernel process and are
therefore slower than the in-process tests.
"""

import os
import threading
from unittest.mock import Mock, patch

import pytest

# Skip entire module if jupyter_client / ipykernel are not available
pytest.importorskip(
    "jupyter_client",
    reason="jupyter_client not installed (pip install 'gptme[kernel]')",
)
pytest.importorskip(
    "ipykernel", reason="ipykernel not installed (pip install 'gptme[kernel]')"
)

from gptme.tools.python_kernel import (
    BridgeServer,
    KernelBackend,
    _shorten_traceback,
    reset_backend,
)


@pytest.fixture
def backend():
    """Start a fresh KernelBackend per test and shut it down afterwards."""
    kb = KernelBackend()
    yield kb
    kb.shutdown()


@pytest.fixture(autouse=True)
def _reset_auto_kernel_state():
    """Reset module-level auto-detection state so tests don't leak into each other.

    ``execute_python`` freezes the backend choice once a cell runs, so a test
    that executes a cell would otherwise leave later auto-detection tests
    observing a stale frozen decision.
    """
    import gptme.tools.python as py_mod

    py_mod._kernel_mode_cache = None
    py_mod._kernel_mode_cache_key = None
    py_mod._kernel_mode_frozen = False
    return


# ---------------------------------------------------------------------------
# Basic execution
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_kernel_execute_stdout(backend):
    result = backend.execute('print("hello kernel")')
    assert "hello kernel" in result.stdout
    assert result.error is None


@pytest.mark.slow
@pytest.mark.parametrize("call", ["exit()", "quit()"])
def test_kernel_exit_ends_the_cell_only(backend, call):
    """ipykernel's own exit ends the process a few cells later."""
    backend.execute("kept = 41")
    pid = backend.execute("import os; os.getpid()").result_text
    result = backend.execute(f"print('before')\n{call}\nprint('after')")
    assert result.error is not None
    assert result.error["ename"] == "SystemExit"
    assert result.stdout.strip() == "before"
    for _ in range(5):
        assert backend.execute("kept + 1").result_text == "42"
    assert backend.execute("os.getpid()").result_text == pid


@pytest.mark.slow
def test_kernel_shows_help_for_a_question_mark(backend):
    assert "number of items in a container" in backend.execute("len?").stdout


@pytest.mark.slow
def test_kernel_shortens_the_traceback_of_endless_recursion(backend):
    result = backend.execute("def f(n): return f(n + 1)\nf(0)")
    assert result.error is not None
    traceback = "\n".join(result.error["traceback"])
    assert "frames omitted" in traceback
    assert "----> 2 f(0)" in traceback
    assert traceback.rstrip().endswith("maximum recursion depth exceeded")
    assert len(traceback) < 5000


def test_a_normal_traceback_is_kept_whole():
    entries = [f"frame {i}" for i in range(30)]
    assert _shorten_traceback(entries) == entries


@pytest.mark.slow
def test_kernel_execute_result(backend):
    result = backend.execute("1 + 1")
    assert result.result_text is not None
    assert "2" in result.result_text
    assert result.error is None


@pytest.mark.slow
def test_kernel_execute_multiline(backend):
    code = "x = 10\ny = 20\nx + y"
    result = backend.execute(code)
    assert result.result_text is not None
    assert "30" in result.result_text


@pytest.mark.slow
def test_kernel_execute_stderr(backend):
    result = backend.execute("import sys; sys.stderr.write('err line\\n')")
    assert "err line" in result.stderr


@pytest.mark.slow
def test_kernel_execute_error(backend):
    result = backend.execute("1 / 0")
    assert result.had_error
    assert result.error is not None
    assert "ZeroDivisionError" in result.error["ename"]


@pytest.mark.slow
def test_kernel_execute_syntax_error(backend):
    result = backend.execute("def :")
    assert result.had_error


# ---------------------------------------------------------------------------
# State persistence between cells
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_kernel_state_persists_between_cells(backend):
    backend.execute("x = 42")
    result = backend.execute("x")
    assert result.result_text is not None
    assert "42" in result.result_text


@pytest.mark.slow
def test_kernel_function_definition_persists(backend):
    backend.execute("def double(n): return n * 2")
    result = backend.execute("double(7)")
    assert result.result_text is not None
    assert "14" in result.result_text


# ---------------------------------------------------------------------------
# Bridge: registered functions are callable from the kernel
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_bridge_function_callable_from_kernel(backend):
    """Pure-Python functions registered on the bridge are callable from the kernel."""
    calls: list[tuple] = []

    def my_helper(a, b):
        calls.append((a, b))
        return a + b

    backend.register_bridge_function(my_helper)

    result = backend.execute("my_helper(3, 4)")
    assert result.error is None, result.error
    assert result.result_text is not None
    assert "7" in result.result_text
    assert calls == [(3, 4)]


@pytest.mark.slow
def test_bridge_function_error_propagates(backend):
    """A bridge function that raises should produce a RuntimeError in the kernel."""

    def always_fails():
        raise ValueError("intentional failure")

    backend.register_bridge_function(always_fails)

    result = backend.execute("always_fails()")
    assert result.had_error
    # The RuntimeError from the bridge stub should appear
    assert result.error is not None


# ---------------------------------------------------------------------------
# Interrupt
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_kernel_interrupt_idle_kernel_is_noop(backend):
    """Calling interrupt() on an idle kernel doesn't break it."""
    backend.interrupt()  # should be a no-op
    result = backend.execute("42")
    assert result.result_text is not None
    assert "42" in result.result_text


@pytest.mark.slow
def test_kernel_interrupt_via_timeout(backend):
    """A cell that exceeds the timeout gets interrupted and execute() returns."""
    import time

    start = time.monotonic()
    # timeout=2 means the loop sends interrupt and breaks after 2s
    result = backend.execute("import time; time.sleep(100)", timeout=2)
    assert result.error is not None
    assert result.error["ename"] == "ExecutionTimeout"
    elapsed = time.monotonic() - start
    # Should return within ~3 seconds (2s timeout + slack)
    assert elapsed < 6, f"execute() took {elapsed:.1f}s after timeout"

    # Kernel should still be usable
    result2 = backend.execute("1 + 1")
    assert result2.result_text is not None
    assert "2" in result2.result_text


# ---------------------------------------------------------------------------
# Shutdown / restart
# ---------------------------------------------------------------------------


def test_drain_keeps_text_printed_before_an_interrupt(backend):
    """The kernel flushes prints with a delay, so they can arrive after the stop."""
    backend._active_execute_msg_id = "cell"
    parent = {"msg_id": "cell"}
    messages = [
        ("stream", parent, {"name": "stdout", "text": "late\n"}),
        ("stream", {"msg_id": "other"}, {"name": "stdout", "text": "foreign\n"}),
        ("stream", parent, {"name": "stderr", "text": "warning\n"}),
        ("status", parent, {"execution_state": "idle"}),
    ]
    backend._kc = Mock()
    backend._kc.get_iopub_msg.side_effect = [
        {"msg_type": kind, "parent_header": header, "content": content}
        for kind, header, content in messages
    ]
    try:
        backend._drain_until_idle()
        partial = backend.partial_output()
    finally:
        backend._kc = None
    assert partial.stdout == "late\n"
    assert partial.stderr == "warning\n"


@pytest.mark.parametrize("draining", [False, True])
def test_stop_keeps_the_text_that_arrives_in_the_same_moment(
    backend, monkeypatch, draining
):
    """A stop right after a message left the socket must not drop its text."""
    from gptme.util.interrupt import raise_in_thread

    def receive(timeout):
        raise_in_thread(threading.get_ident(), KeyboardInterrupt)
        return {
            "msg_type": "stream",
            "parent_header": {"msg_id": "cell"},
            "content": {"name": "stdout", "text": "PARTIAL\n"},
        }

    monkeypatch.setattr(backend, "_ensure_started", lambda: None)
    monkeypatch.setattr(backend, "_exec_silent", lambda *args, **kwargs: None)
    backend._kc = Mock()
    backend._kc.execute.return_value = "cell"
    backend._kc.get_iopub_msg.side_effect = receive
    backend._active_execute_msg_id = "cell"
    try:
        with pytest.raises(KeyboardInterrupt):
            if draining:
                backend._drain_until_idle()
            else:
                backend.execute("print('PARTIAL')", timeout=5)
        assert backend.partial_output().stdout == "PARTIAL\n"
    finally:
        backend._kc = None
        backend._active_execute_msg_id = None


@pytest.mark.slow
def test_kernel_shutdown_and_restart(backend):
    """After shutdown, a new execute should restart automatically."""
    backend.execute("x = 1")
    backend.shutdown()
    # After shutdown, the backend restarts on next execute
    result = backend.execute("1 + 1")
    assert result.result_text is not None
    assert "2" in result.result_text


# ---------------------------------------------------------------------------
# Integration: execute_python with GPTME_IPYTHON_BACKEND=kernel
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_execute_python_kernel_mode():
    """execute_python routes to the kernel backend when env var is set."""
    import gptme.tools.python as py_mod
    from gptme.tools.python import execute_python

    reset_backend()  # ensure fresh backend
    original_backend = py_mod._IPYTHON_BACKEND
    original_cache = py_mod._kernel_mode_cache
    try:
        py_mod._IPYTHON_BACKEND = "kernel"
        py_mod._kernel_mode_cache = None  # force re-evaluation
        msgs = list(execute_python('print("from_kernel")', [], None))
    finally:
        py_mod._IPYTHON_BACKEND = original_backend
        py_mod._kernel_mode_cache = original_cache
        reset_backend()

    assert msgs
    content = msgs[0].content
    assert "from_kernel" in content
    assert "Kernel error:" not in content


# ---------------------------------------------------------------------------
# Auto-detection (_should_use_kernel)
# ---------------------------------------------------------------------------


def test_should_use_kernel_explicit_kernel():
    """GPTME_IPYTHON_BACKEND=kernel always returns True."""
    import gptme.tools.python as py_mod

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    try:
        py_mod._IPYTHON_BACKEND = "kernel"
        py_mod._kernel_mode_cache = None
        assert py_mod._should_use_kernel() is True
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache


def test_should_use_kernel_explicit_inprocess():
    """GPTME_IPYTHON_BACKEND=inprocess always returns False."""
    import gptme.tools.python as py_mod

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    try:
        py_mod._IPYTHON_BACKEND = "inprocess"
        py_mod._kernel_mode_cache = None
        assert py_mod._should_use_kernel() is False
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache


def test_should_use_kernel_auto_with_venv(monkeypatch, tmp_path):
    """Auto mode activates the kernel backend when a .venv directory exists."""
    import gptme.tools.python as py_mod

    venv = tmp_path / ".venv"
    venv.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    try:
        py_mod._IPYTHON_BACKEND = "auto"
        py_mod._kernel_mode_cache = None
        result = py_mod._should_use_kernel()
        assert result is True, "Expected kernel mode with a .venv present"
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache


def test_should_use_kernel_auto_without_project_env(monkeypatch, tmp_path):
    """Auto mode stays in-process when no project env is found."""
    import gptme.tools.python as py_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    try:
        py_mod._IPYTHON_BACKEND = "auto"
        py_mod._kernel_mode_cache = None
        result = py_mod._should_use_kernel()
        assert result is False, "Expected in-process mode with no project env"
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache


def test_should_use_kernel_auto_with_uv_lock(monkeypatch, tmp_path):
    """Auto mode activates the kernel backend when a uv.lock is present."""
    import gptme.tools.python as py_mod

    (tmp_path / "uv.lock").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    try:
        py_mod._IPYTHON_BACKEND = "auto"
        py_mod._kernel_mode_cache = None
        result = py_mod._should_use_kernel()
        assert result is True, "Expected kernel mode with a uv.lock present"
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache


def test_should_use_kernel_auto_caches_result(monkeypatch, tmp_path):
    """Auto-detection result is cached so filesystem is not re-probed each call."""
    import gptme.tools.python as py_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    try:
        py_mod._IPYTHON_BACKEND = "auto"
        py_mod._kernel_mode_cache = None
        first = py_mod._should_use_kernel()
        # Now add a .venv — should NOT affect the cached result
        (tmp_path / ".venv").mkdir()
        second = py_mod._should_use_kernel()
        assert first == second, "Cache must not be invalidated between calls"
        assert py_mod._kernel_mode_cache is not None
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache


def test_should_use_kernel_auto_recomputes_on_chdir(monkeypatch, tmp_path):
    """Auto-detection re-probes when the working directory changes."""
    import gptme.tools.python as py_mod

    other = tmp_path / "other"
    other.mkdir()
    (other / ".venv").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    orig_key = py_mod._kernel_mode_cache_key
    try:
        py_mod._IPYTHON_BACKEND = "auto"
        py_mod._kernel_mode_cache = None
        py_mod._kernel_mode_cache_key = None
        assert py_mod._should_use_kernel() is False
        # Switching into a project workspace must re-evaluate, not stay cached.
        monkeypatch.chdir(other)
        assert py_mod._should_use_kernel() is True
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache
        py_mod._kernel_mode_cache_key = orig_key


def test_should_use_kernel_frozen_after_first_cell(monkeypatch, tmp_path):
    """A directory change after the first cell must not switch backends."""
    import gptme.tools.python as py_mod

    other = tmp_path / "other"
    other.mkdir()
    (other / ".venv").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)

    orig_backend = py_mod._IPYTHON_BACKEND
    orig_cache = py_mod._kernel_mode_cache
    orig_key = py_mod._kernel_mode_cache_key
    orig_frozen = py_mod._kernel_mode_frozen
    try:
        py_mod._IPYTHON_BACKEND = "auto"
        py_mod._kernel_mode_cache = None
        py_mod._kernel_mode_cache_key = None
        py_mod._kernel_mode_frozen = False
        # First cell: no project env here -> in-process, and the choice freezes.
        assert py_mod._resolve_kernel_backend() is False
        # Moving into a project directory must NOT flip to the kernel backend,
        # which would discard the in-process session's variables.
        monkeypatch.chdir(other)
        assert py_mod._should_use_kernel() is False
        assert py_mod._resolve_kernel_backend() is False
    finally:
        py_mod._IPYTHON_BACKEND = orig_backend
        py_mod._kernel_mode_cache = orig_cache
        py_mod._kernel_mode_cache_key = orig_key
        py_mod._kernel_mode_frozen = orig_frozen


# ---------------------------------------------------------------------------
# BridgeServer unit tests
# ---------------------------------------------------------------------------


def _bridge_call(server: BridgeServer, payload: bytes) -> bytes:
    """Helper: send auth token + framed payload, return framed response bytes."""
    import socket
    import struct

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect(("127.0.0.1", server.port))
        s.sendall(server._token)
        s.sendall(struct.pack(">I", len(payload)) + payload)
        raw_len = s.recv(4)
        (length,) = struct.unpack(">I", raw_len)
        data = b""
        while len(data) < length:
            data += s.recv(length - len(data))
    return data


@pytest.mark.slow
def test_bridge_server_register_and_call():
    """BridgeServer round-trips a call over the socket."""
    import pickle

    server = BridgeServer()
    server.start()

    def add(a, b):
        return a + b

    server.register(add)

    payload = pickle.dumps({"fn": "add", "args": (5, 6), "kwargs": {}})
    data = _bridge_call(server, payload)
    result = pickle.loads(data)
    server.stop()

    assert "result" in result
    assert result["result"] == 11


@pytest.mark.slow
def test_bridge_server_unknown_function():
    import pickle

    server = BridgeServer()
    server.start()

    payload = pickle.dumps({"fn": "nonexistent", "args": (), "kwargs": {}})
    data = _bridge_call(server, payload)
    result = pickle.loads(data)
    server.stop()

    assert "error" in result


@pytest.mark.slow
def test_bridge_server_rejects_wrong_token():
    """Bridge closes connection silently on wrong auth token."""
    import pickle
    import socket
    import struct

    server = BridgeServer()
    server.start()

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect(("127.0.0.1", server.port))
            # Send wrong token (all zeros)
            s.sendall(bytes(len(server._token)))
            payload = pickle.dumps({"fn": "add", "args": (1, 2), "kwargs": {}})
            s.sendall(struct.pack(">I", len(payload)) + payload)
            s.settimeout(2.0)
            # Server closes without sending a response — either EOF or RST is fine
            try:
                data = s.recv(4)
                assert data == b"", "Expected server to close connection on wrong token"
            except ConnectionResetError:
                pass  # RST also means the server rejected us
    finally:
        server.stop()


@pytest.mark.slow
def test_kernel_capture_caps_single_large_chunk(backend, monkeypatch):
    import gptme.tools.python_kernel as kernel

    monkeypatch.setattr(kernel, "_MAX_STREAMING_OUTPUT_BYTES", 64)
    result = backend.execute("print('x' * 10000)")
    assert len(result.stdout) < 256
    assert "bytes omitted" in result.stdout


@pytest.mark.slow
def test_kernel_caps_error_text(backend, monkeypatch):
    import gptme.tools.python_kernel as kernel

    monkeypatch.setattr(kernel, "_MAX_STREAMING_OUTPUT_BYTES", 64)
    result = backend.execute("raise ValueError('x' * 10000)")
    assert result.error is not None
    assert len(result.error["evalue"]) < 256
    assert len("\n".join(result.error["traceback"])) < 256


@pytest.mark.slow
def test_kernel_bridge_preserves_message_files(backend, tmp_path, monkeypatch):
    import gptme.tools.python as py_mod
    from gptme.message import Message

    image = tmp_path / "plot.png"
    image.write_bytes(b"image")
    message = Message("system", "image result", files=[image])

    def image_helper():
        return [message]

    backend.register_bridge_function(image_helper)
    monkeypatch.setattr("gptme.tools.python_kernel.get_backend", lambda: backend)
    messages = list(py_mod._execute_python_kernel("image_helper()"))
    assert any(msg.files == [image] for msg in messages)


@pytest.mark.slow
def test_kernel_syncs_cwd_after_python_chdir(backend, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    backend.execute(f"import os; os.chdir({str(other)!r})")
    result = backend.execute("os.getcwd()")
    assert result.result_text == repr(str(tmp_path))


@pytest.mark.slow
def test_bridge_helper_uses_kernel_cwd(backend, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()

    def helper_cwd():
        return os.getcwd()

    backend.register_bridge_function(helper_cwd)
    result = backend.execute(f"import os; os.chdir({str(other)!r}); helper_cwd()")
    assert result.error is not None
    assert "working directory" in result.error["evalue"]
    assert os.getcwd() == str(tmp_path)


@pytest.mark.slow
def test_bridge_stop_closes_idle_connections():
    import socket
    import time

    server = BridgeServer()
    server.start()
    with socket.create_connection(("127.0.0.1", server.port), timeout=2) as conn:
        deadline = time.monotonic() + 2
        while not server._connections and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server._connections
        server.stop()
        assert conn.recv(1) == b""


def test_kernel_bridge_preserves_single_message(backend):
    from gptme.message import Message

    message = Message("system", "helper result")

    def message_helper():
        return message

    backend.register_bridge_function(message_helper)
    result = backend.execute("message_helper()")
    assert result.error is None
    assert backend._bridge.messages == [message]
    backend.execute("42")
    assert not backend._bridge.messages


def test_kernel_shows_every_message_of_a_cell(backend):
    from gptme.message import Message

    def look(name):
        return Message("system", f"picture {name}")

    backend.register_bridge_function(look)
    result = backend.execute('look("a")\nlen("abc")\nlook("b")\nprint("saved")')
    assert result.error is None
    assert result.result_text is None
    assert result.stdout.strip() == "saved"
    assert [m.content for m in backend._bridge.messages] == ["picture a", "picture b"]


@pytest.mark.parametrize("many", [False, True])
def test_kernel_shows_a_helper_message_once(backend, many):
    from gptme.message import Message

    def look():
        message = Message("system", "line one\nline two")
        return [message] if many else message

    backend.register_bridge_function(look)
    result = backend.execute("look()")
    assert result.error is None
    assert result.result_text is None
    assert len(backend._bridge.messages) == 1

    # Kept in a variable, it is still shown when a later cell asks for it.
    backend.execute("kept = look()")
    result = backend.execute("kept")
    assert result.error is None
    assert result.result_text is None
    assert [m.content for m in backend._bridge.messages] == ["line one\nline two"]
    assert all(isinstance(m, Message) for m in backend._bridge.messages)

    # Beside a new one, only the kept one still has to be delivered.
    if not many:
        assert backend.execute("[kept, look()]").result_text is None
        assert len(backend._bridge.messages) == 2


def test_kernel_helper_message_can_be_passed_to_another_helper(backend):
    from gptme.message import Message

    def look():
        return Message("system", "line one")

    def shout(message):
        return message.content.upper()

    backend.register_bridge_function(look)
    backend.register_bridge_function(shout)
    result = backend.execute("shout(look())")
    assert result.error is None
    assert result.result_text == "'LINE ONE'"


def test_kernel_prints_the_content_of_a_helper_message(backend):
    from gptme.message import Message

    def look():
        return Message("system", "line one\nline two")

    backend.register_bridge_function(look)
    result = backend.execute("print(look())")
    assert result.error is None
    assert result.stdout.strip() == "line one\nline two"


@pytest.mark.slow
def test_kernel_helpers_survive_restart(backend):
    def helper():
        return 73

    backend.register_bridge_function(helper)
    assert backend.execute("helper()").result_text == "73"
    backend.shutdown()
    assert backend.execute("helper()").result_text == "73"


@pytest.mark.slow
def test_kernel_message_return_remains_usable(backend):
    from gptme.message import Message

    def message_value():
        return Message("system", "usable result")

    backend.register_bridge_function(message_value)
    result = backend.execute("message_value().content")
    assert result.error is None
    assert result.result_text == "'usable result'"
    assert backend._bridge.messages[0].content == "usable result"


@pytest.mark.slow
def test_bridge_different_cwd_does_not_change_host(backend, tmp_path, monkeypatch):
    import threading

    monkeypatch.chdir(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    entered = threading.Event()
    release = threading.Event()
    observed = []

    def slow_helper():
        entered.set()
        release.wait(5)
        return "done"

    backend.register_bridge_function(slow_helper)

    def observe():
        entered.wait(2)
        observed.append(os.getcwd())
        release.set()

    observer = threading.Thread(target=observe)
    observer.start()
    try:
        result = backend.execute(f"import os; os.chdir({str(other)!r}); slow_helper()")
    finally:
        release.set()
        observer.join(3)
    assert os.getcwd() == str(tmp_path)
    assert observed == [str(tmp_path)]
    assert result.error is not None
    assert "working directory" in result.error["evalue"]


@pytest.mark.slow
def test_cancelled_helper_message_does_not_reach_next_cell(backend):
    import threading

    from gptme.message import Message

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def late_message():
        entered.set()
        release.wait(10)
        finished.set()
        return Message("system", "stale result")

    backend.register_bridge_function(late_message)
    try:
        result = backend.execute("late_message()", timeout=0.5)
        assert entered.is_set()
        assert result.error is not None
        # Finish the canceled helper while the next cell is already running,
        # after its message buffer has been cleared.
        timer = threading.Timer(0.2, release.set)
        timer.start()
        try:
            result = backend.execute("import time; time.sleep(0.5); 42")
        finally:
            timer.join(2)
        assert finished.wait(2)
        assert result.error is None
        assert not backend._bridge.messages
    finally:
        release.set()


@pytest.mark.slow
def test_bridge_preserves_each_cell_session_context(backend):
    from contextvars import copy_context

    from gptme.tools._url_safety import (
        _validate_url_scheme,
        set_session_allow_hosts,
    )

    def check_url(url):
        _validate_url_scheme(url)
        return "allowed"

    backend.register_bridge_function(check_url)

    def execute_restricted(host):
        set_session_allow_hosts([host])
        return backend.execute("check_url('https://blocked.example/')")

    result = copy_context().run(execute_restricted, "allowed.example")
    assert result.error is not None
    assert "allowed-hosts" in result.error["evalue"]
    # Reusing the backend must capture the next cell's context, not startup's.
    result = copy_context().run(execute_restricted, "blocked.example")
    assert result.error is None
    assert result.result_text == "'allowed'"


def test_bridge_rejects_oversized_frame_before_reading_payload():
    import socket
    import struct

    sender, receiver = socket.socketpair()
    with sender, receiver:
        sender.sendall(struct.pack(">I", 0xFFFFFFFF))
        sender.shutdown(socket.SHUT_WR)
        with pytest.raises(ValueError, match="frame too large"):
            BridgeServer._recv_framed(receiver)


def test_silent_setup_timeout_stops_kernel(backend):
    from unittest.mock import Mock

    backend._kc = Mock()
    backend._km = Mock()
    backend._kc.execute.return_value = "setup"
    backend._kc.get_iopub_msg.return_value = {
        "msg_type": "status",
        "parent_header": {"msg_id": "setup"},
        "content": {"execution_state": "idle"},
    }
    with pytest.raises(RuntimeError, match="setup timed out"):
        backend._exec_silent("pass", timeout=0)
    backend._km.interrupt_kernel.assert_called_once()
    backend._kc.get_iopub_msg.assert_called_once()


@pytest.mark.slow
def test_silent_setup_error_is_not_ignored(backend):
    from unittest.mock import Mock

    backend._kc = Mock()
    backend._kc.execute.return_value = "setup"
    backend._kc.get_shell_msg.return_value = {
        "parent_header": {"msg_id": "setup"},
        "content": {"status": "error", "ename": "OSError", "evalue": "bad cwd"},
    }
    with pytest.raises(RuntimeError, match="bad cwd"):
        backend._exec_silent("pass")


@pytest.mark.slow
def test_kernel_execute_display_output(backend):
    result = backend.execute(
        "from IPython.display import display; display('hello display')"
    )
    assert "hello display" in result.stdout
    assert result.error is None


# ---------------------------------------------------------------------------
# Memory guard + kernel death (gptme/gptme#4355: "the memory guard watches the
# kernel's process group")
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_kernel_registers_its_process_group_with_memory_guard(backend):
    with patch("gptme.tools.python_kernel.watch_memory") as watch:
        backend.execute("1")
    assert watch.call_count == 1
    target = watch.call_args.args[0]
    kernel_pid = backend._km.provisioner.pid
    assert target.pgid == os.getpgid(kernel_pid)
    # The kernel runs in its own session: never register gptme's own group.
    assert target.pgid != os.getpgid(0)
    assert "kernel" in target.label
    assert target.alive() is True
    backend.shutdown()
    assert target.alive() is False


@pytest.mark.slow
def test_watch_memory_is_noop_on_non_posix(backend, monkeypatch):
    """The guard must not be registered on Windows (os.getpgid is Unix-only)."""
    backend.execute("1")  # start the kernel for real
    monkeypatch.setattr(os, "name", "nt")
    with patch("gptme.tools.python_kernel.watch_memory") as watch:
        backend._watch_memory()
    assert watch.call_count == 0


@pytest.mark.slow
def test_kernel_death_mid_cell_is_reported_promptly(backend):
    """A kernel that dies while a cell runs must not block until the timeout."""
    import time

    start = time.monotonic()
    result = backend.execute(
        "import os, signal; os.kill(os.getpid(), signal.SIGKILL)", timeout=30
    )
    elapsed = time.monotonic() - start
    assert elapsed < 10, f"blocked {elapsed:.1f}s waiting on a dead kernel"
    assert result.error is not None
    assert result.error["ename"] == "KernelDied"
    # The next cell restarts the kernel transparently.
    assert backend.execute("1 + 1").result_text == "2"


@pytest.mark.slow
def test_repeated_crashes_restore_execution_helpers_and_cwd(
    backend, tmp_path, monkeypatch
):
    """Real crashes stop old channels and recover helpers in the host's new cwd."""
    monkeypatch.chdir(tmp_path)

    def helper():
        return "survived"

    backend.register_bridge_function(helper)
    with patch("gptme.tools.python_kernel.watch_memory") as watch:
        assert backend.execute("state = 'before'").error is None
        for generation in range(2):
            old_client = backend._kc
            old_target = watch.call_args.args[0]
            assert old_client.channels_running
            result = backend.execute(
                "import os, signal; os.kill(os.getpid(), signal.SIGKILL)", timeout=30
            )
            assert result.error is not None
            assert result.error["ename"] == "KernelDied"

            new_cwd = tmp_path / str(generation)
            new_cwd.mkdir()
            monkeypatch.chdir(new_cwd)
            with patch.object(
                old_client, "stop_channels", wraps=old_client.stop_channels
            ) as stop:
                assert backend.execute("1 + 1").result_text == "2"
            stop.assert_called_once_with()
            assert not old_client.channels_running
            assert backend._kc is not old_client
            result = backend.execute("helper()")
            assert result.error is None, result.error
            assert result.result_text == "'survived'"
            result = backend.execute("import os; os.getcwd()")
            assert result.error is None
            assert result.result_text == repr(str(new_cwd))

            # A dead leader must not make the old group's surviving workers
            # unmonitored. The callback still checks that original group.
            with patch(
                "gptme.tools.python_kernel.group_alive", return_value=True
            ) as alive:
                assert old_target.alive()
                alive.assert_called_once_with(old_target.pgid)
            assert watch.call_args.args[0].pgid != old_target.pgid

    assert watch.call_count == 3  # initial kernel plus both replacements
    current_client = backend._kc
    backend.shutdown()
    assert not current_client.channels_running
    backend.shutdown()  # idempotent after a crash/restart sequence


@pytest.mark.slow
def test_old_kernel_workers_do_not_report_current_state_lost(backend):
    """A retained guard callback must describe its own kernel generation."""
    with patch("gptme.tools.python_kernel.watch_memory") as watch:
        backend.execute("old_state = 1")
        old_target = watch.call_args.args[0]
        backend.shutdown()
        backend.execute("current_state = 42")
        current_target = watch.call_args.args[0]
    assert old_target.pgid != current_target.pgid

    # Simulate the guard cleaning up workers left by the earlier kernel.
    old_target.on_killed(
        "Killed the IPython kernel: system memory was nearly exhausted"
    )
    result = backend.execute("current_state")
    assert result.result_text == "42"
    assert "earlier cells are lost" not in result.stderr
    assert "current kernel state is unchanged" in result.stderr
    assert "system memory was nearly exhausted" in result.stderr
    assert "system memory was nearly exhausted" not in backend.execute("1").stderr

    # The replacement's own callback must still report genuine state loss.
    current_target.on_killed(
        "Killed the IPython kernel: system memory was nearly exhausted"
    )
    current_target.kill()
    result = backend.execute("1 + 1")
    assert result.result_text == "2"
    assert "earlier cells are lost" in result.stderr


@pytest.mark.slow
def test_memory_guard_kill_reason_reaches_the_model(backend):
    """When the guard kills the kernel, its explanation surfaces in the output."""
    with patch("gptme.tools.python_kernel.watch_memory") as watch:
        backend.execute("x = 1")
    target = watch.call_args.args[0]
    # Same order as MemoryGuard.check(): explain, then kill.
    target.on_killed("Killed the IPython kernel: system memory was nearly exhausted")
    target.kill()
    result = backend.execute("1 + 1")
    assert result.result_text == "2"
    assert "Killed the IPython kernel" in result.stderr
    assert "earlier cells are lost" in result.stderr
    # Reported once, not on every later cell.
    assert "Killed the IPython kernel" not in backend.execute("2 + 2").stderr


# ---------------------------------------------------------------------------
# uv run --with ipykernel support
# ---------------------------------------------------------------------------


def test_find_uv_returns_none_when_not_available(monkeypatch):
    """_find_uv returns None when uv is not on PATH."""
    import shutil

    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert KernelBackend._find_uv() is None


def test_find_uv_returns_path_when_available(monkeypatch):
    """_find_uv returns a path string when uv is on PATH."""
    import shutil

    monkeypatch.setattr(
        shutil, "which", lambda cmd: "/usr/bin/uv" if cmd == "uv" else None
    )
    result = KernelBackend._find_uv()
    assert result == "/usr/bin/uv"


def test_is_uv_project_true_when_uv_lock_exists(tmp_path, monkeypatch):
    """_is_uv_project returns True when uv.lock is present."""
    (tmp_path / "uv.lock").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))
    assert KernelBackend._is_uv_project() is True


def test_is_uv_project_false_when_no_lock(tmp_path, monkeypatch):
    """_is_uv_project returns False when no uv.lock exists and no pyproject.toml."""
    monkeypatch.chdir(tmp_path)
    assert KernelBackend._is_uv_project() is False


def test_is_uv_project_false_for_plain_pyproject(tmp_path, monkeypatch):
    """A plain pyproject.toml (no uv marker) is not a uv project."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))
    assert KernelBackend._is_uv_project() is False


def test_is_uv_project_true_with_tool_uv_section(tmp_path, monkeypatch):
    """_is_uv_project returns True when pyproject.toml has a [tool.uv] section."""
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'test'\n\n[tool.uv]\ndev-dependencies = []\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))
    assert KernelBackend._is_uv_project() is True


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ("[tool.uv ]\n", True),
        ('[tool."uv"]\n', True),
        ("[tool . uv . sources]\n", True),
        ("tool.uv = {}\n", True),
        ("# [tool.uv]\n[project]\nname = 'test'\n", False),
        ('[project]\ndescription = "[tool.uv]"\n', False),
        ("[tool.uv]\ninvalid = [\n", False),
        ("tool = 'not a table'\n", False),
        ("[tool]\nuv = 'not a table'\n", False),
    ],
)
def test_is_uv_project_parses_toml(tmp_path, monkeypatch, config, expected):
    """Only an actual uv table opts in, regardless of TOML header spelling."""
    (tmp_path / "pyproject.toml").write_text(config)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))
    assert KernelBackend._is_uv_project() is expected


def test_is_uv_project_false_when_poetry_lock(tmp_path, monkeypatch):
    """_is_uv_project returns False when poetry.lock exists (poetry project)."""
    (tmp_path / "pyproject.toml").write_text("[tool.poetry]\nname = 'test'\n")
    (tmp_path / "poetry.lock").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))
    assert KernelBackend._is_uv_project() is False


def test_build_uv_kernel_cmd_returns_none_without_uv(monkeypatch):
    """_build_uv_kernel_cmd returns None when uv is not available."""
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: None))
    assert KernelBackend._build_uv_kernel_cmd() is None


def test_build_uv_kernel_cmd_includes_with_ipykernel(monkeypatch):
    """_build_uv_kernel_cmd returns a command that injects ipykernel via uv."""
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))
    cmd = KernelBackend._build_uv_kernel_cmd()
    assert cmd is not None
    assert "--with" in cmd
    assert "ipykernel" in cmd
    assert "ipykernel_launcher" in cmd
    assert "{connection_file}" in cmd
    # --no-sync implies --frozen without requiring an existing lockfile, and
    # avoids changing packages already installed in the selected environment.
    assert "--no-sync" in cmd


class _FakeKC:
    """Minimal stand-in for ``BlockingKernelClient`` — no real channels."""

    def start_channels(self):
        pass

    def wait_for_ready(self, timeout=None):
        pass

    def stop_channels(self):
        pass


def _run_ensure_started_and_capture_cmd(
    monkeypatch, interrupt_modes: list[str] | None = None
) -> list[str]:
    """Run ``_ensure_started`` with a real KernelManager and return the launch cmd.

    Uses a real ``jupyter_client.KernelManager`` subclass so the assertion checks
    the command jupyter_client would actually launch (built from
    ``kernel_spec.argv`` via ``format_kernel_cmd``), not an attribute it ignores.
    """
    import jupyter_client
    from jupyter_client import KernelManager as RealKernelManager

    captured: list[list[str]] = []

    class RecordingKM(RealKernelManager):
        def start_kernel(self, **_kw):
            # Record exactly what the real launch path builds, then skip the
            # actual subprocess launch.
            captured.append(self.format_kernel_cmd(extra_arguments=[]))
            if interrupt_modes is not None:
                interrupt_modes.append(self.kernel_spec.interrupt_mode)

        def client(self):
            return _FakeKC()

        def is_alive(self):
            return True

        def shutdown_kernel(self, **_kw):
            pass

    monkeypatch.setattr(jupyter_client, "KernelManager", RecordingKM)

    kb = KernelBackend()
    # Stub out _exec_silent so the bootstrap step doesn't run.
    monkeypatch.setattr(kb, "_exec_silent", lambda *_a, **_kw: None)

    kb._ensure_started()
    kb._bridge.stop()

    assert len(captured) == 1
    return captured[0]


@pytest.mark.slow
def test_ensure_started_uses_uv_when_project_python_lacks_ipykernel(
    monkeypatch, tmp_path
):
    """When project Python lacks ipykernel, the launched kernel uses uv run --with ipykernel."""
    # Simulate a project venv whose Python lacks ipykernel.
    fake_python = str(tmp_path / "python")
    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: fake_python)
    )
    monkeypatch.setattr(KernelBackend, "_has_ipykernel", staticmethod(lambda _: False))
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))

    cmd = _run_ensure_started_and_capture_cmd(monkeypatch)

    assert cmd[:2] == ["/usr/bin/uv", "run"]
    assert "--with" in cmd
    assert "ipykernel" in cmd
    assert "ipykernel_launcher" in cmd
    assert "--active" in cmd


@pytest.mark.slow
def test_ensure_started_uv_when_uv_project_without_venv(monkeypatch, tmp_path):
    """A uv project with no activated venv launches via uv run --with ipykernel."""
    (tmp_path / "uv.lock").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: None)
    )
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))

    cmd = _run_ensure_started_and_capture_cmd(monkeypatch)

    assert cmd[:2] == ["/usr/bin/uv", "run"]
    assert "--with" in cmd and "ipykernel" in cmd


@pytest.mark.slow
def test_uv_kernel_interrupts_via_control_channel(monkeypatch, tmp_path):
    """A uv-launched kernel must not be interrupted by a process-group SIGINT.

    The kernel is a child of `uv`, which forwards the SIGINT it receives from
    the group signal; the kernel then gets a second KeyboardInterrupt that
    lands in the next cell. Message mode makes ipykernel signal only itself.
    """
    (tmp_path / "uv.lock").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: None)
    )
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))

    modes: list[str] = []
    cmd = _run_ensure_started_and_capture_cmd(monkeypatch, modes)

    assert cmd[:2] == ["/usr/bin/uv", "run"]
    assert modes == ["message"]


@pytest.mark.slow
def test_direct_kernel_keeps_signal_interrupts(monkeypatch, tmp_path):
    """A kernel launched directly from a Python keeps signal-mode interrupts."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: None)
    )
    monkeypatch.setattr(KernelBackend, "_is_uv_project", staticmethod(lambda: False))

    modes: list[str] = []
    cmd = _run_ensure_started_and_capture_cmd(monkeypatch, modes)

    assert cmd[0] != "/usr/bin/uv"
    assert "ipykernel_launcher" in cmd
    assert modes == ["signal"]


@pytest.mark.slow
def test_ensure_started_falls_back_to_default_when_uv_launch_fails(
    monkeypatch, tmp_path
):
    """A failed uv-based launch retries with gptme's default Python instead of erroring."""
    import jupyter_client
    from jupyter_client import KernelManager as RealKernelManager

    fake_python = str(tmp_path / "python")
    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: fake_python)
    )
    monkeypatch.setattr(KernelBackend, "_has_ipykernel", staticmethod(lambda _: False))
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))

    attempts = {"n": 0}
    captured: list[list[str]] = []

    class FlakyKC:
        """Kernel client that fails readiness on the first launch attempt."""

        def start_channels(self):
            pass

        def stop_channels(self):
            pass

        def wait_for_ready(self, timeout=None):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("simulated uv launch failure")

    class RecordingKM(RealKernelManager):
        def start_kernel(self, **_kw):
            captured.append(self.format_kernel_cmd(extra_arguments=[]))

        def client(self):
            return FlakyKC()

        def is_alive(self):
            return True

        def shutdown_kernel(self, **_kw):
            pass

    monkeypatch.setattr(jupyter_client, "KernelManager", RecordingKM)

    kb = KernelBackend()
    monkeypatch.setattr(kb, "_exec_silent", lambda *_a, **_kw: None)

    kb._ensure_started()
    kb._bridge.stop()

    # First attempt used uv; the retry used the default spec (not uv).
    assert len(captured) == 2
    assert captured[0][:2] == ["/usr/bin/uv", "run"]
    assert captured[1][0] != "/usr/bin/uv"
    assert "ipykernel_launcher" in captured[1]


@pytest.mark.slow
@pytest.mark.parametrize("times", [1, 2])
def test_kernel_starts_again_when_another_program_took_its_port(
    monkeypatch, backend, times
):
    """The kernel opens its ports a second after they were picked, so one can be gone."""
    import socket

    from jupyter_client.provisioning import LocalProvisioner

    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: None)
    )
    monkeypatch.setattr(KernelBackend, "_is_uv_project", staticmethod(lambda: False))
    real_launch = LocalProvisioner.launch_kernel
    taken: list[socket.socket] = []
    ports = []

    async def launch(self, cmd, **kwargs):
        ports.append(self.parent.shell_port)
        if len(taken) < times:
            other = socket.socket()
            taken.append(other)
            other.bind(("127.0.0.1", self.parent.shell_port))
            other.listen()
        return await real_launch(self, cmd, **kwargs)

    monkeypatch.setattr(LocalProvisioner, "launch_kernel", launch)
    try:
        if times == 1:
            assert backend.execute("1 + 1").result_text == "2"
        else:
            # It gives up after the second start, and leaves nothing behind.
            with pytest.raises(RuntimeError, match="Kernel failed to start"):
                backend.execute("1 + 1")
            assert backend._kc is None
    finally:
        for other in taken:
            other.close()
    assert len(ports) == 2
    assert ports[0] != ports[1]


@pytest.mark.slow
@pytest.mark.parametrize("failure_stage", ["start", "ready"])
@pytest.mark.parametrize("failure_attempt", [1, 2])
def test_ensure_started_cleans_up_os_errors(
    monkeypatch, backend, failure_stage, failure_attempt
):
    """Startup errors clean up both attempts, even if shutdown itself fails."""
    import jupyter_client
    from jupyter_client import KernelManager as RealKernelManager

    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: None)
    )
    monkeypatch.setattr(KernelBackend, "_is_uv_project", staticmethod(lambda: True))
    monkeypatch.setattr(KernelBackend, "_find_uv", staticmethod(lambda: "/usr/bin/uv"))
    monkeypatch.setattr(backend, "_exec_silent", lambda *_a, **_kw: None)
    managers = []
    stopped = []
    shutdown = []

    class FailingKM(RealKernelManager):
        def start_kernel(self, **_kw):
            managers.append(self)
            if failure_stage == "start":
                raise OSError("launch failed")

        def client(self):
            attempt = len(managers)

            class Client(_FakeKC):
                def stop_channels(self):
                    stopped.append(attempt)

                def wait_for_ready(self, timeout=None):
                    if failure_stage == "ready":
                        raise OSError("readiness failed")

            return Client()

        def shutdown_kernel(self, **_kw):
            shutdown.append(self)
            raise RuntimeError("shutdown failed too")

    class HealthyKM(FailingKM):
        def start_kernel(self, **_kw):
            managers.append(self)

        def client(self):
            return _FakeKC()

    def manager():
        # Fail the uv attempt; optionally fail the default-spec retry as well.
        return FailingKM() if len(managers) < failure_attempt else HealthyKM()

    monkeypatch.setattr(jupyter_client, "KernelManager", manager)
    if failure_attempt == 2:
        with pytest.raises(RuntimeError, match="Kernel failed to start") as exc:
            backend._ensure_started()
        assert isinstance(exc.value.__cause__, OSError)
        assert backend._kc is None
        assert not backend._started
    else:
        backend._ensure_started()
        assert backend._started
    assert shutdown == managers[:failure_attempt]
    assert stopped == (
        list(range(1, failure_attempt + 1)) if failure_stage == "ready" else []
    )


@pytest.mark.slow
@pytest.mark.parametrize("replacement_fails", [False, True])
def test_dead_kernel_stops_channels_before_replacement(
    backend, monkeypatch, replacement_fails
):
    """A dead kernel's client channels are stopped before its replacement is built."""
    import jupyter_client

    events: list[str] = []

    class OldClient:
        def stop_channels(self):
            events.append("stop_channels")

    class OldManager:
        def is_alive(self):
            return False

    backend._started = True
    backend._kc = OldClient()
    backend._km = OldManager()

    class NewManager:
        kernel_spec = None

        def start_kernel(self, **_kw):
            events.append("start")

        def client(self):
            events.append("client")
            return _FakeKC()

        def is_alive(self):
            return True

        def shutdown_kernel(self, **_kw):
            pass

    def make_manager():
        events.append("construct")
        if replacement_fails:
            raise RuntimeError("replacement construction failed")
        return NewManager()

    monkeypatch.setattr(jupyter_client, "KernelManager", make_manager)
    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: None)
    )
    monkeypatch.setattr(KernelBackend, "_is_uv_project", staticmethod(lambda: False))
    monkeypatch.setattr(backend, "_exec_silent", lambda *_a, **_kw: None)
    monkeypatch.setattr(backend, "_watch_memory", lambda: events.append("watch_memory"))

    if replacement_fails:
        with pytest.raises(RuntimeError, match="replacement construction failed"):
            backend._ensure_started()
    else:
        backend._ensure_started()
        assert backend._started
        assert "watch_memory" in events
        assert events.index("start") > events.index("construct")

    # The old client is cleaned up even if the replacement never gets built.
    assert events.index("stop_channels") < events.index("construct")


@pytest.mark.slow
def test_ensure_started_uses_project_python_when_ipykernel_present(
    monkeypatch, tmp_path
):
    """Project Python with ipykernel is used directly as the kernel command."""
    project_python = str(tmp_path / "python")
    monkeypatch.setattr(
        KernelBackend, "_find_project_python", staticmethod(lambda: project_python)
    )
    monkeypatch.setattr(KernelBackend, "_has_ipykernel", staticmethod(lambda _: True))

    cmd = _run_ensure_started_and_capture_cmd(monkeypatch)

    assert cmd[0] == project_python
    assert "ipykernel_launcher" in cmd


@pytest.fixture
def offline_uv_ipykernel(monkeypatch, tmp_path):
    """Let ``uv run --with ipykernel`` resolve and install without a network.

    uv gets a stand-in ``ipykernel`` wheel holding only a ``.pth`` file that
    points at the ipykernel (and its dependencies) of the running tests. The
    empty cache keeps a real, previously downloaded ipykernel out of the result.
    """
    import zipfile
    from pathlib import Path

    import ipykernel

    installed = Path(ipykernel.__file__).parent.parent
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    info = "ipykernel-9999.dist-info"
    files = {
        "installed_ipykernel.pth": f"{installed}\n",
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: ipykernel\nVersion: 9999\n",
        f"{info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: gptme-tests\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    record = f"{info}/RECORD"
    files[record] = "".join(f"{name},,\n" for name in [*files, record])
    with zipfile.ZipFile(wheels / "ipykernel-9999-py3-none-any.whl", "w") as wheel:
        for name, content in files.items():
            wheel.writestr(name, content)

    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    monkeypatch.setenv("UV_OFFLINE", "1")


@pytest.mark.slow
@pytest.mark.parametrize("lock_state", ["missing", "stale"])
def test_uv_kernel_preserves_lock_and_active_environment(
    monkeypatch, tmp_path, offline_uv_ipykernel, lock_state
):
    """Launch a real uv kernel with a non-default venv and an uninstalled package."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not installed")

    project = tmp_path / "project"
    project.mkdir()
    pyproject = project / "pyproject.toml"
    pyproject.write_text('[project]\nname = "kernel-probe"\nversion = "0.0.0"\n')
    monkeypatch.chdir(project)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    lock = project / "uv.lock"
    if lock_state == "stale":
        subprocess.run([uv, "lock", "--offline"], check=True, capture_output=True)
        pyproject.write_text(pyproject.read_text().replace("0.0.0", "0.0.1"))
    lock_before = lock.read_bytes() if lock.exists() else None
    pyproject_before = pyproject.read_bytes()

    active = tmp_path / "selected-env"
    subprocess.run(
        [uv, "venv", "--python", sys.executable, str(active)],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("VIRTUAL_ENV", str(active))
    python = KernelBackend._find_project_python()
    assert python is not None
    assert not KernelBackend._has_ipykernel(python)
    site_packages = Path(
        subprocess.check_output(
            [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    marker = site_packages / "selected_env_marker.py"
    marker.write_text("VALUE = 'selected environment preserved'\n")

    kb = KernelBackend()
    try:
        result = kb.execute(
            "import selected_env_marker; print(selected_env_marker.VALUE)"
        )
        assert result.error is None, result.error
        assert "selected environment preserved" in result.stdout
    finally:
        kb.shutdown()

    assert pyproject.read_bytes() == pyproject_before
    assert (lock.read_bytes() if lock.exists() else None) == lock_before
    assert marker.exists()
    assert not (project / ".venv").exists()
    assert not KernelBackend._has_ipykernel(python)
