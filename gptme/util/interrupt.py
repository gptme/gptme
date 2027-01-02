"""
Sets up a KeyboardInterrupt handler to handle Ctrl-C during the chat loop.
"""

import atexit
import os
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from types import FrameType
from typing import Any, SupportsIndex

from . import console


class CliTermination(SystemExit):
    """External CLI termination that must escape tool error capture."""


# How long the exit cleanup may take after a termination signal.
TERMINATION_CLEANUP_S = 10.0

# What handle_termination_signals() left installed after a signal. A later call in
# the same process replaces it like the default action.
_left_after_signal: Any = signal.SIG_DFL


def handle_termination_signals(
    on_signal: Callable[[int], None] | None = None,
) -> Callable[[], None]:
    """Let Python cleanup run on SIGTERM, and on SIGHUP (a closed terminal window).

    By default both end the process at once and leave detached background jobs
    alive, with their ports taken. Only the default action is replaced: under
    nohup SIGHUP is ignored and stays so. ``on_signal`` gets the exit code before
    the main thread unwinds, and then has to end the process itself: further
    signals don't interrupt the unwinding. Returns a function that undoes it. Once
    a signal has come, further ones are ignored for ``TERMINATION_CLEANUP_S``,
    because the atexit cleanup still has to run, and then end the process again.
    """
    ended_at: float | None = None

    def terminate(signum: int, frame: FrameType | None) -> None:
        nonlocal ended_at
        now = time.monotonic()
        # Closing a window sends SIGHUP more than once (the kernel and the shell).
        # Raising again would cut short the cleanup the first one started.
        if ended_at is not None and (
            on_signal is not None or now - ended_at < TERMINATION_CLEANUP_S
        ):
            return
        ended_at = now
        if on_signal is not None:
            on_signal(128 + signum)
        raise CliTermination(128 + signum)

    def ignore_during_cleanup(signum: int, frame: FrameType | None) -> None:
        # Not SIG_IGN: child processes would inherit it, and a host that catches
        # the SystemExit could never be stopped again.
        if ended_at is None or time.monotonic() - ended_at >= TERMINATION_CLEANUP_S:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

    handled = [
        getattr(signal, name)
        for name in ("SIGTERM", "SIGHUP")  # Windows has no SIGHUP
        if hasattr(signal, name)
        # Python sets signal handlers in the main thread only
        and threading.current_thread() is threading.main_thread()
        and signal.getsignal(getattr(signal, name))
        in (signal.SIG_DFL, _left_after_signal)
    ]
    for signum in handled:
        signal.signal(signum, terminate)

    def restore() -> None:
        global _left_after_signal
        left = signal.SIG_DFL if ended_at is None else ignore_during_cleanup
        for signum in handled:
            if signal.getsignal(signum) is terminate:
                signal.signal(signum, left)
        _left_after_signal = left

    return restore


# How long the main thread may take to stop after the signal, and after that
# other threads that Python waits for at exit.
TERMINATION_GRACE_S = 2.0

# How long the main thread may take from there to Python's exit: flushing telemetry
# and closing MCP servers have time limits of their own, which add up. If Python
# hasn't begun to exit by then, a host caught the SystemExit and goes on.
TERMINATION_EXIT_S = 60.0


@contextmanager
def ending_on_termination(
    stop: Callable[[], object] | None = None, *, unwind_s: float | None = None
) -> Generator[None, None, None]:
    """End the process on SIGTERM and SIGHUP (a closed window), whatever still runs.

    The signal unwinds the main thread, but that can take long: in gptme-tui,
    ``app.run()`` first waits for the turn's thread, which ``stop`` asks to end.
    After that Python waits for all other non-daemon threads (parallel subagents)
    before it runs the atexit cleanup (background jobs, watches, shells). If the
    unwinding takes more than ``unwind_s`` or the other threads more than
    ``TERMINATION_GRACE_S``, run that cleanup from here and exit. Only one of the
    two threads does it, and here it has a time limit.
    """
    if unwind_s is None:
        unwind_s = TERMINATION_GRACE_S
    codes: queue.SimpleQueue[int | None] = queue.SimpleQueue()
    unwound = threading.Event()
    exiting = threading.Event()
    cleanup = threading.Lock()  # never released: whoever gets it ends the process

    def clean_up() -> None:
        atexit._run_exitfuncs()
        # os._exit() drops what is still buffered, e.g. output sent to a file.
        for stream in (sys.stdout, sys.stderr):
            with suppress(Exception):
                stream.flush()

    def end() -> None:
        code = codes.get()
        if code is None:
            return
        if stop is not None:
            stop()
        if unwound.wait(unwind_s):
            if not exiting.wait(TERMINATION_EXIT_S):
                return  # a host caught the exception and goes on
            time.sleep(TERMINATION_GRACE_S)
        if not cleanup.acquire(blocking=False):
            return
        # A callback may wait for a lock that the stuck turn holds.
        callbacks = threading.Thread(target=clean_up, daemon=True)
        callbacks.start()
        callbacks.join(TERMINATION_CLEANUP_S)
        os._exit(code)

    def claim_cleanup() -> None:
        if threading.current_thread() is not threading.main_thread():
            return  # called from end(), which has claimed it
        if not cleanup.acquire(blocking=False):
            ending.join()  # It is cleaning up and then ends the process.

    # Started now: a signal handler must not start a thread, because the signal may
    # have interrupted a holder of threading's locks. SimpleQueue.put is reentrant.
    ending = threading.Thread(target=end, daemon=True)
    ending.start()
    signalled = False

    def on_signal(code: int) -> None:
        nonlocal signalled
        signalled = True
        codes.put(code)

    restore = handle_termination_signals(on_signal)
    try:
        yield
    finally:
        restore()
        if signalled:
            atexit.register(claim_cleanup)  # last in, so it runs first
            # Runs before Python waits for other threads, unlike atexit callbacks.
            register = getattr(threading, "_register_atexit", atexit.register)
            with suppress(RuntimeError):  # already shutting down
                register(exiting.set)
            unwound.set()
            if cleanup.locked():
                ending.join()
        else:
            codes.put(None)


class UserInterrupt(KeyboardInterrupt):
    """The user's Ctrl+C or Stop, unlike one that code in a cell raises itself."""


# Tracebacks print the class name, and the model reads "KeyboardInterrupt" there.
UserInterrupt.__name__ = UserInterrupt.__qualname__ = "KeyboardInterrupt"


# Use ContextVar for thread/session isolation
# In server/multi-session scenarios, each session has its own interrupt state
_interruptible_var: ContextVar[bool] = ContextVar("interruptible", default=False)
_last_interrupt_time_var: ContextVar[float] = ContextVar(
    "last_interrupt_time", default=0.0
)


def handle_keyboard_interrupt(signum, frame):  # pragma: no cover
    """
    This handler allows interruption of the assistant or tool execution when in an interruptible state,
    while still providing a safeguard against accidental exits during user input.
    """
    # Don't raise in non-main threads — causes "Exception ignored during
    # thread shutdown" errors, especially on Windows where worker threads
    # use threading-based I/O instead of select().
    if threading.current_thread() is not threading.main_thread():
        return

    current_time = time.time()

    # if testing with pytest
    testing = bool(os.getenv("PYTEST_CURRENT_TEST"))

    if _interruptible_var.get() or testing:
        raise UserInterrupt

    _last_interrupt_time_var.set(current_time)
    console.print()
    console.log("Interrupted. Press Ctrl-D to exit.")


def set_interruptible():
    """Set the interruptible flag for the current context/session."""
    _interruptible_var.set(True)


def clear_interruptible():
    """Clear the interruptible flag for the current context/session."""
    _interruptible_var.set(False)


@contextmanager
def interruptible() -> Generator[None, None, None]:
    """Let Ctrl-C raise KeyboardInterrupt in this block, then restore the flag."""
    before = _interruptible_var.get()
    _interruptible_var.set(True)
    try:
        yield
    finally:
        _interruptible_var.set(before)


# --- Interrupting a tool on another thread -----------------------------------
#
# Tools run on whatever thread runs the chat loop. In the TUI that is a worker
# thread, which Ctrl+C (a key press in raw mode, not SIGINT) and signal-based
# timeouts can't reach. These helpers interrupt such a thread: the exception
# lands at its next Python bytecode, so a blocking C call (time.sleep, a
# subprocess wait, a socket read) delays it. Killing the processes the tool
# started unblocks a subprocess wait; interruptible_sleep() covers time.sleep.


_raised_in: set[int] = set()  # threads that clear_pending() has something to do for
# Threads inside hold_thread_interrupt(), with the exception that waits for its end
_held: dict[int, type[BaseException] | None] = {}
_held_lock = threading.Lock()


def raise_in_thread(thread_id: int, exc: type[BaseException]) -> bool:
    """Raise ``exc`` in another thread at its next bytecode."""
    import ctypes

    if exc is KeyboardInterrupt:
        exc = UserInterrupt
    with _held_lock:
        if thread_id in _held:
            _held[thread_id] = exc
            return True
        _raised_in.add(thread_id)
        return (
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(thread_id), ctypes.py_object(exc)
            )
            == 1
        )


@contextmanager
def hold_thread_interrupt() -> Generator[None, None, None]:
    """Let a raise_in_thread() into this thread land only after the block.

    For taking something and storing it, where a raise in between would lose it.
    Keep the block short: a stop waits for it. Doesn't nest, and doesn't hold a
    Ctrl-C that arrives as a signal.
    """
    thread_id = threading.get_ident()
    try:
        with _held_lock:
            _held[thread_id] = None
        yield
    finally:
        exc: type[BaseException] | None = None
        while True:
            try:
                with _held_lock:
                    exc = _held.pop(thread_id, None) or exc
                break
            except KeyboardInterrupt as e:
                # A Ctrl-C in here must not leave the entry behind: every later
                # raise into this thread would then wait forever.
                exc = type(e)
        if exc is not None:
            raise exc


def clear_pending(thread_id: int) -> None:
    """Drop an exception raised with raise_in_thread() that hasn't landed yet.

    Does nothing when none was raised: on Python 3.11, clearing an empty slot
    makes the thread spin forever under a profiler or tracer (``--profile``).
    """
    if thread_id not in _raised_in:
        return
    import ctypes

    _raised_in.discard(thread_id)
    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), None)


_tracking: dict[int, list[set[int]]] = {}  # thread id -> stack of pid sets
_tracking_lock = threading.Lock()
_popen_hooked = False


def _hook_popen() -> None:
    """Record the pid of each subprocess.Popen started on a tracking thread."""
    global _popen_hooked
    import subprocess

    with _tracking_lock:
        if _popen_hooked:
            return
        _popen_hooked = True
    original = subprocess.Popen.__init__

    def __init__(self, *args, **kwargs) -> None:
        original(self, *args, **kwargs)
        with _tracking_lock:
            for pids in _tracking.get(threading.get_ident(), ()):
                pids.add(self.pid)

    subprocess.Popen.__init__ = __init__  # type: ignore[method-assign]


def start_tracking() -> set[int]:
    """Start recording processes this thread starts (via subprocess); the
    returned set fills as they start. Nests; end with stop_tracking()."""
    _hook_popen()
    pids: set[int] = set()
    with _tracking_lock:
        _tracking.setdefault(threading.get_ident(), []).append(pids)
    return pids


def stop_tracking(pids: set[int]) -> None:
    with _tracking_lock:
        stack = _tracking.get(threading.get_ident(), [])
        # by identity: nested sets are often equal (e.g. both empty), and
        # removing an outer one would stop it from recording new processes
        for i in reversed(range(len(stack))):
            if stack[i] is pids:
                del stack[i]
                break
        if not stack:
            _tracking.pop(threading.get_ident(), None)


def kill_processes(pids: set[int]) -> None:
    """Kill tracked processes and their descendants: SIGTERM, then SIGKILL.

    Only those in this process's group: persistent shells and background
    jobs run in their own sessions and are managed separately. The tree is
    listed once, so workers re-parented after SIGTERM are still killed.
    """
    import signal

    from ..tools.shell import _descendant_pids

    group = os.getpgrp()
    targets: list[int] = []
    for pid in pids:
        try:
            if os.getpgid(pid) != group:
                continue
        except ProcessLookupError:
            continue
        targets += [*_descendant_pids(pid), pid]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in targets:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        if sig == signal.SIGTERM and targets:
            time.sleep(0.2)


class ToolInterrupt:
    """Lets another thread stop the tool that this thread is running.

    The worker calls start() before a tool and end() after it. interrupt()
    does nothing outside that window, so it never lands in other code.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread_id: int | None = None
        self._processes: set[int] = set()

    def start(self) -> None:
        self._processes = start_tracking()
        with self._lock:
            self._thread_id = threading.get_ident()

    @property
    def active(self) -> bool:
        with self._lock:
            return self._thread_id is not None

    def end(self) -> None:
        # Set once this call has closed the window, so a retry after an
        # interrupt that landed below still stops the tracking.
        closed = False
        while True:
            # The interrupt can still land here, or be pending.
            try:
                with self._lock:
                    if self._thread_id is not None:
                        closed = True
                        self._thread_id = None
                    elif not closed:
                        return
                    clear_pending(threading.get_ident())
                break
            except KeyboardInterrupt:
                continue
        stop_tracking(self._processes)

    def interrupt(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._thread_id is None:
                return
            raise_in_thread(self._thread_id, KeyboardInterrupt)
            processes = set(self._processes)
        if os.name == "nt":  # kill_processes needs POSIX process groups
            return
        # A stopping headless parent must finish escalation before it exits.
        if wait:
            kill_processes(processes)
        else:
            threading.Thread(
                target=kill_processes, args=(processes,), daemon=True
            ).start()


# Chat loops on worker threads whose running tool another thread may stop
# (thread-mode sub-agents). Outside stoppable_worker(), tool_window() does nothing.
_workers: dict[threading.Thread, tuple[ToolInterrupt, threading.Event]] = {}


@contextmanager
def stoppable_worker() -> Generator[None, None, None]:
    """Let stop_worker_tool() reach the tools this thread runs in this block."""
    thread = threading.current_thread()
    tool = ToolInterrupt()
    _workers[thread] = (tool, threading.Event())
    try:
        yield
    finally:
        tool.end()
        _workers.pop(thread, None)


def enter_tool_window() -> ToolInterrupt | None:
    """Open the window in which stop_worker_tool() reaches this thread.

    Returns what to call end() on, or None on a thread that isn't stoppable
    or whose window is already open: a tool run by another tool shares its
    caller's window, and closing that would put the caller out of reach.
    """
    worker = _workers.get(threading.current_thread())
    if worker is None or worker[0].active:
        return None
    worker[0].start()
    return worker[0]


def raise_if_worker_stopped() -> None:
    """Raise if this thread was stopped before its next tool started."""
    worker = _workers.get(threading.current_thread())
    if worker is not None and worker[1].is_set():
        raise KeyboardInterrupt


def stop_worker_tool(thread: threading.Thread) -> None:
    """Stop the tool that a stoppable worker runs, and any it would start next."""
    worker = _workers.get(thread)
    if worker is None or worker[1].is_set():
        return
    worker[1].set()
    worker[0].interrupt(wait=True)


_real_sleep = time.sleep


def _sliced_sleep(secs: "float | SupportsIndex") -> None:
    """time.sleep that an exception raised from another thread can stop."""
    secs = float(secs)
    if secs < 0:
        raise ValueError("sleep length must be non-negative")
    end = time.monotonic() + secs
    while (left := end - time.monotonic()) > 0:
        _real_sleep(min(left, 0.1))


class interruptible_sleep:
    """Within this block, ``time.sleep`` can be interrupted from another
    thread (it sleeps in short slices). Process-wide while active; nests."""

    _depth = 0
    _lock = threading.Lock()

    def __enter__(self) -> None:
        with self._lock:
            type(self)._depth += 1
            time.sleep = _sliced_sleep

    def __exit__(self, *exc: object) -> None:
        with self._lock:
            type(self)._depth -= 1
            if not self._depth:
                time.sleep = _real_sleep
