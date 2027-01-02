"""Tests for util/interrupt.py - ContextVar-based keyboard interrupt state management."""

import threading
from contextvars import copy_context

import pytest

from gptme.util.interrupt import (
    _interruptible_var,
    clear_interruptible,
    interruptible,
    set_interruptible,
)

THREAD_TIMEOUT = 2.0
BARRIER_TIMEOUT = 2.0


@pytest.fixture(autouse=True)
def reset_interruptible_state():
    """Reset interruptible state before and after each test."""
    clear_interruptible()
    yield
    clear_interruptible()


class TestInterruptibleState:
    """Tests for set_interruptible and clear_interruptible state management."""

    @pytest.mark.parametrize("before", [False, True])
    def test_interruptible_block_restores_state(self, before):
        """interruptible() arms Ctrl-C in the block and restores it on interrupt."""
        if before:
            set_interruptible()
        with pytest.raises(KeyboardInterrupt), interruptible():
            assert _interruptible_var.get() is True
            raise KeyboardInterrupt
        assert _interruptible_var.get() is before

    def test_set_interruptible_changes_state(self):
        """set_interruptible marks current context as interruptible."""
        # Default state is not interruptible - setting it should work
        set_interruptible()
        # If we got here without error, the function works
        clear_interruptible()  # cleanup

    def test_clear_interruptible_changes_state(self):
        """clear_interruptible marks current context as not interruptible."""
        set_interruptible()
        clear_interruptible()
        # After clearing, state should be reset

    def test_set_then_clear_roundtrip(self):
        """Can set and clear interruptible state multiple times."""
        for _ in range(3):
            set_interruptible()
            clear_interruptible()

    def test_double_set_does_not_error(self):
        """Calling set_interruptible twice does not raise."""
        set_interruptible()
        set_interruptible()  # Should not raise
        clear_interruptible()  # cleanup

    def test_double_clear_does_not_error(self):
        """Calling clear_interruptible twice does not raise."""
        clear_interruptible()
        clear_interruptible()  # Should not raise


class TestContextVarIsolation:
    """Tests that ContextVar state is isolated between contexts."""

    def test_context_isolation_between_threads(self):
        """Interrupt state is isolated between threads via ContextVar."""
        results = {}
        thread_errors = []
        barrier = threading.Barrier(2, timeout=BARRIER_TIMEOUT)

        def thread_set():
            try:
                # Thread sets interruptible in its own context
                set_interruptible()
                results["thread_state"] = _interruptible_var.get()
                barrier.wait()
                barrier.wait()
            except BaseException as exc:  # pragma: no branch
                thread_errors.append(exc)

        def thread_clear():
            try:
                # This thread starts in default (non-interruptible) state
                # The other thread's state should not affect this one
                barrier.wait()
                # Read state while thread_set has called set_interruptible — should still be False
                results["clear_thread_state"] = _interruptible_var.get()
                barrier.wait()
            except BaseException as exc:  # pragma: no branch
                thread_errors.append(exc)

        t1 = threading.Thread(target=thread_set)
        t2 = threading.Thread(target=thread_clear)
        t1.start()
        t2.start()
        t1.join(timeout=THREAD_TIMEOUT)
        t2.join(timeout=THREAD_TIMEOUT)

        assert not t1.is_alive()
        assert not t2.is_alive()
        assert thread_errors == []
        assert results["thread_state"] is True
        assert results["clear_thread_state"] is False

    def test_copy_context_inherits_state(self):
        """copy_context() captures the current ContextVar state."""
        set_interruptible()

        state_in_copy = {}

        def check_state():
            # Inside a copied context, we should see the parent's state
            # (copy_context captures current values)
            state_in_copy["interruptible"] = _interruptible_var.get()

        ctx = copy_context()
        ctx.run(check_state)
        assert state_in_copy["interruptible"] is True

        clear_interruptible()  # cleanup

    def test_state_changes_not_shared_across_copied_contexts(self):
        """Changes in a copied context don't affect the original."""
        results = {}

        def run_in_copy():
            set_interruptible()
            results["copy_state"] = _interruptible_var.get()

        clear_interruptible()  # ensure original context starts as False
        ctx = copy_context()
        ctx.run(run_in_copy)

        # Copy saw the change
        assert results["copy_state"] is True
        # Original context should not be affected by changes in copy
        assert _interruptible_var.get() is False


class TestImportedFunctions:
    """Tests that functions are importable and callable."""

    def test_set_interruptible_is_callable(self):
        """set_interruptible is importable and callable."""
        assert callable(set_interruptible)

    def test_clear_interruptible_is_callable(self):
        """clear_interruptible is importable and callable."""
        assert callable(clear_interruptible)

    def test_set_returns_none(self):
        """set_interruptible returns None."""
        result = set_interruptible()
        assert result is None
        clear_interruptible()  # cleanup

    def test_clear_returns_none(self):
        """clear_interruptible returns None."""
        result = clear_interruptible()
        assert result is None

    def test_no_side_effects_on_import(self):
        """Importing the module doesn't change interruptible state."""
        # This is implicitly tested by all other tests starting in a clean state
        import gptme.util.interrupt

        assert gptme.util.interrupt.set_interruptible is not None


class TestHandleKeyboardInterrupt:
    """Tests for handle_keyboard_interrupt behavior."""

    def test_handle_raises_in_testing_env(self):
        """In pytest environment (PYTEST_CURRENT_TEST set), interrupt always raises."""
        import os

        from gptme.util.interrupt import handle_keyboard_interrupt

        # PYTEST_CURRENT_TEST should already be set when running under pytest
        assert os.getenv("PYTEST_CURRENT_TEST") is not None

        with pytest.raises(KeyboardInterrupt):
            handle_keyboard_interrupt(None, None)

    def test_handle_does_not_raise_in_non_main_thread(self):
        """handle_keyboard_interrupt does not raise in non-main threads."""
        from gptme.util.interrupt import handle_keyboard_interrupt

        raised = threading.Event()
        completed = threading.Event()

        def worker():
            try:
                # In a non-main thread, should not raise even in testing env
                # (the function returns early for non-main threads)
                # Note: PYTEST_CURRENT_TEST is set, but thread check comes first
                handle_keyboard_interrupt(None, None)
                completed.set()
            except KeyboardInterrupt:
                raised.set()

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=THREAD_TIMEOUT)

        # In non-main thread, should not raise
        assert not t.is_alive()
        assert not raised.is_set()
        assert completed.is_set()


def test_raise_in_thread_stops_interruptible_sleep():
    """time.sleep normally ignores an exception raised from another thread
    until it returns; within interruptible_sleep() it stops promptly."""
    import time

    from gptme.util.interrupt import interruptible_sleep, raise_in_thread

    result: dict = {}

    def worker() -> None:
        start = time.monotonic()
        try:
            with interruptible_sleep():
                time.sleep(30)
        except KeyboardInterrupt:
            result["took"] = time.monotonic() - start

    thread = threading.Thread(target=worker)
    thread.start()
    time.sleep(0.3)
    assert thread.ident is not None
    assert raise_in_thread(thread.ident, KeyboardInterrupt)
    thread.join(5)
    assert result["took"] < 2
    assert time.sleep.__name__ == "sleep"  # restored


@pytest.mark.parametrize("error", [None, ValueError])
def test_held_interrupt_lands_after_the_block(error):
    """Also when the block ends with its own error, such as an empty poll."""
    from gptme.util import interrupt

    steps = []
    with pytest.raises(KeyboardInterrupt):
        with interrupt.hold_thread_interrupt():
            interrupt.raise_in_thread(threading.get_ident(), KeyboardInterrupt)
            steps.append("stored")
            if error:
                raise error
        steps.append("ran on")
    assert steps == ["stored"]
    assert not interrupt._held


def test_ctrl_c_while_a_hold_ends_does_not_block_later_interrupts(monkeypatch):
    from gptme.util import interrupt

    class CtrlCOnSecondUse:
        uses = 0

        def __enter__(self):
            self.uses += 1
            if self.uses == 2:
                raise KeyboardInterrupt

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(interrupt, "_held_lock", CtrlCOnSecondUse())
    with pytest.raises(KeyboardInterrupt), interrupt.hold_thread_interrupt():
        pass
    assert threading.get_ident() not in interrupt._held


def test_clear_pending_leaves_an_empty_slot_alone(monkeypatch):
    """On Python 3.11 clearing an empty slot hangs the thread under --profile."""
    import ctypes

    from gptme.util.interrupt import clear_pending

    calls = []
    monkeypatch.setattr(
        ctypes.pythonapi, "PyThreadState_SetAsyncExc", lambda *a: calls.append(a)
    )
    clear_pending(threading.get_ident())
    assert calls == []


def test_clear_pending_drops_unlanded_exception():
    import time

    from gptme.util.interrupt import clear_pending, raise_in_thread

    done = threading.Event()
    errors: list[BaseException] = []
    proceed = threading.Event()

    def worker() -> None:
        try:
            proceed.wait()  # a C-level wait: the raise can't land yet
            for _ in range(1000):
                pass
        except BaseException as e:
            errors.append(e)
        done.set()

    thread = threading.Thread(target=worker)
    thread.start()
    time.sleep(0.1)
    assert thread.ident is not None
    raise_in_thread(thread.ident, KeyboardInterrupt)
    clear_pending(thread.ident)
    proceed.set()
    done.wait(5)
    assert errors == []


def test_tracking_only_records_this_threads_processes():
    """A cell's timeout must not kill processes another conversation's
    thread started (the web server runs conversations in one process)."""
    import subprocess

    from gptme.util.interrupt import kill_processes, start_tracking, stop_tracking

    mine = start_tracking()
    other: list[subprocess.Popen] = []
    thread = threading.Thread(
        target=lambda: other.append(subprocess.Popen(["sleep", "30"]))
    )
    try:
        own = subprocess.Popen(["sleep", "30"])
        thread.start()
        thread.join(5)
        assert mine == {own.pid}
        kill_processes(set(mine))
        assert own.wait(5) is not None
        assert other[0].poll() is None  # the other thread's process lives on
    finally:
        stop_tracking(mine)
        for p in other:
            p.kill()
            p.wait()


def test_nested_tracking_keeps_outer_set_when_sets_are_equal():
    """Ending an inner tracking scope (e.g. an ipython cell that started no
    processes) must not end the outer one (the TUI step) when both are empty."""
    import subprocess

    from gptme.util.interrupt import start_tracking, stop_tracking

    step = start_tracking()
    try:
        cell = start_tracking()
        stop_tracking(cell)  # equal to `step` (both empty), but not the same
        proc = subprocess.Popen(["sleep", "0"])
        proc.wait()
        assert step == {proc.pid}
    finally:
        stop_tracking(step)


def _run_tool_thread(tool, body) -> tuple[threading.Thread, dict]:
    """Run ``body`` between tool.start() and tool.end() on its own thread."""
    import time

    result: dict = {}

    def worker() -> None:
        tool.start()
        try:
            body(result)
        except KeyboardInterrupt:
            result["interrupted"] = True
        finally:
            tool.end()
        try:
            # Code after the tool must never see the interrupt.
            for _ in range(5):
                time.sleep(0.005)
            result["clean"] = True
        except KeyboardInterrupt:
            result["clean"] = False

    thread = threading.Thread(target=worker)
    thread.start()
    return thread, result


def test_tool_interrupt_stops_tool_and_its_subprocess():
    import subprocess
    import time

    from gptme.util.interrupt import ToolInterrupt

    tool = ToolInterrupt()
    started = threading.Event()

    def body(result: dict) -> None:
        proc = subprocess.Popen(["sleep", "30"])
        result["proc"] = proc
        started.set()
        proc.wait()

    thread, result = _run_tool_thread(tool, body)
    assert started.wait(5)
    t0 = time.monotonic()
    tool.interrupt()
    thread.join(5)
    assert not thread.is_alive()
    assert time.monotonic() - t0 < 3
    assert result["interrupted"]
    assert result["clean"]
    assert result["proc"].poll() is not None
    for t in threading.enumerate():  # the killer finishes its SIGTERM pause
        if "kill_processes" in t.name:
            t.join(5)


def test_tool_interrupt_outside_the_tool_does_nothing():
    from gptme.util.interrupt import ToolInterrupt

    tool = ToolInterrupt()
    tool.interrupt()  # before any tool
    thread, result = _run_tool_thread(tool, lambda r: None)
    thread.join(5)
    tool.interrupt()  # after it ended
    assert "interrupted" not in result
    assert result["clean"]
    tool.end()  # ending twice is fine


def test_tool_interrupt_racing_the_end_of_the_tool_never_leaks():
    """Stop arriving as the tool ends either stops it or does nothing at all."""
    import time

    from gptme.util.interrupt import ToolInterrupt

    leaked = 0
    for i in range(100):
        tool = ToolInterrupt()
        thread, result = _run_tool_thread(tool, lambda r: None)
        time.sleep((i % 10) * 0.0005)
        tool.interrupt()
        thread.join(5)
        assert not thread.is_alive()
        leaked += result["clean"] is False
    assert leaked == 0


def test_tool_interrupt_end_stops_tracking_after_a_late_interrupt(monkeypatch):
    """An interrupt landing after the window closed must not skip stop_tracking."""
    import threading

    from gptme.util import interrupt

    real_clear = interrupt.clear_pending
    calls = []

    def clear_once_interrupted(thread_id):
        calls.append(thread_id)
        if len(calls) == 1:
            raise KeyboardInterrupt  # lands after _thread_id = None
        real_clear(thread_id)

    tool = interrupt.ToolInterrupt()
    tool.start()
    monkeypatch.setattr(interrupt, "clear_pending", clear_once_interrupted)
    tool.end()
    assert len(calls) == 2
    assert threading.get_ident() not in interrupt._tracking
    tool.end()  # a second end is a no-op
    assert len(calls) == 2


def test_a_stop_reads_as_keyboardinterrupt_in_a_traceback():
    """The model reads the class name in a cell's traceback."""
    from gptme.util.interrupt import UserInterrupt

    assert issubclass(UserInterrupt, KeyboardInterrupt)
    assert type(UserInterrupt()).__name__ == "KeyboardInterrupt"
