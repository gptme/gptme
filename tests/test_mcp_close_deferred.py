"""close() that times out waiting for an in-flight call still tears down later."""

import asyncio
import threading
from contextlib import AsyncExitStack

import pytest

from gptme.config import Config
from gptme.mcp import client as mcp_client
from gptme.mcp.client import MCPClient


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> MCPClient:
    monkeypatch.setattr(mcp_client, "MCP_CLOSE_TIMEOUT_S", 0.05)
    client = MCPClient(Config())
    client.stack = AsyncExitStack()  # as after connect()
    return client


def _slow_to_unwind(started: threading.Event, release: threading.Event):  # -> Coroutine
    """A call that takes until ``release`` is set to finish after being cancelled."""

    async def call() -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            # Cancelled by close(), but the server is slow to let go.
            while not release.is_set():
                await asyncio.sleep(0.01)

    return call()


def test_close_timeout_defers_teardown_to_the_inflight_call(client: MCPClient) -> None:
    started, release = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def call() -> None:
        try:
            client._run_async(_slow_to_unwind(started, release))
        except BaseException as e:  # the call is cancelled by close()
            errors.append(e)

    t = threading.Thread(target=call)
    t.start()
    assert started.wait(5)

    client.close()  # times out: the call is still unwinding
    assert not client.loop.is_closed()
    assert client.stack is not None

    release.set()
    t.join(5)
    assert not t.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)  # the cancel surfaces to the caller
    assert client.loop.is_closed()
    assert client.stack is None


def test_deferred_teardown_copes_with_pending_tasks_on_the_loop(
    client: MCPClient,
) -> None:
    """The releasing operation thread may re-enter a stopped loop that still has
    tasks on it; the deferred teardown must still close the loop and stack."""
    started, release = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    async def call() -> None:
        asyncio.ensure_future(asyncio.sleep(0.3))  # a task the cancel leaves behind
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            while not release.is_set():
                await asyncio.sleep(0.01)

    def run() -> None:
        try:
            client._run_async(call())
        except BaseException as e:
            errors.append(e)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert started.wait(5)
        client.close()  # times out; the operation thread finishes the teardown
        assert not client.loop.is_closed()
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)  # the cancel surfaces to the caller
    assert client.loop.is_closed()
    assert client.stack is None
    assert not client._teardown_deferred.is_set()


def test_second_call_is_refused_after_close(client: MCPClient) -> None:
    """A second caller racing with close() is refused, not a teardown-path test."""
    started, release = threading.Event(), threading.Event()
    results: list[BaseException | None] = []

    def first() -> None:
        try:
            client._run_async(_slow_to_unwind(started, release))
        except BaseException:
            pass

    async def queued() -> None:  # pragma: no cover - refused before it runs
        pass

    def second() -> None:
        coro = queued()
        try:
            client._run_async(coro)
            results.append(None)
        except BaseException as e:
            results.append(e)

    t1 = threading.Thread(target=first)
    t1.start()
    assert started.wait(5)
    t2 = threading.Thread(target=second)
    t2.start()

    client.close()
    assert not client.loop.is_closed()

    release.set()
    t1.join(5)
    t2.join(5)
    assert not t1.is_alive() and not t2.is_alive()
    assert len(results) == 1 and isinstance(results[0], mcp_client.MCPNotConnectedError)
    assert client.loop.is_closed()


def test_close_without_inflight_call_still_closes_immediately(
    client: MCPClient,
) -> None:
    client.close()
    assert client.loop.is_closed()
    assert not client._teardown_deferred.is_set()


def test_teardown_handoff_is_not_armed_while_close_is_still_waiting(
    client: MCPClient,
) -> None:
    """A close() that can still get the lock must do the teardown itself.

    Otherwise the operation thread runs it first, so close() logs a deferral
    warning and returns before the cleanup it is supposedly waiting for, and
    cleanup errors stop reaching its caller.
    """
    probe = _ProbeLock(client)
    client._op_lock = probe  # type: ignore[assignment]

    client.close()

    assert probe.armed_at_wait is False
    assert client.loop.is_closed()


def test_close_reclaims_teardown_when_the_wait_times_out(
    client: MCPClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """close() whose wait timed out still tears down itself if the lock is free.

    That is the release that lands just after the deadline; the lock is free at
    the retry, and no operation thread is left to race it.
    """

    async def interrupted_cleanup() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(client, "_close_connection", interrupted_cleanup)
    client._op_lock = _LateReleaseLock()  # type: ignore[assignment]

    # Deferring instead would swallow this and leave the caller thinking the
    # close succeeded.
    with pytest.raises(KeyboardInterrupt):
        client.close()
    assert client.loop.is_closed()
    assert client.stack is None
    assert not client._teardown_deferred.is_set()


class _ProbeLock:
    """Records whether the handoff is armed at the moment close() waits."""

    def __init__(self, client: MCPClient) -> None:
        self._lock = threading.Lock()
        self._client = client
        self.armed_at_wait: bool | None = None

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if blocking and timeout != -1 and self.armed_at_wait is None:
            self.armed_at_wait = self._client._teardown_deferred.is_set()
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


class _LateReleaseLock:
    """Reports a timeout once, as when the release lands just after it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reported = False

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if blocking and not self._reported:
            self._reported = True
            return False
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()


def test_close_timeout_after_the_final_check_still_tears_down(
    client: MCPClient,
) -> None:
    """close() starts after the operation's final check but before lock release."""
    at_exit, release = threading.Event(), threading.Event()
    lock = threading.Lock()

    class PausedExitLock:
        def __enter__(self) -> None:
            lock.acquire()

        def __exit__(self, *_: object) -> None:
            at_exit.set()
            try:
                assert release.wait(5)
            finally:
                lock.release()

        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            return lock.acquire(blocking, timeout)

        def release(self) -> None:
            lock.release()

    client._op_lock = PausedExitLock()  # type: ignore[assignment]
    errors: list[BaseException] = []

    def call() -> None:
        try:
            client._run_async(asyncio.sleep(0))
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=call)
    thread.start()
    try:
        assert at_exit.wait(5)
        client.close()
        assert not client.loop.is_closed()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert not errors
    closed = client.loop.is_closed()
    if not closed:
        client.close()  # do not leak the loop when the regression fails
    assert closed


@pytest.mark.parametrize("stage", ["_close_connection", "_settle_loop"])
def test_deferred_teardown_interrupt_preserves_the_operation_result(
    client: MCPClient, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    reached = threading.Event()

    async def interrupted_cleanup() -> None:
        reached.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(client, stage, interrupted_cleanup)

    async def operation() -> int:
        # A callback closes its own client: close() must defer until this returns.
        client.close()
        return 42

    try:
        result = client._run_async(operation())
    except KeyboardInterrupt:
        pytest.fail("deferred cleanup let a raw KeyboardInterrupt escape")
    assert result == 42
    assert reached.is_set(), f"{stage} never ran, so nothing was interrupted"
    assert client.loop.is_closed()
    assert client.stack is None


def test_direct_close_still_propagates_keyboard_interrupt(
    client: MCPClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def interrupted_cleanup() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(client, "_close_connection", interrupted_cleanup)
    with pytest.raises(KeyboardInterrupt):
        client.close()
    assert client.loop.is_closed()


@pytest.mark.parametrize("stage", ["oauth", "errlog"])
def test_deferred_cleanup_error_does_not_skip_loop_close(
    client: MCPClient, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    def failed_cleanup(*_args: object, **_kwargs: object) -> None:
        raise OSError("cleanup failed")

    if stage == "oauth":
        monkeypatch.setattr(mcp_client, "close_oauth_provider", failed_cleanup)
    else:
        monkeypatch.setattr(client, "_close_errlog", failed_cleanup)

    async def operation() -> int:
        client.close()
        return 42

    try:
        assert client._run_async(operation()) == 42
        assert client.loop.is_closed()
    finally:
        if not client.loop.is_closed():
            client.loop.close()
