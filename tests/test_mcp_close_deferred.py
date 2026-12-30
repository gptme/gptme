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
    assert client.loop.is_closed()
    assert client.stack is None


def test_close_timeout_defers_teardown_to_a_waiting_call(client: MCPClient) -> None:
    """A call queued behind the in-flight one is refused, then tears down."""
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
