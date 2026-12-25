"""Closing a client finishes the cleanup tasks still on its event loop."""

import asyncio
import gc
import logging
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack

import pytest

from gptme.config import Config
from gptme.mcp import client as mcp_client
from gptme.mcp.client import MCPClient


@pytest.fixture
def client() -> MCPClient:
    client = MCPClient(Config())
    client.stack = AsyncExitStack()  # as after connect()
    return client


@pytest.mark.parametrize("task_exists", [False, True])
def test_close_finishes_the_cleanup_of_a_dropped_stream(
    client: MCPClient,
    task_exists: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cleaned_up = []

    async def stream() -> AsyncIterator[int]:
        try:
            yield 1
        finally:
            await asyncio.sleep(0.01)
            cleaned_up.append(True)

    async def read_one() -> None:
        async for _ in stream():
            break
        if task_exists:
            await asyncio.sleep(0)

    client.loop.run_until_complete(read_one())
    client.close()
    gc.collect()
    assert cleaned_up == [True]
    assert client.loop.is_closed()
    assert "Task was destroyed" not in caplog.text


def test_close_finishes_the_cleanup_of_nested_streams(
    client: MCPClient, caplog: pytest.LogCaptureFixture
) -> None:
    """As in httpx: the inner stream is only dropped once the outer one is done."""
    cleaned_up = []

    async def stream(depth: int) -> AsyncIterator[int]:
        inner = stream(depth - 1) if depth else None  # held until this one is done
        try:
            if inner:
                async for item in inner:
                    yield item
            else:
                yield 1
        finally:
            await asyncio.sleep(0.01)
            cleaned_up.append(depth)

    async def read_one() -> None:
        async for _ in stream(3):
            break

    client.loop.run_until_complete(read_one())
    client.close()
    gc.collect()
    assert cleaned_up == [3, 2, 1, 0]
    assert "Task was destroyed" not in caplog.text


def test_close_does_not_wait_forever_for_a_stuck_task(
    client: MCPClient, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_client, "_SETTLE_TIMEOUT_S", 0.05)

    async def fail_when_cancelled() -> None:
        try:
            await asyncio.sleep(60)
        finally:
            raise RuntimeError("cleanup failed")

    async def leave_running() -> None:
        client.loop.create_task(fail_when_cancelled())
        await asyncio.sleep(0)

    client.loop.run_until_complete(leave_running())
    start = time.monotonic()
    client.close()
    gc.collect()
    assert time.monotonic() - start < 5
    assert client.loop.is_closed()
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
