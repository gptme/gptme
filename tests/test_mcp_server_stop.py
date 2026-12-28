"""gptme-mcp-server: cancelled calls, a client that disappears, wrong options."""

import asyncio
import json
import subprocess
import sys
import threading
import time

import pytest

pytest.importorskip("mcp")

import mcp.types as types

from gptme.mcp.server import GptmeMCPServer
from gptme.message import Message
from gptme.tools.base import Parameter, ToolSpec


def _server(execute) -> tuple:
    server = GptmeMCPServer(tool_names=["shell"])
    server._get_or_create_shell_session = lambda: None  # type: ignore[assignment,return-value,method-assign]
    server._loaded_tools = [
        ToolSpec(
            name="shell",
            desc="Shell.",
            execute=execute,
            parameters=[Parameter(name="command", type="string", required=True)],
        )
    ]
    handler = server._server.request_handlers[types.CallToolRequest]

    def call(command: str):
        params = types.CallToolRequestParams(
            name="shell", arguments={"command": command}
        )
        return handler(types.CallToolRequest(method="tools/call", params=params))

    return server, call


def test_cancelled_call_stops_before_the_next_starts() -> None:
    events: list[str] = []
    started = threading.Event()

    def execute(code, args, kwargs):
        name = kwargs["command"]
        events.append(f"{name} starts")
        try:
            if name == "long":
                started.set()
                for _ in range(100):
                    time.sleep(0.05)
        finally:
            events.append(f"{name} ends")
        yield Message("system", f"{name} result")

    _, call = _server(execute)

    async def scenario():
        task = asyncio.create_task(call("long"))
        await asyncio.to_thread(started.wait, 5)
        begin = time.monotonic()
        task.cancel()
        result = await call("next")
        with pytest.raises(asyncio.CancelledError):
            await task
        return time.monotonic() - begin, result

    elapsed, result = asyncio.run(scenario())
    assert events == ["long starts", "long ends", "next starts", "next ends"]
    assert result.root.content[0].text == "next result"
    assert elapsed < 3


def test_tool_that_does_not_stop_is_not_started_again(monkeypatch) -> None:
    """A call blocked outside Python can't be interrupted: don't overlap it."""
    monkeypatch.setattr("gptme.mcp.server._STOP_TIMEOUT_S", 0.2)
    events: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def execute(code, args, kwargs):
        name = kwargs["command"]
        events.append(f"{name} starts")
        if name == "stuck":
            started.set()
            release.wait(10)
        yield Message("system", f"{name} result")

    _, call = _server(execute)

    async def scenario():
        task = asyncio.create_task(call("stuck"))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        refused = await call("too-early")
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        for _ in range(100):
            result = await call("later")
            if not result.root.isError:
                break
            await asyncio.sleep(0.02)
        return refused, result

    refused, result = asyncio.run(scenario())
    assert refused.root.isError
    assert "still running" in refused.root.content[0].text
    assert "too-early starts" not in events
    assert result.root.content[0].text == "later result"


def test_call_cancelled_while_it_starts_leaves_no_tracker(monkeypatch) -> None:
    from gptme.mcp import server
    from gptme.util import interrupt

    call = server._InterruptibleCall()

    def start_tracking():
        processes = interrupt.start_tracking()
        call.interrupt()
        return processes

    monkeypatch.setattr(server, "start_tracking", start_tracking)
    assert call.run(lambda: "ran") == ""
    assert threading.get_ident() not in interrupt._tracking


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_command_ends_when_the_client_disappears(tmp_path) -> None:
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from gptme.cli.cmd_mcp_serve import main; main()",
            "--tools",
            "shell",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=tmp_path,
        text=True,
    )
    assert process.stdin and process.stdout
    ticks = tmp_path / "ticks"
    try:

        def send(**message) -> None:
            assert process.stdin
            process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            process.stdin.flush()

        client = {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        }
        send(id=1, method="initialize", params=client)
        process.stdout.readline()
        send(method="notifications/initialized")
        loop = "for i in $(seq 1 100); do echo $i >> ticks; sleep 0.2; done"
        arguments = {"command": loop}
        send(
            id=2, method="tools/call", params={"name": "shell", "arguments": arguments}
        )
        deadline = time.monotonic() + 20
        while not ticks.exists():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        process.stdin.close()
        process.wait(timeout=15)
        count = len(ticks.read_text().split())
        time.sleep(1)
        assert len(ticks.read_text().split()) == count
    finally:
        process.kill()
        process.stdout.close()


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (["--workspace", "/no/such/folder"], "/no/such/folder does not exist"),
        (["--tools", "shel"], "Tool 'shel' not found"),
    ],
)
@pytest.mark.parametrize(
    "command", ["cmd_mcp_serve import main", "cmd_mcp import mcp_serve as main"]
)
def test_wrong_option_is_one_error_line(command, option, message) -> None:
    # In a process of its own: starting the server redirects stdout and registers
    # hooks, which would stay behind for the tests that follow.
    result = subprocess.run(
        [sys.executable, "-c", f"from gptme.cli.{command}; main()", *option],
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_closed_shell_is_replaced() -> None:
    """An interrupt closes a shell whose command does not stop."""
    server = GptmeMCPServer(tool_names=["shell"])
    first = server._get_or_create_shell_session()
    assert server._get_or_create_shell_session() is first
    first.close()
    second = server._get_or_create_shell_session()
    try:
        assert second.run("echo works", output=False)[1].strip() == "works"
    finally:
        second.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_interrupt_ends_a_loop(tmp_path) -> None:
    """Before Python 3.13 an interrupt inside Thread.join() marks the running
    thread as finished: the shell tool returned and the loop went on."""
    from gptme.tools.shell import ShellSession, _shell_var, execute_shell_impl
    from gptme.util.interrupt import raise_in_thread

    shell = ShellSession(cwd=str(tmp_path))
    ticks = tmp_path / "ticks"
    ticks.touch()
    interrupted = threading.Event()

    def run() -> None:
        _shell_var.set(shell)
        command = "for i in $(seq 1 60); do echo $i >> ticks; sleep 0.2; done"
        try:
            list(execute_shell_impl(command, None))
        except KeyboardInterrupt:
            interrupted.set()

    thread = threading.Thread(target=run, daemon=True)
    try:
        thread.start()
        deadline = time.monotonic() + 10
        while not ticks.read_text():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert thread.ident
        raise_in_thread(thread.ident, KeyboardInterrupt)
        assert interrupted.wait(10)
        count = len(ticks.read_text().split())
        time.sleep(1)
        assert len(ticks.read_text().split()) == count
    finally:
        shell.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_call_after_a_long_command_answers_at_once(tmp_path, monkeypatch) -> None:
    """A command past the foreground timeout goes to the background with its
    shell; the next call must not wait behind it, and its result still arrives."""
    from gptme.tools import shell
    from gptme.tools.shell import reset_background_jobs

    monkeypatch.setenv("GPTME_SHELL_FOREGROUND_TIMEOUT", "1")
    started_in: list[str] = []

    class RecordingShell(shell.ShellSession):
        def __init__(self, cwd=None, *args, **kwargs) -> None:
            started_in.append(str(cwd))
            super().__init__(cwd, *args, **kwargs)

    monkeypatch.setattr(shell, "ShellSession", RecordingShell)
    (tmp_path / "sub").mkdir()
    server = GptmeMCPServer(tool_names=["shell"], workspace=str(tmp_path))
    server._init_tools()
    handler = server._server.request_handlers[types.CallToolRequest]

    async def call(command: str) -> str:
        params = types.CallToolRequestParams(
            name="shell", arguments={"command": command}
        )
        result = await handler(
            types.CallToolRequest(method="tools/call", params=params)
        )
        return result.root.content[0].text  # type: ignore[union-attr]

    async def scenario() -> None:
        await call("cd sub && export MARK=kept")
        promoted = await call("sleep 4; echo long-done")
        assert "Promoted to background" in promoted
        assert "first call to a gptme tool after the job" in promoted

        following = await call('echo "$MARK in $(basename "$PWD")"')
        assert "kept in sub" in following
        # A sandbox is pinned to the folder a shell starts in.
        assert started_in == [str(tmp_path)] * 2
        assert "Promoted" not in following

        deadline = time.monotonic() + 20
        later = ""
        while "long-done" not in later and time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            later = await call("true")
        assert "Background shell job #1 finished (exit code 0)" in later
        assert "long-done" in later
        assert "finished" not in await call("true")

    try:
        asyncio.run(scenario())
    finally:
        reset_background_jobs()
        if server._shell_session:
            server._shell_session.close()
