"""A stdio MCP server's stderr goes to a bounded log file, never the terminal."""

import io
import logging
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from gptme.cli import cmd_mcp
from gptme.config import Config, MCPConfig, MCPServerConfig
from gptme.mcp import client as mcp_client
from gptme.mcp import imports
from gptme.mcp.client import (
    MCPClient,
    _StdioServerErrlog,
    get_stdio_server_errlog_path,
)
from gptme.tools.mcp_adapter import create_mcp_tools

SERVER = textwrap.dedent(
    """
    import sys
    from mcp.server.fastmcp import FastMCP

    import atexit
    print("[fixture-mcp] starting", file=sys.stderr, flush=True)
    atexit.register(print, "[fixture-mcp] bye", file=sys.stderr, flush=True)
    mcp = FastMCP("fixture")

    @mcp.tool()
    def ping() -> str:
        return "pong"

    mcp.run()
    """
)


@pytest.fixture
def state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    return tmp_path / "gptme" / "mcp"


def _drain(errlog: _StdioServerErrlog) -> None:
    errlog.close_writer()
    errlog._thread.join(timeout=10)
    assert not errlog._thread.is_alive()


def test_errlog_name_is_sanitized(state_dir: Path) -> None:
    path = get_stdio_server_errlog_path("../evil name")
    assert path.parent == state_dir
    assert path.name.startswith(".._evil_name-") and path.suffix == ".log"


def test_distinct_names_get_distinct_logs(state_dir: Path) -> None:
    assert get_stdio_server_errlog_path("a/b") != get_stdio_server_errlog_path("a?b")
    assert get_stdio_server_errlog_path("goldfish").name == "goldfish.log"


def test_errlog_rotates_while_running(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_client, "MCP_STDERR_LOG_MAX_BYTES", 200)
    monkeypatch.setattr(mcp_client, "_STDERR_READ_CHUNK_BYTES", 32)
    errlog = _StdioServerErrlog("chatty")
    for i in range(50):
        errlog.writer.write(f"line {i:04d} of server chatter\n")
    errlog.writer.flush()
    _drain(errlog)
    log = state_dir / "chatty.log"
    rotated = state_dir / "chatty.log.1"
    assert rotated.exists()
    # Each generation stays within one chunk of the cap.
    assert log.stat().st_size <= 200 + 32
    assert rotated.stat().st_size <= 200 + 32
    assert "line 0049" in log.read_text()


def test_newline_free_stream_is_bounded(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_client, "MCP_STDERR_LOG_MAX_BYTES", 100)
    monkeypatch.setattr(mcp_client, "_STDERR_READ_CHUNK_BYTES", 16)
    errlog = _StdioServerErrlog("progress")
    errlog.writer.write("\r50%" * 400)  # 1600 bytes, no newline
    errlog.writer.flush()
    _drain(errlog)
    for name in ("progress.log", "progress.log.1"):
        assert (state_dir / name).stat().st_size <= 100 + 16 + 80


def test_errlog_rotates_large_existing_log(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_client, "MCP_STDERR_LOG_MAX_BYTES", 200)
    state_dir.mkdir(parents=True)
    (state_dir / "big.log").write_text("x" * 300)
    errlog = _StdioServerErrlog("big")
    errlog.writer.write("new\n")
    _drain(errlog)
    fresh = (state_dir / "big.log").read_text()
    assert fresh.startswith("--- ") and fresh.endswith("started server ---\nnew\n")
    assert (state_dir / "big.log.1").read_text() == "x" * 300


@pytest.mark.timeout(60)
def test_stdio_server_stderr_goes_to_log(
    tmp_path: Path, state_dir: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    script = tmp_path / "server.py"
    script.write_text(SERVER)
    server = MCPServerConfig(name="fixture", command=sys.executable, args=[str(script)])
    config: Any = SimpleNamespace(
        mcp=SimpleNamespace(enabled=True, servers=[server]), chat=None, project=None
    )
    client = MCPClient(config)
    errlog = None
    try:
        tools, _ = client.connect("fixture")
        assert [t.name for t in tools.tools] == ["ping"]
        errlog = client._errlog
    finally:
        client.close()
    # close() waits for the pump, so the server's last words are already logged.
    assert errlog is not None
    assert not errlog._thread.is_alive()
    assert "[fixture-mcp]" not in capfd.readouterr().err
    log = (state_dir / "fixture.log").read_text()
    assert "[fixture-mcp] starting" in log
    assert "[fixture-mcp] bye" in log


def test_unwritable_log_is_drained_and_discarded(
    state_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The log directory path is a file, so the log cannot be opened.
    state_dir.parent.mkdir(parents=True)
    state_dir.write_text("not a directory", encoding="utf-8")
    errlog = _StdioServerErrlog("blocked")
    # Far more than a pipe buffer: the pump must keep draining, or the
    # writer (the server) would block.
    errlog.writer.write("x" * (256 * 1024))
    errlog.writer.flush()
    _drain(errlog)
    assert "cannot write MCP stderr log" in caplog.text


def test_failing_log_writes_still_drain(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A log that opens but cannot be written (disk full) must not stop the pump."""

    class FullDisk(io.BytesIO):
        def write(self, b: Any) -> int:
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(_StdioServerErrlog, "_open", lambda self: FullDisk())
    errlog = _StdioServerErrlog("full")
    # Far more than a pipe buffer: a dead pump would block this write forever.
    errlog.writer.write("x" * (256 * 1024))
    errlog.writer.flush()
    _drain(errlog)


@pytest.mark.timeout(15)
@pytest.mark.parametrize("close_at", ["stale", "size", "eof"])
def test_log_close_failure_keeps_draining(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch, close_at: str
) -> None:
    """A failed flush during close must not leave the pump using a closed file."""
    header_written = threading.Event()
    state_dir.mkdir(parents=True)
    log = state_dir / "close-error.log"

    class CloseError(io.BufferedWriter):
        def flush(self) -> None:
            super().flush()
            header_written.set()

        def close(self) -> None:
            super().close()
            raise OSError(28, "No space left on device")

    first_log = CloseError(io.FileIO(log, "ab"))
    real_open = _StdioServerErrlog._open
    opens = 0

    def open_log(self: _StdioServerErrlog) -> Any:
        nonlocal opens
        opens += 1
        return first_log if opens == 1 else real_open(self)

    monkeypatch.setattr(_StdioServerErrlog, "_open", open_log)
    monkeypatch.setattr(mcp_client, "_STDERR_READ_CHUNK_BYTES", 32)
    if close_at == "size":
        monkeypatch.setattr(mcp_client, "MCP_STDERR_LOG_MAX_BYTES", 200)
    errlog = _StdioServerErrlog("close-error")
    try:
        assert header_written.wait(timeout=5)
        if close_at == "stale":
            log.replace(state_dir / "close-error.log.1")
        if close_at != "eof":
            # Actual pipe input, well beyond its capacity: a stopped pump
            # produces BrokenPipeError or blocks the server's next write.
            errlog.writer.write("x" * (256 * 1024) + "last diagnostic\n")
            errlog.writer.flush()
    finally:
        _drain(errlog)
    assert first_log.closed
    assert errlog._reader.closed
    if close_at != "eof":
        assert "last diagnostic" in log.read_text()


def test_follows_log_rotated_by_another_session(state_dir: Path) -> None:
    """Two sessions share a server's log; one rotating it must not hide the other's output."""
    errlog = _StdioServerErrlog("shared")
    errlog.writer.write("before\n")
    errlog.writer.flush()
    log = state_dir / "shared.log"
    deadline = time.monotonic() + 10
    while "before" not in (log.read_text() if log.exists() else ""):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    # Another session rotates twice: our open file is now unlinked.
    log.replace(state_dir / "shared.log.1")
    log.write_text("other session\n")
    log.replace(state_dir / "shared.log.1")
    errlog.writer.write("after\n")
    _drain(errlog)
    assert "after" in log.read_text()


def test_concurrent_rotation_race_keeps_logging(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another session renaming the oversized log first must not stop ours."""
    monkeypatch.setattr(mcp_client, "MCP_STDERR_LOG_MAX_BYTES", 200)
    state_dir.mkdir(parents=True)
    log = state_dir / "race.log"
    log.write_text("x" * 300)
    real_replace = Path.replace

    def raced_replace(self: Path, target: Any) -> Path:
        real_replace(self, target)  # the other session wins the rename
        raise FileNotFoundError(self)

    monkeypatch.setattr(Path, "replace", raced_replace)
    errlog = _StdioServerErrlog("race")
    errlog.writer.write("ours\n")
    _drain(errlog)
    assert "ours" in log.read_text()
    assert (state_dir / "race.log.1").read_text() == "x" * 300


def test_log_reopened_after_transient_failure(
    state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_client, "_STDERR_REOPEN_INTERVAL_S", 0.0)
    real_open = _StdioServerErrlog._open
    calls = [0]

    def flaky_open(self: _StdioServerErrlog) -> Any:
        calls[0] += 1
        if calls[0] == 1:
            self._last_open_attempt = time.monotonic()
            return None  # first attempt fails
        return real_open(self)

    monkeypatch.setattr(_StdioServerErrlog, "_open", flaky_open)
    errlog = _StdioServerErrlog("flaky")
    errlog.writer.write("lost\n")
    errlog.writer.flush()
    time.sleep(0.2)
    errlog.writer.write("recovered\n")
    _drain(errlog)
    assert "recovered" in (state_dir / "flaky.log").read_text()


@pytest.fixture
def crashing_server(
    tmp_path: Path, state_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Config:
    """A server that dies at startup, as one with a missing dependency does."""
    script = tmp_path / "crash.py"
    script.write_text(
        "import sys\n"
        "print('starting', '\\x1b[2J', file=sys.stderr)\n"
        "raise AttributeError('no attribute list_resources')\n"
    )
    server = MCPServerConfig(name="crash", command=sys.executable, args=[str(script)])
    config = Config()
    monkeypatch.setattr(
        Config, "mcp", MCPConfig(enabled=True, auto_start=True, servers=[server])
    )
    monkeypatch.setattr(cmd_mcp, "_confirm_project_connection", lambda *_: True)
    return config


@pytest.mark.timeout(60)
@pytest.mark.parametrize("command", [["list"], ["test", "crash"], ["info", "crash"]])
def test_commands_say_why_a_server_did_not_start(
    crashing_server: Config, state_dir: Path, command: list[str]
) -> None:
    result = CliRunner().invoke(cmd_mcp.mcp, command)
    assert "Connection failed" in result.output
    assert "AttributeError: no attribute list_resources" in result.output
    assert "crash.log" in result.output.replace("\n", "")
    assert "\x1b" not in result.output


@pytest.mark.timeout(60)
def test_no_log_is_named_when_it_could_not_be_written(
    crashing_server: Config, state_dir: Path
) -> None:
    state_dir.parent.mkdir(parents=True, exist_ok=True)
    state_dir.write_text("a file where the directory should be", encoding="utf-8")
    result = CliRunner().invoke(cmd_mcp.mcp, ["test", "crash"])
    assert "AttributeError: no attribute list_resources" in result.output
    assert "Full log" not in result.output


@pytest.mark.timeout(60)
def test_startup_names_the_command_instead_of_a_traceback(
    crashing_server: Config, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="gptme"):
        assert create_mcp_tools(crashing_server) == []
    (record,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert "gptme-util mcp test crash" in record.getMessage()
    assert not record.exc_info


@pytest.mark.timeout(60)
def test_startup_keeps_the_traceback_where_the_command_cannot_help(
    crashing_server: Config, caplog: pytest.LogCaptureFixture
) -> None:
    """`mcp test` does not know a server that a protocol host supplied."""
    servers = crashing_server.mcp.servers
    with caplog.at_level(logging.DEBUG, logger="gptme.tools.mcp_adapter"):
        assert create_mcp_tools(crashing_server, servers=servers, clients={}) == []
    # the only record with a traceback, also when debug messages are shown
    (record,) = [r for r in caplog.records if r.exc_info]
    assert record.levelno == logging.ERROR
    assert "gptme-util mcp test" not in record.getMessage()


def test_startup_keeps_the_traceback_when_the_server_did_connect(
    crashing_server: Config,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mcp test` would report success: the failure came after connecting."""
    monkeypatch.setattr(MCPClient, "connect", lambda *_: (None, None))

    def broken(*args: Any) -> None:
        raise KeyError("odd schema")

    monkeypatch.setattr("gptme.tools.mcp_adapter._build_tool_specs_for_server", broken)
    with caplog.at_level(logging.DEBUG, logger="gptme.tools.mcp_adapter"):
        assert create_mcp_tools(crashing_server) == []
    (record,) = [r for r in caplog.records if r.exc_info]
    assert record.levelno == logging.ERROR
    assert "Failed to load the tools of MCP server crash" in record.getMessage()
    assert "gptme-util mcp test" not in record.getMessage()


def test_output_is_logged_by_the_time_it_is_shown(state_dir: Path) -> None:
    """A child of the server can keep the pipe open, so the pump never ends."""
    errlog = _StdioServerErrlog("open")
    errlog.writer.write("the reason\n")
    errlog.writer.flush()
    deadline = time.monotonic() + 10
    while not errlog.tail() and time.monotonic() < deadline:
        time.sleep(0.001)
    assert errlog._thread.is_alive()
    assert errlog.tail() == "the reason\n"
    assert errlog.logged
    assert "the reason" in errlog.path.read_text()
    _drain(errlog)


@pytest.mark.timeout(60)
def test_output_of_an_earlier_start_is_forgotten(crashing_server: Config) -> None:
    client = MCPClient(crashing_server)
    with pytest.raises(Exception, match="."):
        client.connect("crash")
    assert "AttributeError" in client.failed_server_output
    with pytest.raises(ValueError, match="No MCP server config"):
        client.connect("other")
    assert client.failed_server_output == ""
    client.close()


def test_tail_starts_with_a_whole_line(state_dir: Path) -> None:
    errlog = _StdioServerErrlog("noisy")
    for i in range(5000):
        errlog.writer.write(f"line {i}\n")
    _drain(errlog)
    first, *rest = errlog.tail().splitlines()
    assert first == "…"
    assert rest == [f"line {i}" for i in range(5000 - len(rest), 5000)]


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("secret", "output"),
    [
        # the kept output begins in the middle of the secret
        ("s3cr3t-" * 40, "{secret}" + "x" * (8 * 1024 - 100)),
        ("s3cr3t-" * 40, "{secret}" + "x" * (8 * 1024 - 100) + "\nbye"),
        # the kept output begins between two lines of the secret
        (
            "\n".join(f"s3cr3t-line-{i:02}" for i in range(28)),
            "x" * 100 + "\n{secret}\n" + ("y" * 99 + "\n") * 78 + "bye",
        ),
        # the same, and the end of the secret is among the lines shown
        (
            "\n".join(f"s3cr3t-{i:03}-" + "z" * 53 for i in range(200)),
            "{secret}\nbye",
        ),
        # more lines than are shown
        ("\n".join(f"s3cr3t-{i}" for i in range(20)), "{secret}\nbye"),
    ],
    ids=[
        "one-long-line",
        "long-line-then-more",
        "cut-between-lines",
        "cut-and-shown",
        "many-lines",
    ],
)
def test_no_part_of_a_secret_is_shown(
    tmp_path: Path,
    state_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    secret: str,
    output: str,
) -> None:
    script = tmp_path / "crash.py"
    script.write_text(
        "import os, sys\n"
        f"sys.exit({output!r}.replace('{{secret}}', os.environ['API_TOKEN']))\n"
    )
    server = MCPServerConfig(
        name="crash",
        command=sys.executable,
        args=[str(script)],
        env={"API_TOKEN": secret},
    )
    monkeypatch.setattr(Config, "mcp", MCPConfig(enabled=True, servers=[server]))
    monkeypatch.setattr(cmd_mcp, "_confirm_project_connection", lambda *_: True)
    monkeypatch.setitem(imports._scrub_registry, "crash", [server])
    result = CliRunner().invoke(cmd_mcp.mcp, ["test", "crash"])
    assert "Connection failed" in result.output
    assert "s3cr3t" not in result.output
    assert "crash.log" in result.output.replace("\n", "")
