"""Run gptme as an ACP agent.

This is the entry point for running gptme as an ACP-compatible agent.
It can be invoked as:

    python -m gptme.acp

Or via the CLI:

    gptme-acp

After ``capture_stdio_transport()``, fd 1 is redirected to stderr via
``os.dup2(2, 1)``.  The only way to write to the real stdout is through
the file objects returned by that function.  This is intentional —
JSON-RPC owns stdout.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from typing import IO, Any, cast

from gptme.util.install import get_extras_install_command
from gptme.util.stdio import capture_stdio_transport

logger = logging.getLogger(__name__)

# Separate logger for raw protocol messages — allows independent filtering
# (e.g. GPTME_ACP_LOG_PROTOCOL=1 without setting GPTME_LOG_LEVEL=DEBUG).
protocol_logger = logging.getLogger("gptme.acp.protocol")


class _WritePipeProtocol(asyncio.BaseProtocol):
    """Protocol for write pipes that supports ``StreamWriter.drain()``.

    ``asyncio.BaseProtocol`` lacks ``_drain_helper()``, so using it directly
    with ``StreamWriter`` causes ``AttributeError`` when backpressure triggers
    ``drain()``.  This implementation handles pause/resume writing and exposes
    the ``_drain_helper()`` coroutine that ``StreamWriter`` expects.

    Adapted from the agent-client-protocol library's own ``_WritePipeProtocol``.
    """

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._paused = False
        self._drain_waiter: asyncio.Future[None] | None = None
        self._connection_lost = False

    def pause_writing(self) -> None:
        self._paused = True
        if self._drain_waiter is None:
            self._drain_waiter = self._loop.create_future()

    def resume_writing(self) -> None:
        self._paused = False
        if self._drain_waiter is not None and not self._drain_waiter.done():
            self._drain_waiter.set_result(None)
        self._drain_waiter = None

    def connection_lost(self, exc: Exception | None) -> None:
        self._connection_lost = True
        if self._drain_waiter is not None and not self._drain_waiter.done():
            if exc is None:
                self._drain_waiter.set_result(None)
            else:
                self._drain_waiter.set_exception(exc)

    async def _drain_helper(self) -> None:
        if self._connection_lost:
            raise ConnectionResetError("Connection lost")
        if self._paused and self._drain_waiter is not None:
            await self._drain_waiter


def _truncate(value: Any, max_len: int = 200) -> str:
    """Truncate a value for logging, keeping it readable."""
    s = json.dumps(value, default=str) if not isinstance(value, str) else value
    if len(s) > max_len:
        return s[:max_len] + f"... ({len(s)} chars)"
    return s


def _make_protocol_observer() -> Any:
    """Create a stream observer that logs every JSON-RPC message.

    Returns a callable compatible with ``acp.connection.StreamObserver``.
    Messages are logged to the ``gptme.acp.protocol`` logger at DEBUG level,
    showing direction (-->/<!--), method, id, and truncated params/result.

    Enable with ``GPTME_ACP_LOG_PROTOCOL=1`` or ``GPTME_LOG_LEVEL=DEBUG``.

    Example output::

        --> initialize (id=0) params={"protocolVersion":1}
        <-- initialize (id=0) result={"protocolVersion":1,"serverInfo":...}
        --> session/new (id=1) params={"cwd":"/home/user/project","mcpServers":[]}
        <-- session/new (id=1) result={"sessionId":"abc123..."}
        --> session/prompt (id=2) params={"sessionId":"abc123...","prompt":[...]}
        <-- notification session/update params={"sessionId":"abc123...","update":...}
    """

    def observer(event: Any) -> None:
        direction = event.direction.value  # "incoming" or "outgoing"
        msg = event.message

        arrow = "-->" if direction == "incoming" else "<--"
        method = msg.get("method", "")
        msg_id = msg.get("id")
        params = msg.get("params")
        result = msg.get("result")
        error = msg.get("error")

        parts = [arrow]

        if method:
            # Request or notification
            if msg_id is not None:
                parts.append(f"{method} (id={msg_id})")
            else:
                parts.append(f"notification {method}")
            if params is not None:
                parts.append(f"params={_truncate(params)}")
        elif msg_id is not None:
            # Response
            parts.append(f"response (id={msg_id})")
            if result is not None:
                parts.append(f"result={_truncate(result)}")
            if error is not None:
                parts.append(f"error={_truncate(error)}")
        else:
            # Unknown message shape
            parts.append(f"raw={_truncate(msg)}")

        protocol_logger.debug(" ".join(parts))

    return observer


async def _run_acp(real_stdin: IO[bytes], real_stdout: IO[bytes]) -> None:
    """Run the ACP agent using the captured stdio fds for JSON-RPC.

    All gptme imports happen here — after fd redirect is in place —
    so config loading, console init, etc. all write to stderr safely.
    """
    loop = asyncio.get_running_loop()

    # Create asyncio streams from the real fds
    reader = asyncio.StreamReader()
    reader_protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: reader_protocol, real_stdin)

    write_protocol = _WritePipeProtocol()
    write_transport, _ = await loop.connect_write_pipe(
        lambda: write_protocol, real_stdout
    )
    writer = asyncio.StreamWriter(write_transport, write_protocol, reader, loop)

    # NOW safe to import gptme (triggers config loading, console.log, etc.)
    from acp import run_agent

    from .agent import GptmeAgent

    # Build connection kwargs — optionally include a protocol observer
    # for debugging ACP message flow.
    # Enable with GPTME_ACP_LOG_PROTOCOL=1 or GPTME_LOG_LEVEL=DEBUG.
    connection_kwargs: dict[str, Any] = {}
    if protocol_logger.isEnabledFor(logging.DEBUG):
        connection_kwargs["observers"] = [_make_protocol_observer()]
        logger.info(
            "ACP protocol logging enabled"
            " — all JSON-RPC messages will be logged to stderr"
        )

    # run_agent params use client perspective:
    #   input_stream = writer (agent writes to client's input)
    #   output_stream = reader (agent reads from client's output)
    agent = GptmeAgent()
    try:
        await run_agent(
            cast(Any, agent),
            input_stream=writer,
            output_stream=reader,
            **connection_kwargs,
        )
    finally:
        await agent.shutdown()


_USAGE = """usage: gptme-acp [-h] [--version]

Run gptme as an Agent Client Protocol (ACP) agent. JSON-RPC is spoken over
stdin/stdout, so this is normally launched by an editor, not typed by hand.

options:
  -h, --help  show this help message and exit
  --version   print the gptme version and exit

environment:
  GPTME_LOG_LEVEL          log level on stderr (default INFO)
  GPTME_ACP_LOG_PROTOCOL   1/true/yes to log raw protocol messages
"""


def _write_info(text: str) -> None:
    """Fall back to stderr when a launcher starts Python with stdout closed."""
    stream = sys.stdout if sys.stdout is not None else sys.stderr
    if stream is not None:
        stream.write(text)


def _handle_info_flags(argv: list[str]) -> int | None:
    """Handle informational flags before stdio capture redirects stdout.

    Other arguments remain ignored for compatibility with existing launchers.
    Return None to start the agent, or an exit code for informational output.
    """
    if any(arg in ("-h", "--help") for arg in argv):
        _write_info(_USAGE)
        return 0
    if "--version" in argv:
        import importlib.metadata

        try:
            version = importlib.metadata.version("gptme")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        _write_info(f"gptme-acp (gptme {version})\n")
        return 0
    return None


def main() -> int:
    """Run the gptme ACP agent."""
    exit_code = _handle_info_flags(sys.argv[1:])
    if exit_code is not None:
        return exit_code

    # === FIRST on the server path: capture fds before further gptme imports ===
    real_stdin, real_stdout = capture_stdio_transport()

    # Logging goes to stderr (fd 2, untouched).
    # Respect GPTME_LOG_LEVEL env var for debugging ACP protocol issues.
    log_level = os.environ.get("GPTME_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr,
    )

    # GPTME_ACP_LOG_PROTOCOL=1 enables protocol-level message logging
    # independently of the global log level. This is useful for debugging
    # ACP communication without drowning in other DEBUG messages.
    if os.environ.get("GPTME_ACP_LOG_PROTOCOL", "").strip() in (
        "1",
        "true",
        "yes",
    ):
        protocol_logger.setLevel(logging.DEBUG)
        # Ensure the protocol logger has a handler if root level is higher
        if not protocol_logger.handlers and logging.root.level > logging.DEBUG:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                )
            )
            protocol_logger.addHandler(handler)

    try:
        import acp  # noqa: F401
    except ImportError:
        logger.error(
            "agent-client-protocol package not installed.\n"
            "Install with: " + get_extras_install_command("acp")
        )
        return 1

    import importlib.metadata

    try:
        _version = importlib.metadata.version("gptme")
    except importlib.metadata.PackageNotFoundError:
        _version = "unknown"
    logger.info("Starting gptme ACP agent (v%s)...", _version)

    try:
        asyncio.run(_run_acp(real_stdin, real_stdout))
        return 0
    except KeyboardInterrupt:
        logger.info("Agent stopped by user")
        return 0
    except Exception as e:
        logger.exception("Agent error: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
