"""ACP Client implementation for gptme.

This module allows gptme to act as an ACP **client**, spawning other
ACP-compatible agents (including gptme itself via ``gptme-acp``) as
isolated subprocesses.

Primary use-cases
-----------------
1. **Server-side session isolation** – the gptme HTTP server can spawn one
   ``gptme-acp`` process per session so that each session has its own working
   directory and process state.  This avoids the process-wide ``os.chdir``
   hack currently in ``api_v2_sessions.py`` (tracked in issue #1486).

2. **Multi-harness subagents** – the subagent tool can optionally talk to any
   ACP-compatible harness (Claude Code, Cursor, …) instead of always forking
   gptme itself.

Typical usage
-------------
::

    async with GptmeAcpClient(workspace=Path("/project")) as client:
        session_id = await client.new_session()
        result = await client.prompt(session_id, "summarise this codebase")
        print(result.stop_reason)  # PromptResponse.stop_reason
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import locale
import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..util.install import get_extras_install_command

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

logger = logging.getLogger(__name__)

# Lazy ACP imports — keep the module importable even without the optional dep.


def _check_acp() -> None:
    """Raise RuntimeError if the ``acp`` package is not installed."""
    try:
        importlib.import_module("acp")
    except ImportError as exc:
        raise RuntimeError(
            "The 'acp' package is required for ACP client support. "
            "Install with: " + get_extras_install_command("acp")
        ) from exc


# ---------------------------------------------------------------------------
# Minimal Client implementation
# ---------------------------------------------------------------------------


class _MinimalClient:
    """Minimal ACP Client callback handler.

    Satisfies the ``Client`` protocol required by ``ClientSideConnection``.
    Subclass or compose this to intercept session updates (e.g. to stream
    them over SSE in the gptme-server).
    """

    def __init__(
        self,
        on_update: Callable[[str, Any], None | Awaitable[None]] | None = None,
        auto_confirm: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        on_update:
            Optional callback invoked for every ``session_update`` notification
            from the agent.  Receives ``(session_id, update)`` where *update*
            is the raw ACP update object.
        auto_confirm:
            When ``True`` (default) all permission requests are auto-approved
            with an "allow_once" response.  Set to ``False`` to decline.
        """
        self._on_update = on_update
        self._auto_confirm = auto_confirm

    # -- ACP Client protocol ------------------------------------------------

    async def request_permission(
        self,
        options: list[Any],
        session_id: str,
        tool_call: Any,
        **kwargs: Any,
    ) -> Any:
        """Handle a permission request from the agent."""
        from acp.schema import (
            AllowedOutcome,
            DeniedOutcome,
            RequestPermissionResponse,
        )

        if not self._auto_confirm:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

        # Pick the first "allow" option offered by the agent.
        allow_option = next(
            (o for o in options if "allow" in str(getattr(o, "kind", "")).lower()),
            None,
        )
        if allow_option is not None:
            option_id: str = getattr(allow_option, "option_id", "") or str(allow_option)
        elif options:
            # Fallback: pick the first option whatever it is
            option_id = getattr(options[0], "option_id", "") or str(options[0])
        else:
            option_id = "allow_once"

        logger.debug(
            "ACP permission request for session %s: auto-approving (option=%s)",
            session_id,
            option_id,
        )
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=option_id)
        )

    async def session_update(
        self,
        session_id: str,
        update: Any,
        **kwargs: Any,
    ) -> None:
        """Receive a streaming update from the agent.

        Supports both sync and async callbacks for ``on_update``.
        """
        logger.debug("ACP session_update [%s]: %r", session_id, update)
        if self._on_update is not None:
            maybe_result = self._on_update(session_id, update)
            if inspect.isawaitable(maybe_result):
                await maybe_result

    async def write_text_file(
        self,
        content: str,
        path: str,
        session_id: str,
        **kwargs: Any,
    ) -> Any:
        """Write a text file on behalf of the agent (pass-through)."""
        from acp.schema import WriteTextFileResponse

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return WriteTextFileResponse()

    async def read_text_file(
        self,
        path: str,
        session_id: str,
        limit: int | None = None,
        line: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Read a text file on behalf of the agent (pass-through)."""
        from acp.schema import ReadTextFileResponse

        target = Path(path)
        if not target.exists():
            return ReadTextFileResponse(content="")
        # UTF-8 first, whatever the machine locale; fall back to the locale
        # for a workspace file that really is in that encoding (as #5679).
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = target.read_text(encoding=locale.getpreferredencoding(False))
        if line is not None:
            lines = text.splitlines()
            start = line - 1
            if limit is not None:
                lines = lines[start : start + limit]
            else:
                lines = lines[start:]
            text = "\n".join(lines)
        elif limit is not None:
            text = "\n".join(text.splitlines()[:limit])
        return ReadTextFileResponse(content=text)

    async def create_terminal(
        self,
        command: str,
        session_id: str,
        **kwargs: Any,
    ) -> Any:
        """Create a terminal (stub — not implemented in base client)."""
        from acp.schema import CreateTerminalResponse

        logger.warning(
            "ACP create_terminal called but not implemented in _MinimalClient; "
            "returning stub response."
        )
        return CreateTerminalResponse(terminal_id="stub-terminal")


# ---------------------------------------------------------------------------
# GptmeAcpClient
# ---------------------------------------------------------------------------


class GptmeAcpClient:
    """High-level ACP client for spawning gptme (or any ACP agent) as a subprocess.

    This is an async context manager.  On entry it spawns the agent process
    and performs ACP ``initialize``.  On exit it closes the connection and
    waits for the subprocess to finish.

    Parameters
    ----------
    workspace:
        Working directory for the spawned agent process.  Defaults to the
        current directory.
    command:
        Command to invoke the ACP agent.  Defaults to ``gptme-acp`` (gptme
        running in ACP server mode).  Can be any ACP-compatible harness.
    extra_args:
        Additional CLI arguments passed after *command*.
    env:
        Optional environment overrides for the subprocess.
    on_update:
        Optional callback forwarded to ``_MinimalClient.on_update``.
    auto_confirm:
        Forward to ``_MinimalClient.auto_confirm`` (default ``True``).
    client_factory:
        Advanced: supply a custom ``Client`` implementation instead of the
        built-in ``_MinimalClient``.
    """

    def __init__(
        self,
        workspace: Path | str | None = None,
        command: str = "gptme-acp",
        extra_args: list[str] | None = None,
        env: dict[str, str] | None = None,
        on_update: Callable[[str, Any], None | Awaitable[None]] | None = None,
        auto_confirm: bool = True,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.workspace = Path(workspace) if workspace else Path.cwd()
        self.command = command
        self.extra_args = extra_args or []
        self.env = env
        self._on_update = on_update
        self._auto_confirm = auto_confirm
        self._client_factory = client_factory

        # Set by __aenter__
        self.agent_name: str | None = None
        self.can_load_session = False
        self.stderr_tail = b""
        self._stderr_task: asyncio.Task[None] | None = None
        self._conn: Any = None
        self._process: Any = None
        self._ctx: Any = None
        self._client_handler: Any = None
        self.last_session_id: str | None = None

    # -- context manager ----------------------------------------------------

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        """Keep a bounded diagnostic tail without blocking a noisy agent."""
        while chunk := await stream.read(4096):
            self.stderr_tail = (self.stderr_tail + chunk)[-4096:]

    async def __aenter__(self) -> GptmeAcpClient:
        _check_acp()
        from acp import PROTOCOL_VERSION
        from acp.stdio import spawn_agent_process

        if not shutil.which(self.command):
            raise FileNotFoundError(
                f"ACP agent command not found: {self.command!r}. "
                "Install gptme with ACP support: " + get_extras_install_command("acp")
            )

        client = (
            self._client_factory()
            if self._client_factory
            else _MinimalClient(
                on_update=self._on_update,
                auto_confirm=self._auto_confirm,
            )
        )
        self._client_handler = client

        self._ctx = spawn_agent_process(
            cast(Any, client),
            self.command,
            *self.extra_args,
            cwd=self.workspace,
            env=self.env,
        )
        self._conn, self._process = await self._ctx.__aenter__()
        self.stderr_tail = b""
        if self._process.stderr is not None:
            self._stderr_task = asyncio.create_task(
                self._drain_stderr(self._process.stderr)
            )

        try:
            init = await self._conn.initialize(protocol_version=PROTOCOL_VERSION)
            self.agent_name = init.agent_info.name if init.agent_info else None
            caps = init.agent_capabilities
            self.can_load_session = bool(caps and caps.load_session)
        except BaseException:
            # Failed or interrupted handshake: async with won't call __aexit__.
            await self.__aexit__(None, None, None)
            raise
        logger.debug(
            "ACP client connected to %s (pid=%s, workspace=%s)",
            self.command,
            getattr(self._process, "pid", "?"),
            self.workspace,
        )
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        try:
            if self._ctx is not None:
                await self._ctx.__aexit__(*exc_info)
        finally:
            if self._stderr_task is not None:
                # Read through EOF for the last diagnostic. A descendant can
                # inherit the pipe, so don't wait indefinitely for it to close.
                if not self._stderr_task.done():
                    await asyncio.wait({self._stderr_task}, timeout=1)
                if not self._stderr_task.done():
                    self._stderr_task.cancel()
                await asyncio.gather(self._stderr_task, return_exceptions=True)
                self._stderr_task = None
            self._conn = None
            self._process = None
            self._ctx = None
            self._client_handler = None

    def set_on_update(
        self,
        on_update: Callable[[str, Any], None | Awaitable[None]] | None,
    ) -> None:
        """Update session_update callback at runtime."""
        self._on_update = on_update
        if self._client_handler is not None and hasattr(
            self._client_handler, "_on_update"
        ):
            self._client_handler._on_update = on_update

    # -- public API ---------------------------------------------------------

    async def new_session(
        self,
        cwd: str | Path | None = None,
        mcp_servers: list[Any] | None = None,
    ) -> str:
        """Create a new ACP session and return its session_id.

        Parameters
        ----------
        cwd:
            Working directory for the session (defaults to ``self.workspace``).
        mcp_servers:
            Optional list of MCP server configs to pass to the agent.
        """
        if self._conn is None:
            raise RuntimeError(
                "GptmeAcpClient is not connected; use as async context manager"
            )
        cwd = str(cwd or self.workspace)
        resp = await self._conn.new_session(
            cwd=cwd,
            mcp_servers=mcp_servers or [],
        )
        logger.debug("ACP new_session → session_id=%s", resp.session_id)
        return resp.session_id

    async def load_session(
        self,
        session_id: str,
        cwd: str | Path | None = None,
        mcp_servers: list[Any] | None = None,
        *,
        report_busy: bool = False,
    ) -> Any:
        """Load a session, optionally asking gptme to flag a temporary refusal."""
        if self._conn is None:
            raise RuntimeError(
                "GptmeAcpClient is not connected; use as async context manager"
            )
        response = await self._conn.load_session(
            cwd=str(cwd or self.workspace),
            session_id=session_id,
            mcp_servers=mcp_servers or [],
            **({"gptme": {"report_busy": True}} if report_busy else {}),
        )
        logger.debug("ACP load_session → session_id=%s", session_id)
        return response

    async def cancel(self, session_id: str) -> None:
        """Interrupt the active turn. The pending prompt returns its stop reason."""
        if self._conn is None:
            raise RuntimeError("ACP client is not connected")
        await self._conn.cancel(session_id=session_id)

    async def prompt(
        self,
        session_id: str,
        message: str,
        max_tokens: int | None = None,
    ) -> Any:
        """Send a prompt to the agent and wait for the response.

        Parameters
        ----------
        session_id:
            Session identifier returned by :meth:`new_session`.
        message:
            User message text to send.
        max_tokens:
            Optional request-scoped response limit. Passed as the ``gptme``
            ACP extension so the agent receives ``kwargs["gptme"]`` after
            ``_meta`` is unpacked, without a protocol change.

        Returns
        -------
        ``acp.schema.PromptResponse`` with a ``stop_reason`` field.
        """
        if self._conn is None:
            raise RuntimeError(
                "GptmeAcpClient is not connected; use as async context manager"
            )
        from acp.schema import TextContentBlock

        prompt_content = [TextContentBlock(type="text", text=message)]
        prompt_kwargs: dict[str, Any] = {}
        if max_tokens is not None:
            # Extra kwargs become protocol _meta; passing _meta= nests it.
            prompt_kwargs["gptme"] = {"max_tokens": max_tokens}
        resp = await self._conn.prompt(
            prompt=prompt_content,
            session_id=session_id,
            **prompt_kwargs,
        )
        logger.debug("ACP prompt → stop_reason=%s", getattr(resp, "stop_reason", "?"))
        return resp

    async def set_session_model(self, session_id: str, model_id: str) -> None:
        """Set the model for an existing ACP session.

        This wraps the ACP ``set_session_model`` RPC. Some older ACP adapters
        may not implement it, in which case this method raises
        ``NotImplementedError``.
        """
        if self._conn is None:
            raise RuntimeError(
                "GptmeAcpClient is not connected; use as async context manager"
            )

        setter = getattr(self._conn, "set_session_model", None)
        if setter is None:
            raise NotImplementedError(
                "ACP connection does not support set_session_model"
            )

        await setter(session_id=session_id, model_id=model_id)
        logger.debug(
            "ACP set_session_model → session_id=%s model_id=%s",
            session_id,
            model_id,
        )

    async def run(
        self,
        message: str,
        cwd: str | Path | None = None,
    ) -> Any:
        """Convenience method: create a session, send a prompt, return the result.

        This is a one-shot helper for callers that don't need fine-grained
        session control.
        """
        session_id = await self.new_session(cwd=cwd)
        self.last_session_id = session_id
        return await self.prompt(session_id, message)


# ---------------------------------------------------------------------------
# Standalone helper (functional API)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def acp_client(
    workspace: Path | str | None = None,
    command: str = "gptme-acp",
    extra_args: list[str] | None = None,
    env: dict[str, str] | None = None,
    on_update: Callable[[str, Any], None | Awaitable[None]] | None = None,
    auto_confirm: bool = True,
    client_factory: Callable[[], Any] | None = None,
) -> AsyncIterator[GptmeAcpClient]:
    """Async context manager shorthand for ``GptmeAcpClient``.

    Usage::

        async with acp_client(workspace=Path("/project")) as client:
            session_id = await client.new_session()
            result = await client.prompt(session_id, "hello")
    """
    async with GptmeAcpClient(
        workspace=workspace,
        command=command,
        extra_args=extra_args,
        env=env,
        on_update=on_update,
        auto_confirm=auto_confirm,
        client_factory=client_factory,
    ) as c:
        yield c
