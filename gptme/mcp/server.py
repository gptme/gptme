"""
MCP server: expose gptme tools as an MCP server.

Allows Claude Desktop, Cursor, and other MCP clients to use gptme's tools
(bash, Python REPL, file read/save, browser, etc.) directly.

Usage (stdio transport, recommended for Claude Desktop):
    gptme-mcp-server

Claude Desktop config:
    {
      "mcpServers": {
        "gptme": {
          "command": "gptme-mcp-server",
          "args": ["--tools", "shell,ipython,save,append,read"]
        }
      }
    }
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from io import TextIOWrapper
from typing import IO, TYPE_CHECKING, Any

import anyio
import mcp.server.stdio
import mcp.types as types
from mcp.server.lowlevel import Server

from ..__version__ import __version__
from ..tools import init_tools
from ..util.interrupt import (
    clear_pending,
    kill_processes,
    raise_in_thread,
    start_tracking,
    stop_tracking,
)
from .agent_tools import AGENT_TOOLS

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from ..tools.base import ToolSpec
    from ..tools.shell import ShellSession

logger = logging.getLogger(__name__)

# Default tool set: broadly useful, excluding circular (mcp) and risky (subagent).
DEFAULT_TOOLS = ["shell", "ipython", "save", "append", "read"]

# Preset for coding-agent clients (Claude Code, Codex, Cursor): their own shell and
# file tools already cover the default set, so expose what they cannot do.
AGENT_PROFILE_TOOLS = ["ask_model", "search_chats"]

PROFILES: dict[str, list[str]] = {
    "default": DEFAULT_TOOLS,
    "agent": AGENT_PROFILE_TOOLS,
}

# Tools that should never be exposed via MCP regardless of user request.
_EXCLUDED_TOOLS = {"subagent", "mcp"}

# How long a cancelled call may take to stop before the next one can start.
_STOP_TIMEOUT_S = 5.0

_PARAM_TYPE_MAP: dict[str, str] = {
    "string": "string",
    "str": "string",
    "integer": "integer",
    "int": "integer",
    "number": "number",
    "float": "number",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "object": "object",
}


def _param_type_to_json(type_str: str) -> str:
    """Convert a gptme parameter type string to a JSON Schema type."""
    return _PARAM_TYPE_MAP.get(type_str.lower(), "string")


def _toolspec_to_mcp_tool(tool: ToolSpec) -> types.Tool:
    """Convert a gptme ToolSpec to an MCP Tool with JSON Schema input schema."""
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param in tool.parameters:
        prop: dict[str, Any] = {}
        if param.type is not None:
            prop["type"] = _param_type_to_json(param.type)
        if param.description:
            prop["description"] = param.description
        if param.enum:
            prop["enum"] = param.enum
        properties[param.name] = prop
        if param.required:
            required.append(param.name)

    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        input_schema["required"] = required

    return types.Tool(
        name=tool.name,
        description=tool.desc,
        inputSchema=input_schema,
    )


def _collect_tool_output(gen: Generator[Any, None, None]) -> str:
    """Collect text output from a tool execute() generator."""
    from ..tools._results import tool_result_message

    messages = (tool_result_message(result) for result in gen)
    return "\n".join(msg.content for msg in messages if msg.content)


class _InterruptibleCall:
    """Runs a tool on an executor thread, where a cancelled call can stop it.

    Cancelling the awaiting task alone leaves the thread running: the command
    goes on, and the next call has to wait for it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread_id: int | None = None
        self._interrupted = False
        self._processes: set[int] = set()

    def run(self, tool: Callable[[], str]) -> str:
        # Before _thread_id is set, so that no interrupt can land in here.
        self._processes = start_tracking()
        try:
            with self._lock:
                if self._interrupted:
                    return ""
                self._thread_id = threading.get_ident()
            return tool()
        except KeyboardInterrupt:
            return "Interrupted"  # nobody is waiting for the result
        finally:
            while True:
                # The interrupt can still land here, in a reused thread.
                try:
                    with self._lock:
                        self._thread_id = None
                        clear_pending(threading.get_ident())
                    break
                except KeyboardInterrupt:
                    continue
            stop_tracking(self._processes)

    def interrupt(self) -> None:
        with self._lock:
            self._interrupted = True
            if self._thread_id is None:
                return
            raise_in_thread(self._thread_id, KeyboardInterrupt)
            processes = set(self._processes)
        kill_processes(processes)


class GptmeMCPServer:
    """Session-backed MCP server that exposes gptme tools to MCP clients.

    One server instance = one persistent gptme session, so bash retains shell
    state, the Python REPL persists variables, etc. across multiple tool calls.
    """

    def __init__(
        self,
        tool_names: list[str] | None = None,
        workspace: str | None = None,
    ) -> None:
        self._tool_names = [
            t for t in (tool_names or DEFAULT_TOOLS) if t not in _EXCLUDED_TOOLS
        ]
        # Resolve now: serve_stdio() chdirs into the workspace, after which a
        # relative path would be re-resolved against itself by the shell
        # session and by TOOL_EXECUTE_PRE policy hooks.
        self._workspace = (
            os.path.abspath(os.path.expanduser(workspace)) if workspace else None
        )
        self._server = Server("gptme", version=__version__)
        self._loaded_tools: list[ToolSpec] = []
        # Persistent shell session shared across all tool calls. Lazily created
        # on first use; injected into each executor thread via _shell_var so that
        # stateful tools (shell, ipython) retain state between MCP requests.
        self._shell_session: ShellSession | None = None
        # Folder and exports of a shell that went to the background with its
        # command, for the shell that takes its place.
        self._next_shell_seed: tuple[str | None, str | None] = (None, None)
        # Hook registry from _init_tools. run_in_executor threads get a fresh
        # ContextVar default (empty registry), so we inject this object there
        # the same way we inject _shell_session. Without it, TOOL_CONFIRM
        # hooks never run and get_confirmation auto-confirms.
        self._hook_registry: Any = None
        # Serialize tool calls to prevent concurrent access to stateful tools
        # (shell subprocess, IPython REPL) from racing on shared session state.
        self._tool_call_lock = asyncio.Lock()
        # Cancelled calls that did not stop in time, by tool name.
        self._unstopped: dict[str, asyncio.Future[str]] = {}
        self._setup_handlers()

    def _get_or_create_shell_session(self) -> ShellSession:
        """Lazily create and return the server's persistent shell session.

        Called from inside executor threads; the returned session is then injected
        into the thread's ContextVar copy so that subsequent get_shell() calls in
        that thread return the same subprocess instead of spawning a fresh one.
        """
        # An interrupted command that does not stop takes its shell down with it.
        if self._shell_session is None or self._shell_session._closed:
            from ..tools.shell import ShellSession, _apply_promoted_state
            from ..util.workspace import _promoted_next_cwd, _promoted_next_state

            cwd, state = self._next_shell_seed
            self._next_shell_seed = (None, None)
            # Not started in the old folder: a sandbox is pinned to where it starts.
            shell = ShellSession(cwd=self._workspace)
            _promoted_next_cwd.set(cwd)
            _promoted_next_state.set(state or (":" if cwd else None))
            _apply_promoted_state(shell)
            self._shell_session = shell
        return self._shell_session

    def _setup_handlers(self) -> None:
        server = self._server

        @server.list_tools()
        async def handle_list_tools() -> list[types.Tool]:
            return [
                _toolspec_to_mcp_tool(t)
                for t in self._loaded_tools
                if t.execute is not None
            ]

        @server.call_tool()
        async def handle_call_tool(
            name: str, arguments: dict
        ) -> list[types.TextContent | types.ImageContent | types.EmbeddedResource]:
            tool = next((t for t in self._loaded_tools if t.name == name), None)
            if tool is None:
                raise ValueError(f"Tool '{name}' not found in loaded tools")
            if tool.execute is None:
                raise ValueError(f"Tool '{name}' has no execute function")

            # All arguments arrive as kwargs; each tool's execute() checks kwargs
            # first (or alongside code/args) so this mapping is universal.
            kwargs = {k: str(v) for k, v in arguments.items()} if arguments else {}

            # Call tool.execute() directly with kwargs — avoids thread-local registry
            # lookup in ToolUse.execute(). Auto-confirm is handled by the registered
            # hook (register_auto_confirm called in _init_tools). Bind a ToolUse so
            # TOOL_CONFIRM hooks (guardrails) still dispatch instead of auto-confirming.
            from ..hooks.registry import get_registry

            hook_registry = self._hook_registry or get_registry()

            def _run_tool() -> str:
                # run_in_executor copies the async context via copy_context(), so
                # _shell_var resets to None in each new thread — every call would
                # spawn a fresh subprocess, breaking the advertised shell persistence.
                # Pre-seed the ContextVar with the server's persistent session so
                # get_shell() reuses it instead of creating a new one.
                # Same for the hook registry: a fresh thread would otherwise
                # auto-confirm without running TOOL_CONFIRM (guardrails).
                from ..hooks import ConfirmAction, get_confirmation
                from ..hooks.confirm import preconfirmed
                from ..hooks.registry import set_registry
                from ..tools._results import tool_result_message
                from ..tools.base import ToolUse, using_current_tool_use
                from ..tools.shell import _shell_var as _shell_ctxvar

                set_registry(hook_registry)
                # Skip the shell for tools that never touch it: the agent-profile
                # tools must not spawn a shell process.
                shell = None
                if name not in AGENT_TOOLS:
                    shell = self._get_or_create_shell_session()
                    _shell_ctxvar.set(shell)

                tool_use = ToolUse(tool=name, args=None, content=None, kwargs=kwargs)
                with using_current_tool_use(tool_use):
                    # This path calls tool.execute() directly, bypassing
                    # ToolUse.execute(), so dispatch the TOOL_EXECUTE_PRE
                    # policy seam here (anomaly_watchdog block mode lives there).
                    from pathlib import Path

                    from ..hooks import HookType, trigger_hook
                    from ..hooks._policy_block import TOOL_DENIAL_PREFIX
                    from ..hooks.types import ToolExecutePreData

                    pre_data = ToolExecutePreData(
                        workspace=Path(self._workspace) if self._workspace else None,
                        tool_use=tool_use,
                    )
                    for _ in trigger_hook(HookType.TOOL_EXECUTE_PRE, pre_data):
                        pass  # warn-mode reports have no MCP channel
                    if pre_data.denied:
                        return TOOL_DENIAL_PREFIX + "; ".join(pre_data.denials)

                    preview = "\n".join(kwargs.values()) or None
                    confirmation = get_confirmation(
                        tool_use=tool_use, preview=preview, default_confirm=True
                    )
                    if confirmation.action != ConfirmAction.CONFIRM:
                        return confirmation.message or "Operation aborted"
                    # Shell/save/ipython confirm internally via get_confirmation().
                    # Mark this ToolUse preconfirmed so those nested calls do not
                    # re-dispatch TOOL_CONFIRM (hooks must fire once per MCP op).
                    with preconfirmed(tool_use):
                        result = tool.execute(None, None, kwargs)  # type: ignore[misc]
                        if result is None:
                            output = ""
                        elif hasattr(result, "__iter__") and not isinstance(
                            result, str
                        ):
                            output = _collect_tool_output(result)  # type: ignore[arg-type]
                        else:
                            output = tool_result_message(result).content

                if name in AGENT_TOOLS:
                    return output

                # Sync back any session replaced during execution (e.g. by
                # set_shell). None: the shell went to the background with a long
                # command, and the next call needs a new one instead of waiting.
                from ..tools.shell_background import background_job_completion_hook
                from ..util.workspace import _promoted_next_cwd, _promoted_next_state

                notes: list[str] = []
                self._shell_session = _shell_ctxvar.get()
                if shell is not None and self._shell_session is None:
                    self._next_shell_seed = (
                        _promoted_next_cwd.get(),
                        _promoted_next_state.get(),
                    )
                    notes.append(
                        "The result comes with the first call to a gptme tool "
                        "after the job has finished."
                    )
                # No chat loop delivers finished jobs here, so each answer does.
                notes += [m.content for m in background_job_completion_hook(None)]
                return "\n\n".join(filter(None, [output, *notes]))

            # Serialize tool calls to prevent concurrent access to stateful tools
            # (shell subprocess, IPython REPL) which share session state.
            async with self._tool_call_lock:
                # A second call would share the first one's state (the Python
                # tool has one interpreter).
                if (old := self._unstopped.get(name)) and not old.done():
                    raise RuntimeError(
                        f"The cancelled {name} call is still running. "
                        "Try again when it has ended."
                    )
                # Run in a thread executor to avoid blocking the event loop during
                # long-running operations (bash commands, Python REPL, etc.)
                loop = asyncio.get_event_loop()
                call = _InterruptibleCall()
                future = loop.run_in_executor(None, call.run, _run_tool)
                try:
                    output = await asyncio.shield(future)
                except asyncio.CancelledError:
                    # The client cancelled the call or is gone. Hold the lock
                    # until the tool has stopped: the next call uses its shell.
                    with anyio.CancelScope(shield=True):
                        await asyncio.to_thread(call.interrupt)
                        await asyncio.wait([future], timeout=_STOP_TIMEOUT_S)
                    if not future.done():
                        self._unstopped[name] = future
                    raise

            return [types.TextContent(type="text", text=output or "(no output)")]

    def _init_tools(self) -> None:
        """Initialize gptme tools and register auto-confirm for non-interactive use."""
        from ..hooks.auto_confirm import register as register_auto_confirm
        from ..hooks.guardrails import register as register_guardrails

        # Guardrails (priority 200) must run before auto_confirm (priority 0)
        # so MCP's non-interactive path still enforces GPTME_GUARDRAILS.
        register_guardrails()
        register_auto_confirm()
        from ..hooks.registry import get_registry

        self._hook_registry = get_registry()
        builtin = [t for t in self._tool_names if t not in AGENT_TOOLS]
        self._loaded_tools = init_tools(builtin) if builtin else []
        self._loaded_tools += [
            AGENT_TOOLS[t] for t in self._tool_names if t in AGENT_TOOLS
        ]
        logger.info(
            "Loaded tools: %s", [t.name for t in self._loaded_tools if t.execute]
        )

    def serve_stdio(
        self,
        stdin: IO[bytes] | None = None,
        stdout: IO[bytes] | None = None,
    ) -> None:
        """Run the MCP server over stdio (for Claude Desktop and similar clients)."""
        if stdin is None and stdout is None:
            from ..util.stdio import capture_stdio_transport

            stdin, stdout = capture_stdio_transport()
        if self._workspace:
            # Change CWD so that all tools (read, save, append, shell) resolve
            # relative paths against the configured workspace directory instead of
            # the process launch directory.
            os.chdir(self._workspace)
        self._init_tools()

        async def _run() -> None:
            stdin_stream = (
                anyio.wrap_file(
                    TextIOWrapper(stdin, encoding="utf-8", errors="replace")
                )
                if stdin is not None
                else None
            )
            stdout_stream = (
                anyio.wrap_file(TextIOWrapper(stdout, encoding="utf-8"))
                if stdout is not None
                else None
            )
            async with mcp.server.stdio.stdio_server(
                stdin=stdin_stream,
                stdout=stdout_stream,
            ) as (read_stream, write_stream):
                await self._server.run(
                    read_stream,
                    write_stream,
                    self._server.create_initialization_options(),
                )

        asyncio.run(_run())


def create_server(
    tool_names: list[str] | None = None,
    workspace: str | None = None,
) -> GptmeMCPServer:
    """Create and return a GptmeMCPServer instance."""
    return GptmeMCPServer(tool_names=tool_names, workspace=workspace)
