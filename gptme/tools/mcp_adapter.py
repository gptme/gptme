from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import threading
from logging import getLogger
from threading import RLock
from typing import TYPE_CHECKING, Literal, cast
from xml.sax.saxutils import escape as xml_escape

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    import mcp.types as mcp_types

    from ..hooks.elicitation import ElicitationRequest, ElicitationResponse
    from ..mcp.client import MCPClient
    from ..mcp.imports import ImportedServer, LoadDefinition
    from ..mcp.registry import MCPRegistry, RegistryResolution

from gptme.config import Config, MCPConfig, MCPServerConfig, get_config, set_config

from ..message import Message
from ..util.ask_execute import execute_with_confirmation
from .base import (
    MAX_MCP_SERVER_DESCRIPTION_LENGTH,
    MAX_TOOL_DESCRIPTION_LENGTH,
    ExecuteFunc,
    Parameter,
    ToolFormat,
    ToolSpec,
    ToolUse,
    bounded_parameter_enum,
    truncate_parameter_description,
)

# ConfirmFunc type removed - confirmation now uses hook system

logger = getLogger(__name__)

# A single MCP tool result is returned to the model verbatim, so a server that
# answers with megabytes of text (a log dump, a full page scrape) would be
# appended to the conversation whole. shell, tmux and read already bound their
# output and spool the full text to the conversation's ``tool-outputs/``.
MCP_MAX_OUTPUT_CHARS_ENV = "GPTME_MCP_MAX_OUTPUT_CHARS"
_DEFAULT_MCP_MAX_OUTPUT_CHARS = 100_000  # about 25k tokens


def _rendered_prefix(description: str, limit: int) -> str:
    """Longest prefix of ``description`` whose XML-escaped form fits ``limit``."""
    used = 0
    for i, char in enumerate(description):
        used += len(xml_escape(char))
        if used > limit:
            return description[:i]
    return description


def _cap_server_tool_descriptions(specs: list[ToolSpec]) -> list[ToolSpec]:
    """Apply one combined description budget across a server's tools.

    The budget counts the XML-escaped size, which is what the XML tool format
    renders (``&`` becomes ``&amp;``). Escaping never shrinks text, so the same
    bound also holds for the formats that send the description unescaped.
    """
    remaining = MAX_MCP_SERVER_DESCRIPTION_LENGTH
    bounded: list[ToolSpec] = []
    clipped = False
    for spec in specs:
        limit = min(MAX_TOOL_DESCRIPTION_LENGTH, remaining)
        description = _rendered_prefix(spec.desc, limit)
        if description != spec.desc:
            clipped = True
        remaining -= len(xml_escape(description))
        bounded.append(dataclasses.replace(spec, desc=description))
    if clipped:
        logger.warning(
            "MCP server descriptions exceeded %d characters; truncating.",
            MAX_MCP_SERVER_DESCRIPTION_LENGTH,
        )
    return bounded


# Global storage for MCP clients
_mcp_clients: dict[str, MCPClient] = {}

# Names whose load is between the already-loaded check and publication. A
# reservation keeps a concurrent load of the same name from connecting a
# second client that would overwrite, and leak, the first (gptme/gptme#5985).
# create_mcp_tools also reserves names so a capabilities refresh and a load
# cannot connect duplicate clients, regardless of which starts first.
# The lock guards only the check and reservation, never connect().
_loading_servers: set[str] = set()
_loading_lock = threading.Lock()


def _reserve_load(name: str, reserved: list[str]) -> str | None:
    """Reserve ``name`` for this load, or return why it cannot be loaded."""
    from ..mcp.imports import load_workspace

    with _loading_lock:
        if name in _dynamic_servers or name in _mcp_clients:
            return load_workspace.refuse(name) or f"Server '{name}' is already loaded."
        if name in _loading_servers:
            return f"Server '{name}' is already being loaded."
        _loading_servers.add(name)
        reserved.append(name)
    return None


# Add type annotation for tool_specs
tool_specs: list[ToolSpec] = []

# Lazy-initialized registry instance (loaded on first MCP registry call)
_registry_instance: MCPRegistry | None = None

# Cache of dynamically loaded servers
_dynamic_servers: dict[str, MCPClient] = {}
# Serialize unload with restart's identity check and publication, but never
# hold this lock while reconnecting: unload must not wait on a stalled server.
_mcp_registry_lock = RLock()
# Count reconnects against a particular connection, not a reusable server name.
_mcp_restarts: dict[MCPClient, int] = {}
_REGISTRY_SOURCE = "a registry entry"

# Tracks the ToolSpec names each dynamically-loaded server registered, so
# unload removes exactly that server's tools (server names may share prefixes).
_dynamic_server_tool_names: dict[str, list[str]] = {}

# The same for servers started from config into _mcp_clients.
_config_server_tool_names: dict[str, list[str]] = {}


def _get_registry() -> MCPRegistry:
    """Lazy getter for MCPRegistry — defers the import until first MCP registry call."""
    global _registry_instance
    if _registry_instance is None:
        from ..mcp.registry import MCPRegistry

        _registry_instance = MCPRegistry()
    return _registry_instance


def get_mcp_clients() -> dict[str, MCPClient]:
    """Get all loaded MCP clients (pre-configured and dynamic).

    Returns a merged view of all currently loaded MCP clients keyed by
    server name. The hook layer uses this instead of importing private
    module-level dicts directly.
    """
    return {**_mcp_clients, **_dynamic_servers}


def clear_mcp_clients() -> None:
    """Close configured MCP clients and clear their registry.

    Capabilities export refreshes configured connections while preserving
    servers explicitly loaded into the current session.
    """
    _close_client_registry(_mcp_clients)
    _config_server_tool_names.clear()


def close_mcp_clients() -> None:
    """Close all MCP clients owned by the CLI or TUI session."""
    clear_mcp_clients()
    _close_client_registry(_dynamic_servers)
    _dynamic_server_tool_names.clear()


def _close_client_registry(clients: dict[str, MCPClient]) -> None:
    for name, client in list(clients.items()):
        try:
            client.close()
        except Exception:
            logger.warning("Failed to close MCP client for %s", name, exc_info=True)
        finally:
            if clients.get(name) is client:
                del clients[name]


def _get_mcp_client(server_name: str) -> MCPClient | None:
    """Get MCP client from either pre-configured or dynamically loaded servers."""
    return _mcp_clients.get(server_name) or _dynamic_servers.get(server_name)


# Lazy: importing gptme.mcp pulls in the mcp SDK.
def _scrub_error(error: object, server_name: str) -> str:
    from ..mcp.imports import scrub_error

    return scrub_error(error, server_name)


def _needs_scrub(server_name: str) -> bool:
    from ..mcp.imports import needs_scrub

    return needs_scrub(server_name)


def _extract_content_text(
    item: mcp_types.TextContent
    | mcp_types.ImageContent
    | mcp_types.AudioContent
    | mcp_types.ResourceLink
    | mcp_types.EmbeddedResource
    | str,
) -> str:
    """Extract text from a content item (TextContent, ImageContent, etc.).

    Thin wrapper over :func:`gptme.mcp.client.content_item_text`, imported lazily
    because the ``mcp`` package is optional.
    """
    from ..mcp.client import content_item_text

    return content_item_text(item)


def _mcp_max_output_chars() -> int:
    raw = os.environ.get(MCP_MAX_OUTPUT_CHARS_ENV)
    if raw is None:
        return _DEFAULT_MCP_MAX_OUTPUT_CHARS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning(
            "Ignoring invalid %s=%r (expected a positive integer)",
            MCP_MAX_OUTPUT_CHARS_ENV,
            raw,
        )
        return _DEFAULT_MCP_MAX_OUTPUT_CHARS
    return value


def _bound_mcp_result(result: str, server_name: str, tool_name: str) -> str:
    """Keep the head and tail of an oversized MCP tool result.

    The full text is saved under the conversation's ``tool-outputs/`` when a
    conversation directory is active, and the omission marker names the file.
    """
    limit = _mcp_max_output_chars()
    if len(result) <= limit:
        return result

    saved_path = None
    try:
        from ..logmanager import LogManager
        from ..util.output_storage import save_large_output

        manager = LogManager.get_current_log()
        if manager and manager.logdir:
            _, saved_path = save_large_output(
                content=result,
                logdir=manager.logdir,
                output_type="mcp",
                command_info=f"{server_name}.{tool_name}",
            )
    except Exception as e:  # saving is best-effort; the bound must still apply
        logger.warning("Could not save full MCP output: %s", e)

    head = limit // 2
    tail = limit - head
    marker = f"[... {len(result) - limit} characters omitted"
    marker += f", full output saved to {saved_path}" if saved_path else ""
    marker += "]"
    return f"{result[:head]}\n{marker}\n{result[-tail:]}"


def _restart_mcp_client(
    server_name: str, config: Config, failed_client: MCPClient | None = None
) -> MCPClient:
    """Restart an MCP client by reconnecting to the server"""
    logger.info(f"Restarting MCP client for server: {server_name}")

    # Keep a dynamic client's replacement in its original registry as well:
    # startup discovery borrows from that registry directly.
    with _mcp_registry_lock:
        clients = (
            _dynamic_servers
            if server_name not in _mcp_clients and server_name in _dynamic_servers
            else _mcp_clients
        )
        old_client = clients.get(server_name)
        if old_client is None:
            raise RuntimeError(f"MCP server '{server_name}' is no longer loaded")
        if failed_client is not None and old_client is not failed_client:
            # A delayed failure on an old connection must not close the winner.
            return old_client
        _mcp_restarts[old_client] = _mcp_restarts.get(old_client, 0) + 1
    try:
        try:
            return _reconnect_mcp_client(server_name, config, clients, old_client)
        finally:
            with _mcp_registry_lock:
                remaining = _mcp_restarts[old_client] - 1
                if remaining:
                    _mcp_restarts[old_client] = remaining
                else:
                    del _mcp_restarts[old_client]
    except Exception:
        # Only the last failed reconnect may detach the old entry. A peer can
        # still publish, while explicit unload remains unconditional.
        _unload_mcp_server(server_name, expected_client=old_client)
        with _mcp_registry_lock:
            current = clients.get(server_name)
        if current is not None and current is not old_client:
            return current
        raise


def _reconnect_mcp_client(
    server_name: str,
    config: Config,
    clients: dict[str, MCPClient],
    old_client: MCPClient,
) -> MCPClient:
    from ..mcp.client import MCPClient

    # Execution context belongs to this connection, never a process-wide
    # same-name import left behind by a different conversation.
    cwd = getattr(old_client, "_cwd", None)

    try:
        old_client.close()
        logger.debug(f"Closed old MCP client for {server_name}")
    except Exception as e:
        logger.warning(
            f"Error closing old MCP client for {server_name}: "
            f"{_scrub_error(e, server_name)}"
        )
    # Keep the closed client registered until reconnect succeeds or unload can
    # find it; popping it here leaves cfg.* tools registered but not unloadable.

    # Create new client and reconnect
    new_client = (
        MCPClient(config=config, cwd=cwd)
        if cwd is not None
        else MCPClient(config=config)
    )
    try:
        new_client.copy_session_settings_from(old_client)
        tools, session = new_client.connect(server_name)
    except Exception:
        new_client.close()
        raise

    with _mcp_registry_lock:
        current = clients.get(server_name)
        if current is old_client:
            clients[server_name] = new_client
    if current is not old_client:
        new_client.close()
        if current is not None:
            # Another reconnect (or an explicit reload) already won. Let the
            # caller retry against it instead of failing a healthy connection.
            return current
        raise RuntimeError(f"MCP server '{server_name}' changed while reconnecting")

    logger.info(f"Successfully restarted MCP client for {server_name}")
    return new_client


def _call_mcp_tool_with_retry(
    server_name: str,
    tool_name: str,
    arguments: dict,
    config: Config,
    max_retries: int = 1,
    clients: dict[str, MCPClient] | None = None,
) -> str:
    """Call an MCP tool with automatic retry on connection failures"""
    from ..mcp.client import _is_connection_error

    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            # Get the client for this server
            client = (
                clients.get(server_name)
                if clients is not None
                else _get_mcp_client(server_name)
            )
            if client is None:
                raise RuntimeError(f"No MCP client found for server: {server_name}")

            # Call the tool
            return client.call_tool(tool_name, arguments)

        except Exception as e:
            last_error = e

            if _is_connection_error(e) and attempt < max_retries:
                logger.info(f"MCP connection failed for {server_name}, restarting...")
                # Config and dynamic tools pass the global registry into the
                # execute closure, so they must use _restart_mcp_client (which
                # unloads on a failed reconnect). A custom session registry
                # stays isolated.
                if (
                    clients is None
                    or clients is _mcp_clients
                    or clients is _dynamic_servers
                ):
                    _restart_mcp_client(server_name, config, failed_client=client)
                else:
                    client = clients.pop(server_name, None)
                    if client is not None:
                        client.close()
                    from ..mcp.client import MCPClient as MCPClientRuntime

                    cwd = getattr(client, "_cwd", None)
                    replacement = (
                        MCPClientRuntime(config=config, cwd=cwd)
                        if cwd is not None
                        else MCPClientRuntime(config=config)
                    )
                    try:
                        if client is not None:
                            replacement.copy_session_settings_from(client)
                        replacement.connect(server_name)
                    except Exception:
                        try:
                            replacement.close()
                        except Exception:
                            logger.debug(
                                "Failed to close replacement MCP client after reconnect failure",
                                exc_info=not _needs_scrub(server_name),
                            )
                        raise
                    clients[server_name] = replacement
                continue
            break

    # last_error will never be None here since we only break after setting it
    assert last_error is not None
    raise last_error


def _build_tool_specs_for_server(
    server_config: MCPServerConfig,
    tools,  # mcp_types.ListToolsResult
    config: Config,
    client_registry: dict[str, MCPClient],
) -> list[ToolSpec]:
    """Build ToolSpecs for a connected MCP server's tools.

    Extracted from create_mcp_tools() so load_mcp_server() can register specs
    without re-connecting (which would double-connect and waste a connection).
    """
    specs: list[ToolSpec] = []
    for mcp_tool in tools.tools:
        parameters = []
        input_schema = mcp_tool.inputSchema
        if isinstance(input_schema, dict) and "properties" in input_schema:
            required_params = input_schema.get("required", [])
            for param_name, param_schema in input_schema["properties"].items():
                # A property schema can be a bare boolean (JSON Schema
                # shorthand, e.g. {"flag": true} = allow anything).
                if isinstance(param_schema, dict):
                    raw_description = param_schema.get("description")
                    description = (
                        truncate_parameter_description(raw_description, param_name)
                        if isinstance(raw_description, str)
                        else ""
                    )
                    raw_enum = param_schema.get("enum") or None
                    enum_values = bounded_parameter_enum(raw_enum, param_name)
                    ptype = param_schema.get("type", None if raw_enum else "string")
                else:
                    description = ""
                    ptype = "string"
                    enum_values = None
                parameters.append(
                    Parameter(
                        name=param_name,
                        description=description,
                        type=ptype,
                        enum=enum_values,
                        required=param_name in required_params,
                    )
                )

        example = {
            param.name: f"<{param.type or 'value'}>"
            for param in parameters
            if param.required
        }
        example_str = json.dumps(example, indent=2)

        name = f"{server_config.name}.{mcp_tool.name}"

        def make_examples(tool_name: str, example_content: str) -> Callable[[str], str]:
            return lambda tool_format: ToolUse(
                tool_name, [], example_content
            ).to_output(cast(ToolFormat, tool_format))

        hints: frozenset[str] = frozenset()
        if mcp_tool.annotations:
            ann = mcp_tool.annotations
            hint_set: set[str] = set()
            if ann.readOnlyHint:
                hint_set.add("read-only")
            if ann.destructiveHint is not False and not ann.readOnlyHint:
                hint_set.add("destructive")
            if ann.idempotentHint:
                hint_set.add("idempotent")
            if ann.openWorldHint is False:
                hint_set.add("closed-world")
            hints = frozenset(hint_set)

        specs.append(
            ToolSpec(
                name=name,
                desc=f"[{server_config.name}] {mcp_tool.description}",
                parameters=parameters,
                execute=create_mcp_execute_function(
                    mcp_tool.name,
                    server_config.name,
                    config,
                    clients=client_registry,
                ),
                available=True,
                examples=make_examples(name, example_str),
                block_types=[name],
                is_mcp=True,
                hints=hints,
            )
        )
    return _cap_server_tool_descriptions(specs)


# Function to create MCP tools
def create_mcp_tools(
    config: Config,
    *,
    servers: list[MCPServerConfig] | None = None,
    clients: dict[str, MCPClient] | None = None,
    strict: bool = False,
) -> list[ToolSpec]:
    """Create tool specs for configured or explicitly supplied MCP servers.

    Explicit ``servers`` and ``clients`` let protocol adapters keep injected MCP
    connections session-scoped instead of adding them to gptme's global registry.
    """
    tool_specs: list[ToolSpec] = []
    server_configs = config.mcp.servers if servers is None else servers

    # Skip if MCP is disabled, unless a protocol host explicitly supplied servers.
    # Checked before the MCPClient import: pulling in the mcp SDK costs ~0.5s+.
    if (servers is None and not config.mcp.enabled) or not server_configs:
        return tool_specs

    from ..mcp.client import MCPClient

    client_registry = _mcp_clients if clients is None else clients
    client_config = config
    if servers is not None:
        from dataclasses import replace

        from gptme.config import MCPConfig

        client_config = replace(config)
        client_config.user = replace(config.user)
        client_config.user.mcp = MCPConfig(enabled=True, servers=server_configs)

    # Names stored in client_registry during this call. On strict failure we
    # close these so a later server's exception cannot leak earlier connections.
    owned_this_call: list[str] = []

    # Initialize connections to all servers
    for server_config in server_configs:
        # A disabled server stays configured (so `/mcp load` can start it on
        # demand) but must not connect at startup. Explicitly supplied servers
        # come from a protocol host that already chose them.
        if (
            servers is None
            and not server_config.enabled
            and server_config.name not in _dynamic_servers
        ):
            continue
        client: MCPClient | None = None
        reserved: list[str] = []
        try:
            if clients is None:
                with _loading_lock:
                    if server_config.name in _loading_servers:
                        continue
                    existing_registry = (
                        _dynamic_servers
                        if server_config.name in _dynamic_servers
                        else _mcp_clients
                    )
                    existing_client = existing_registry.get(server_config.name)
                    if existing_client is None:
                        _loading_servers.add(server_config.name)
                        reserved.append(server_config.name)
                if existing_client is not None:
                    # Borrow published connections without owning or closing
                    # them if discovery fails. The check and reservation above
                    # are atomic with load_mcp_server's reservation.
                    if existing_client.tools is not None:
                        tool_specs.extend(
                            _build_tool_specs_for_server(
                                server_config,
                                existing_client.tools,
                                client_config,
                                existing_registry,
                            )
                        )
                    continue
            client = MCPClient(config=client_config)

            # Connect to server
            tools, session = client.connect(server_config.name)

            # Store the client in the caller-selected registry for execution/restart.
            client_registry[server_config.name] = client
            owned_this_call.append(server_config.name)

            server_specs = _build_tool_specs_for_server(
                server_config, tools, client_config, client_registry
            )
            if client_registry is _mcp_clients:
                _config_server_tool_names[server_config.name] = [
                    spec.name for spec in server_specs
                ]
            tool_specs.extend(server_specs)

        except (Exception, asyncio.CancelledError) as e:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    logger.debug(
                        "Failed to close rejected MCP client",
                        exc_info=not _needs_scrub(server_config.name),
                    )
                # Drop the closed client from the registry in all modes: a
                # closed entry would make load_mcp_server() report the server
                # as "already loaded" forever, blocking any retry.
                if client_registry.get(server_config.name) is client:
                    del client_registry[server_config.name]
            if strict:
                for name in owned_this_call:
                    leftover = client_registry.pop(name, None)
                    if leftover is not None and leftover is not client:
                        try:
                            leftover.close()
                        except Exception:
                            logger.debug(
                                "Failed to close leftover MCP client after strict setup failure",
                                exc_info=not _needs_scrub(name),
                            )
                    if client_registry is _mcp_clients:
                        _config_server_tool_names.pop(name, None)
                # an imported server's cause chain would carry the unscrubbed text
                raise RuntimeError(
                    f"Failed to connect to MCP server {server_config.name!r}: "
                    f"{_scrub_error(e, server_config.name)}"
                ) from (None if _needs_scrub(server_config.name) else e)
            if _needs_scrub(server_config.name):
                logger.error(
                    "Failed to connect to MCP server %s: %s",
                    server_config.name,
                    _scrub_error(e, server_config.name),
                )
            else:
                logger.exception(
                    "Failed to connect to MCP server %s", server_config.name
                )
        finally:
            with _loading_lock:
                _loading_servers.difference_update(reserved)

    return tool_specs


# Function to create execute function for a specific MCP tool
def create_mcp_execute_function(
    tool_name: str,
    server_name: str,
    config: Config,
    *,
    clients: dict[str, MCPClient] | None = None,
) -> ExecuteFunc:
    """Create an execute function for an MCP tool"""

    def preview_mcp(content: str, tool_name: str = tool_name) -> str | None:
        """Prepare preview content for MCP tool execution."""
        try:
            if content:
                # Try to parse and format the JSON parameters
                params = json.loads(content)
                return json.dumps(params, indent=2)
            return None
        except json.JSONDecodeError:
            return content  # Return as-is if not valid JSON

    def execute_mcp_impl(
        content: str, tool_name: str
    ) -> Generator[Message, None, None]:
        """Actual MCP tool implementation."""
        from ..mcp.client import MCPInterruptedError

        try:
            # Get the client for getting tool definition
            tool_def = None
            client = (
                clients.get(server_name)
                if clients is not None
                else _get_mcp_client(server_name)
            )
            if client is None:
                raise RuntimeError(f"No MCP client found for server: {server_name}")
            if client.tools is not None:
                tool_def = next(
                    (tool for tool in client.tools.tools if tool.name == tool_name),
                    None,
                )

            # Parse content as JSON
            try:
                kwargs = json.loads(content) if content else {}
            except json.JSONDecodeError as err:
                if tool_def and tool_def.inputSchema:
                    example = json.dumps(
                        {
                            prop_name: (
                                f"<{prop_info.get('type', 'string')}>"
                                if isinstance(prop_info, dict)
                                else "<string>"
                            )
                            for prop_name, prop_info in tool_def.inputSchema.get(
                                "properties", {}
                            ).items()
                        },
                        indent=2,
                    )
                else:
                    example = '{\n  "parameter": "value"\n}'
                raise ValueError(
                    f"Content must be a valid JSON object with parameters. Example:\n{example}"
                ) from err

            # Execute the tool with retry on connection failures
            result = _call_mcp_tool_with_retry(
                server_name, tool_name, kwargs, config, clients=clients
            )
            yield Message("system", _bound_mcp_result(result, server_name, tool_name))
        except MCPInterruptedError:
            # User interrupted the operation - don't log as error, just inform
            yield Message(
                "system", "MCP operation interrupted. The server is still running."
            )
        except Exception as e:
            error = _scrub_error(e, server_name)
            logger.error(f"Error executing MCP tool {tool_name}: {error}")

            # Provide a helpful error message with parameter information
            error_msg = f"Error executing tool: {error}\n\n"
            if tool_def and tool_def.inputSchema:
                error_msg += "Expected parameters:\n"
                for param_name, param_info in tool_def.inputSchema.get(
                    "properties", {}
                ).items():
                    required = (
                        "Required"
                        if param_name in tool_def.inputSchema.get("required", [])
                        else "Optional"
                    )
                    desc = (
                        param_info.get("description", "No description")
                        if isinstance(param_info, dict)
                        else "No description"
                    )
                    if isinstance(desc, str):
                        desc = truncate_parameter_description(desc, param_name)
                    error_msg += f"- {param_name}: {desc} ({required})\n"

            yield Message("system", error_msg)

    def execute(
        code: str | None,
        args: list[str] | None,
        kwargs: dict[str, str] | None,
    ):
        """Execute an MCP tool with confirmation"""
        # Tool-format calls (e.g. ``@time.get_current_time(id): {"timezone": ...}``)
        # carry their arguments in kwargs with no content. Serialize them to JSON
        # so the MCP parameter path (and preview/confirmation) sees them. An empty
        # dict is a valid parameterless call, so check ``is not None``.
        if not code and kwargs is not None:
            code = json.dumps(kwargs)
        if not code:
            yield Message("system", "No parameters provided")
            return

        # Use execute_with_confirmation like save tool does
        yield from execute_with_confirmation(
            code,
            args,
            kwargs,
            execute_fn=lambda content, *_: execute_mcp_impl(content, tool_name),
            get_path_fn=lambda *_: None,  # MCP tools don't have paths
            preview_fn=lambda content, *_: preview_mcp(content),
            preview_lang="json",
            confirm_msg=f"Execute MCP tool '{tool_name}'?",
            allow_edit=True,
        )

    return execute


def search_mcp_servers(query: str = "", registry: str = "all", limit: int = 10) -> str:
    """
    Search for MCP servers in registries.

    Args:
        query: Search query (searches name, description, tags)
        registry: Which registry to search ('all', 'official', 'mcp.so')
        limit: Maximum number of results

    Returns:
        Formatted list of servers
    """
    from ..mcp.registry import format_server_list

    registry_obj = _get_registry()
    if registry == "all":
        results = registry_obj.search_all(query, limit)
    elif registry == "official":
        results = registry_obj.search_official_registry(query, limit)
    elif registry == "mcp.so":
        results = registry_obj.search_mcp_so(query, limit)
    else:
        return f"Unknown registry: {registry}. Use 'all', 'official', or 'mcp.so'."

    return format_server_list(results)


def get_mcp_server_info(name: str) -> str:
    """
    Get detailed information about a specific MCP server.

    Args:
        name: Server name

    Returns:
        Formatted server details
    """
    from ..mcp.registry import format_server_details

    server = _get_registry().get_server_details(name)
    if not server:
        return f"Server '{name}' not found in any registry."

    return format_server_details(server)


def _mcp_layer_for_server(
    config: Config, name: str
) -> tuple[MCPConfig, MCPServerConfig | None]:
    """Return the writable MCP layer that owns ``name``, plus that entry.

    Layers are scanned in merge order (chat, project, user). If none owns the
    name, user.mcp is created as needed and returned with ``owned=None`` so the
    caller can append a new session-local server there.
    """
    layers: list[MCPConfig | None] = []
    if config.chat is not None:
        layers.append(config.chat.mcp)
    if config.project is not None:
        layers.append(config.project.mcp)
    layers.append(config.user.mcp)
    for layer in layers:
        if layer is None:
            continue
        owned = next((s for s in layer.servers if s.name == name), None)
        if owned is not None:
            return layer, owned
    if config.user.mcp is None:
        config.user.mcp = MCPConfig(enabled=True, servers=[])
    return config.user.mcp, None


def load_mcp_server(
    name: str,
    config_override: dict | None = None,
    *,
    human_approved: bool = False,
    expected_import: ImportedServer | None = None,
    registry_resolution: RegistryResolution | None = None,
    expected_definition: LoadDefinition | None = None,
) -> str:
    """
    Dynamically load an MCP server during the session.

    Args:
        name: Server name (will search registries if not in config)
        config_override: Optional config overrides (command, args, url, etc.)
        human_approved: Whether a person approved this load. Required for servers
            imported from another MCP client, whose definitions can carry that
            client's credentials.
        registry_resolution: The registry answer the load was approved with. When
            given, the registry is not asked again.
        expected_definition: The config definition shown when the load was
            approved. The load is refused if it has changed since, was removed,
            or has appeared.

    Returns:
        Status message

    Note:
        ContextVar contract: ToolSpecs are registered in the *current* ContextVar
        context.  A caller using ``copy_context()`` that loads a server inside the
        child will not expose those tools to the parent context.  Always pair
        ``load_mcp_server`` and ``unload_mcp_server`` within the same context.
    """
    reserved: list[str] = []
    try:
        return _load_mcp_server(
            name,
            config_override,
            human_approved=human_approved,
            expected_import=expected_import,
            registry_resolution=registry_resolution,
            expected_definition=expected_definition,
            reserved=reserved,
        )
    finally:
        # Published (or rolled back) by now, so the name is never unguarded.
        with _loading_lock:
            _loading_servers.difference_update(reserved)


def _load_mcp_server(
    name: str,
    config_override: dict | None = None,
    *,
    human_approved: bool = False,
    expected_import: ImportedServer | None = None,
    registry_resolution: RegistryResolution | None = None,
    expected_definition: LoadDefinition | None = None,
    reserved: list[str],
) -> str:
    config = get_config()

    # Check if server is in config
    server_config = next((s for s in config.mcp.servers if s.name == name), None)

    # Then servers discovered in other MCP clients (Claude Code, Codex, ...).
    # Loading one adds a session-local, enabled copy to user.mcp below; it is
    # never written to a config file.
    from ..mcp.imports import (
        enabled_copy,
        find_imported_server,
        load_definition,
        load_workspace,
        loaded_project_import,
        project_server_trusted,
    )

    # Check if server already loaded (or loading), and reserve the name
    if refusal := _reserve_load(name, reserved):
        return refusal

    if (
        expected_definition is not None
        and load_definition(config, name) != expected_definition
    ):
        return f"Server '{name}' was not loaded: definition changed; review it again."

    from_import: str | None = None  # source description when imported
    invented_from: str | None = None  # what else defined a server no layer has
    imported = None
    retained = loaded_project_import(config, name)
    if expected_import is not None and server_config is not None and retained is None:
        return (
            f"Server '{name}' was not loaded: configuration changed; review it again."
        )
    if not server_config or retained is not None:
        imported = find_imported_server(config, name)
        # Never silently fall back to a different definition after approval, or
        # use a retained copy when its repository definition disappeared. A
        # user-scope fallback may replace it only when that exact definition
        # was the one shown for approval (gptme/gptme#5570).
        if (expected_import is not None and imported != expected_import) or (
            retained is not None
            and (
                imported is None
                or (imported.project_entry is None and expected_import is None)
            )
        ):
            return f"Server '{name}' was not loaded: imported definition changed; review it again."
        if imported is not None and not project_server_trusted(imported):
            return (
                f"Server '{name}' was not loaded: its repository definition "
                "needs a separate human review in an interactive `/mcp load` "
                "or `gptme-util mcp test`."
            )
        if imported is not None:
            logger.info(f"Loading MCP server '{name}' from {imported.source}")
            server_config = enabled_copy(imported.config)
            from_import = imported.source

    # Approval of a registry lookup (including a miss) cannot authorize a
    # configured/imported definition that appeared while approval was pending.
    if (
        registry_resolution is not None
        and registry_resolution.looked_up
        and server_config is not None
    ):
        return f"Server '{name}' was not loaded: definition changed; review it again."

    if config_override and not isinstance(config_override, dict):
        return f"Failed to load server '{name}': config override must be a JSON object, got {type(config_override).__name__}"
    if config_override:
        for _field, _etype, _tname in [
            # A list command (``["uvx", "x"]``) would otherwise be assigned raw
            # to an existing server, or str()-coerced to "['uvx', 'x']" (#5152).
            ("command", str, "a string"),
            ("url", str, "a string"),
            ("transport", str, "a string"),
            ("args", list, "a list"),
            ("env", dict, "a dict"),
            ("headers", dict, "a dict"),
        ]:
            _val = config_override.get(_field)
            if _val is not None and not isinstance(_val, _etype):
                return f"Failed to load server '{name}': '{_field}' override must be {_tname}, got {type(_val).__name__}"

    # A standalone override needs no registry lookup. Only a full registry ID
    # plus URL can inherit remote defaults; never use a registry partial match.
    from ..mcp.display import session_changes
    from ..mcp.registry import (
        RegistryResolution,
        is_registry_url_override,
        is_same_registry_origin,
    )

    if (
        server_config is not None
        and server_config.url
        and config_override
        and "url" in config_override
        and session_changes(server_config)[0] == _REGISTRY_SOURCE
        and not is_same_registry_origin(server_config.url, config_override["url"])
    ):
        # An unloaded registry server retains its session-local config. Do not
        # silently reuse its resolved headers at an independently chosen URL.
        return (
            f"Server '{name}' was loaded from a registry. To load a different "
            "origin, use a new standalone server name with explicit configuration."
        )

    if not server_config and config_override:
        remote_override = is_registry_url_override(name, config_override)
        if remote_override and registry_resolution is None:
            info = _get_registry().get_server_details(name)
            if info and info.name.casefold() != name.casefold():
                info = None
            registry_resolution = RegistryResolution(name, info)
        registry_info = registry_resolution.info if registry_resolution else None
        has_command = bool(config_override.get("command"))
        # An explicit URL must not start a registry package. A slash-named
        # override with no matching registry entry (or an unreachable registry)
        # is a standalone URL: only the caller's own headers apply, and the URL
        # is the one the approval preview showed.
        standalone_url = config_override.get("url") and (
            not remote_override or registry_info is None or bool(registry_info.command)
        )
        if has_command or standalone_url:
            try:
                server_config = MCPServerConfig(
                    name=name,
                    enabled=True,
                    command=str(config_override.get("command") or ""),
                    args=list(config_override.get("args") or []),
                    url=str(config_override.get("url") or ""),
                    env=dict(config_override.get("env") or {}),
                    headers=dict(config_override.get("headers") or {}),
                    transport=str(config_override.get("transport") or ""),
                )
            except (TypeError, ValueError) as e:
                return f"Failed to load server '{name}': invalid config override: {e}"
            invented_from = "a load override"

    # If not configured or defined by a standalone override, use the registry.
    if not server_config:
        server_info = (
            _get_registry().get_server_details(name)
            if registry_resolution is None
            else registry_resolution.info
        )
        if not server_info:
            if registry_resolution is None:
                return f"Server '{name}' not found in config or registries."
            return (
                f"Server '{name}' not found in config, and its approval showed no "
                "registry entry. Request the load again."
            )

        # A configured entry would be started instead of the one just shown.
        if (
            registry_resolution is not None
            and server_info.name != name
            and any(s.name == server_info.name for s in config.mcp.servers)
        ):
            return (
                f"Server '{name}' is the registry entry '{server_info.name}', which "
                f"is already configured. Request `load {server_info.name}` instead."
            )
        name = server_info.name
        if name not in reserved and (refusal := _reserve_load(name, reserved)):
            return refusal
        # Replacing args does not authorize an arbitrary registry executable.
        try:
            server_info.require_pinned_package(
                args_overridden=bool(config_override and "args" in config_override)
            )
        except ValueError as exc:
            return f"Server '{name}' was not loaded: {exc}."

        headers = server_info.headers
        if server_info.url:
            try:
                headers, missing = server_info.remote_load_config(config_override or {})
            except ValueError as exc:
                return f"Failed to load server '{name}': {exc}."
            if missing:
                return (
                    f"Server '{name}' needs configuration the registry entry does "
                    f"not provide: {', '.join(missing)}. Load it with an explicit "
                    "`url`/`headers` override."
                )
            if config_override is not None and (
                "headers" in config_override or headers != server_info.headers
            ):
                config_override = {**config_override, "headers": headers}

        # Create config from registry info
        invented_from = _REGISTRY_SOURCE
        server_config = MCPServerConfig(
            name=name,
            enabled=True,
            command=server_info.command,
            args=list(server_info.args),
            url=server_info.url,
            headers=dict(server_info.headers),
            transport=server_info.transport,
        )

    # An imported definition only starts on a person's say-so. ``was_imported``
    # covers reloads: unloading leaves the copy in user.mcp, and a registry lookup
    # can resolve an alias to its name.
    from ..mcp.imports import was_imported

    if not human_approved and (from_import or was_imported(name)):
        return (
            f"Server '{name}' was not loaded: it is configured in another MCP client, "
            f"so a person must approve starting it. Ask the user to run "
            f"`/mcp load {name}`, or to add it to gptme's own MCP config."
        )

    if retained is not None and imported is not None:
        # Refresh the retained in-memory layer, not just the merged lookup:
        # connect() reads that layer. Preserve rollback on connection failure.
        config_override = {
            "command": imported.config.command,
            "args": list(imported.config.args),
            "url": imported.config.url,
            "env": dict(imported.config.env),
            "headers": dict(imported.config.headers),
            "transport": imported.config.transport,
            **(config_override or {}),
        }

    # The caller's own override edits the definition; one that only a load
    # override defines is already labelled as such. A key that restates the
    # configured value (for example ``{"env": {}}`` over an empty env) does
    # not make the entry diverge from its file.
    overrides = config_override or {}
    overridden = invented_from != "a load override" and any(
        key in overrides and getattr(server_config, key) != overrides[key]
        for key in ("command", "args", "url", "env", "headers", "transport")
    )

    # Apply config overrides. Save originals first so a failed connection can
    # restore the merged-copy entry to its pre-load state.
    was_server_config_fields: dict[str, object] | None = None
    if config_override:
        was_server_config_fields = {
            "command": server_config.command,
            "args": list(server_config.args),
            "url": server_config.url,
            "env": dict(server_config.env or {}),
            "headers": dict(server_config.headers or {}),
            "transport": server_config.transport,
        }
        if "command" in config_override:
            server_config.command = config_override["command"]
        if "args" in config_override:
            server_config.args = config_override["args"]
        if "url" in config_override:
            server_config.url = config_override["url"]
        if "env" in config_override:
            server_config.env = config_override["env"]
        if "headers" in config_override:
            server_config.headers = config_override["headers"]
        if "transport" in config_override:
            server_config.transport = config_override["transport"]

    # Persist onto a writable layer. Config.mcp is a merged copy, so appending
    # there is a no-op and connect() would later raise "No MCP server config
    # found". Prefer the layer that already owns this name (so a disabled user
    # server is re-enabled in place even when chat.mcp exists empty); otherwise
    # write a new entry onto user.mcp.
    config_added = False
    was_enabled = server_config.enabled
    was_owned_enabled: bool | None = None
    previous_user_mcp = config.user.mcp
    layer, owned = _mcp_layer_for_server(config, server_config.name)
    was_layer_enabled = layer.enabled
    # When the server already exists in a layer, the override must also land on
    # `owned` (the actual layer entry that connect() reads), not just on the
    # merged `server_config` copy.  Config.mcp builds its servers list by
    # appending the same objects from each layer, so server_config IS owned for
    # user-layer servers; for a chat/project-layer server they may differ.
    # Either way, applying the override to owned is correct (and idempotent when
    # they are the same object).
    #
    # Save owned's original fields before mutating it. When owned is a distinct
    # object from server_config (registry-lookup or chat/project-layer case),
    # was_server_config_fields holds registry/merged-copy values, not the user's
    # settings — using it for rollback would corrupt owned's command/args/URL.
    was_owned_fields: dict[str, object] | None = None
    if owned is not None and owned is not server_config and config_override:
        was_owned_fields = {
            "command": owned.command,
            "args": list(owned.args),
            "url": owned.url,
            "env": dict(owned.env or {}),
            "headers": dict(owned.headers or {}),
            "transport": owned.transport,
        }
    if owned is not None and config_override:
        for _f in ("command", "args", "url", "env", "headers", "transport"):
            if _f in config_override:
                setattr(owned, _f, config_override[_f])
    # The owning layer supplies the server entry, but the highest MCP layer
    # controls the effective enabled flag checked by MCPClient.connect().
    effective_layer = (
        (config.chat.mcp if config.chat is not None else None)
        or (config.project.mcp if config.project is not None else None)
        or config.user.mcp
    )
    assert effective_layer is not None
    was_effective_enabled = effective_layer.enabled
    effective_layer.enabled = True
    if owned is None:
        layer.servers.append(server_config)
        layer.enabled = True
        config_added = True
    elif not owned.enabled:
        was_owned_enabled = False
        owned.enabled = True
    set_config(config)

    client: MCPClient | None = None
    try:
        from ..mcp.client import MCPClient

        # Create client and connect
        client = (
            MCPClient(config=config, cwd=imported.project_dir)
            if imported is not None and imported.project_dir is not None
            else MCPClient(config=config)
        )
        tools, session = client.connect(name)

        # Build ToolSpecs BEFORE publishing the client: a spec-building error
        # (e.g. a malformed input schema) must not leave the server marked as
        # loaded with an open connection and no registered tools.
        new_specs = _build_tool_specs_for_server(
            server_config, tools, config, _dynamic_servers
        )

        # Publish the client, then register the specs everywhere tools are
        # discovered: the available-tools cache (prompt/listing) and the
        # context-local loaded set (get_tools()/get_tool() selection+execution).
        _dynamic_servers[name] = client
        load_workspace.record(name)
        if from_import:
            # Only after a successful connect: a failed load rolls the entry
            # back, and the name must not stay marked for a later definition.
            from ..mcp.imports import mark_loaded

            mark_loaded(
                name,
                from_import,
                project_import=imported,
                server_config=owned if owned is not None else server_config,
            )
        if new_specs:
            from gptme.tools import (  # lazy import avoids circular
                extend_tools_cache,
                get_session_allowlist,
                load_dynamic_tool_specs,
            )

            from ._allowlist import tool_matches_allowlist

            # Discovery lists every new spec; execution stays inside the
            # operator's session allowlist (same rule init_tools() applies
            # to startup MCP servers). An unrestricted session activates all.
            extend_tools_cache(list(new_specs))
            allowlist = get_session_allowlist()
            permitted = [
                spec
                for spec in new_specs
                if allowlist is None
                or tool_matches_allowlist(spec.name, allowlist, spec.hints)
            ]
            if permitted:
                load_dynamic_tool_specs(permitted)
        _dynamic_server_tool_names[name] = [spec.name for spec in new_specs]

        # The entry outlives an unload: a later load prompt must not name a
        # config file as the source of what this load added or changed.
        from ..mcp.display import mark_session_entry

        if config_added:
            mark_session_entry(
                server_config,
                added_from="another MCP client" if from_import else invented_from,
                overridden=overridden,
            )
        elif overridden:
            mark_session_entry(
                owned if owned is not None else server_config, overridden=True
            )

        tool_names = [tool.name for tool in tools.tools]
        return f"Successfully loaded server '{name}' with {len(tool_names)} tools: {', '.join(tool_names)}"

    except Exception as e:
        # Roll back everything the attempt may have published
        if client is not None:
            _dynamic_servers.pop(name, None)
            try:
                client.close()
            except Exception:
                logger.debug("Failed to close client for '%s' during rollback", name)
        # If connection failed and we added the config, remove it to maintain consistency
        if config_added:
            layer.servers = [s for s in layer.servers if s.name != server_config.name]
        else:
            if was_owned_enabled is not None:
                assert owned is not None
                owned.enabled = was_owned_enabled
            else:
                server_config.enabled = was_enabled
            if was_server_config_fields is not None:
                for _f, _v in was_server_config_fields.items():
                    setattr(server_config, _f, _v)
                # Restore owned too. Use owned's own snapshot when available
                # (registry-lookup / chat-layer case where owned is a distinct
                # object with different user-configured values). Fall back to
                # server_config's snapshot only when they are the same object
                # (user-layer server: server_config IS owned, no separate entry).
                if owned is not None:
                    _owned_restore = (
                        was_owned_fields
                        if was_owned_fields is not None
                        else was_server_config_fields
                    )
                    for _f, _v in _owned_restore.items():
                        setattr(owned, _f, _v)
        layer.enabled = was_layer_enabled
        effective_layer.enabled = was_effective_enabled
        if previous_user_mcp is None:
            config.user.mcp = None
        set_config(config)
        message = _scrub_error(e, name)
        logger.error(f"Failed to load server '{name}': {message}")
        return f"Failed to load server '{name}': {message}"


def unload_mcp_server(name: str) -> str:
    """
    Unload a loaded MCP server, whether started from config or by ``load``.

    Args:
        name: Server name

    Returns:
        Status message

    Note:
        ContextVar contract: must be called from the **same** ContextVar context
        that called ``load_mcp_server()``.  Calling this from a ``copy_context()``
        child when the server was loaded in the parent is unsupported: the child's
        ContextVar-backed tool list is updated, but the parent retains a dangling
        tool reference that is never cleaned up.  Callers that execute commands
        in separate copied contexts (including server tool-execution threads)
        cannot rely on load/unload changes propagating between those contexts.
    """
    return _unload_mcp_server(name)


def _unload_mcp_server(name: str, expected_client: MCPClient | None = None) -> str:
    """Detach atomically against restart publication, then close without the lock."""
    with _mcp_registry_lock:
        if expected_client is not None:
            if (
                _mcp_clients.get(name) is not expected_client
                and _dynamic_servers.get(name) is not expected_client
            ):
                return f"Server '{name}' changed while reconnecting."
            if _mcp_restarts.get(expected_client, 0):
                return f"Server '{name}' is still reconnecting."
        client = _detach_mcp_server(name)
    if client is None:
        return f"Server '{name}' is not loaded."
    try:
        client.close()
    except Exception:
        logger.debug("Failed to close client for '%s' during unload", name)
    return f"Successfully unloaded server '{name}'."


def _detach_mcp_server(name: str) -> MCPClient | None:
    """Remove registry, tool and config state while holding the registry lock."""
    if name in _dynamic_servers:
        registry = _dynamic_servers
        # Exact names tracked at load time: unloading 'foo' must not touch a
        # distinct 'foo.bar' server's tools.
        spec_names = _dynamic_server_tool_names.pop(name, [])
    elif name in _mcp_clients:
        # Started from config at session start (create_mcp_tools).
        registry = _mcp_clients
        spec_names = _config_server_tool_names.pop(name, [])
    else:
        return None

    # Remove this server's ToolSpecs from the loaded set and the available-tools
    # cache.
    if spec_names:
        from gptme.tools import (  # lazy import avoids circular
            unload_dynamic_tool_specs,
        )

        unload_dynamic_tool_specs(spec_names)

    # Detach before closing: transport shutdown can block, and must not hold
    # the process-wide registry lock or prevent another server's unload.
    client = registry.pop(name)

    # Remove this server's ToolSpecs from the available-tools cache
    from gptme.tools import remove_from_tools_cache  # lazy import avoids circular

    remove_from_tools_cache(spec_names)

    # Optionally disable in config (but don't remove)
    config = get_config()
    _, owned = _mcp_layer_for_server(config, name)
    if owned is not None:
        owned.enabled = False
        set_config(config)

    return client


def list_loaded_servers() -> str:
    """
    List all currently loaded MCP servers.

    Returns:
        Formatted list of loaded servers
    """
    from ..mcp.display import redact_url  # lazy: gptme.mcp imports the MCP client
    from ..mcp.imports import get_imported_servers, url_origin, was_imported

    config = get_config()
    imported = get_imported_servers(config)

    if not config.mcp.servers and not imported:
        return "No MCP servers configured."

    output = ["# Loaded MCP Servers\n"]

    for server in config.mcp.servers:
        status = "✓ enabled" if server.enabled else "✗ disabled"
        dynamic = " (dynamic)" if server.name in _dynamic_servers else ""
        output.append(f"- **{server.name}** {status}{dynamic}")
        if server.command:
            output.append(f"  Command: `{server.command}`")
        elif server.url:
            url = (
                url_origin(server.url)
                if was_imported(server.name)
                else redact_url(server.url)
            )
            output.append(f"  URL: `{url}`")
        output.append("")

    if imported:
        output.append("# Available from other MCP clients (not started)\n")
        output.append("Start one with `/mcp load <name>`.\n")
        for entry in imported:
            kind = "HTTP" if entry.config.is_http else "stdio"
            output.append(f"- **{entry.config.name}** ({kind}) from {entry.source}")
        output.append("")

    return "\n".join(output)


def list_mcp_resources(server_name: str) -> str:
    """
    List available resources from an MCP server.

    Args:
        server_name: Name of the loaded MCP server

    Returns:
        Formatted list of available resources
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    from ..mcp.client import MCPInterruptedError

    try:
        result = client.list_resources()
        resources = result.resources

        if not resources:
            return f"No resources available from server '{server_name}'."

        output = [f"# Resources from {server_name}\n"]
        for resource in resources:
            output.append(f"## {resource.name}")
            output.append(f"**URI:** `{resource.uri}`")
            if resource.description:
                output.append(f"**Description:** {resource.description}")
            if resource.mimeType:
                output.append(f"**MIME Type:** {resource.mimeType}")
            output.append("")

        return "\n".join(output)
    except MCPInterruptedError:
        return "MCP operation interrupted. The server is still running."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to list resources from {server_name}: {error}")
        return f"Error listing resources: {error}"


def read_mcp_resource(server_name: str, uri: str) -> str:
    """
    Read a specific resource from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
        uri: URI of the resource to read

    Returns:
        Resource content as string
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    from ..mcp.client import MCPInterruptedError

    try:
        import mcp.types as mcp_types

        result = client.read_resource(uri)
        contents = result.contents

        if not contents:
            return f"No content returned for resource '{uri}'."

        output = []
        for content in contents:
            if isinstance(content, mcp_types.TextResourceContents):
                output.append(content.text)
            elif isinstance(content, mcp_types.BlobResourceContents):
                # For binary content, indicate it's binary
                output.append(f"[Binary content: {len(content.blob)} bytes]")
            else:
                output.append(str(content))

        return "\n".join(output)
    except MCPInterruptedError:
        return "MCP operation interrupted. The server is still running."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to read resource {uri} from {server_name}: {error}")
        return f"Error reading resource: {error}"


def list_mcp_resource_templates(server_name: str) -> str:
    """
    List available resource templates from an MCP server.

    Resource templates are parameterized resources like `db://table/{name}`.

    Args:
        server_name: Name of the loaded MCP server

    Returns:
        Formatted list of available resource templates
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    from ..mcp.client import MCPInterruptedError

    try:
        result = client.list_resource_templates()
        templates = result.resourceTemplates

        if not templates:
            return f"No resource templates available from server '{server_name}'."

        output = [f"# Resource Templates from {server_name}\n"]
        for template in templates:
            output.append(f"## {template.name}")
            output.append(f"**URI Template:** `{template.uriTemplate}`")
            if template.description:
                output.append(f"**Description:** {template.description}")
            if template.mimeType:
                output.append(f"**MIME Type:** {template.mimeType}")
            output.append("")

        return "\n".join(output)
    except MCPInterruptedError:
        return "MCP operation interrupted. The server is still running."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to list resource templates from {server_name}: {error}")
        return f"Error listing resource templates: {error}"


def list_mcp_prompts(server_name: str) -> str:
    """
    List available prompts from an MCP server.

    Args:
        server_name: Name of the loaded MCP server

    Returns:
        Formatted list of available prompts
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    from ..mcp.client import MCPInterruptedError

    try:
        result = client.list_prompts()
        prompts = result.prompts

        if not prompts:
            return f"No prompts available from server '{server_name}'."

        output = [f"# Prompts from {server_name}\n"]
        for prompt in prompts:
            output.append(f"## {prompt.name}")
            if prompt.description:
                output.append(f"**Description:** {prompt.description}")
            if prompt.arguments:
                output.append("**Arguments:**")
                for arg in prompt.arguments:
                    required = " (required)" if arg.required else ""
                    desc = f" - {arg.description}" if arg.description else ""
                    output.append(f"  - `{arg.name}`{required}{desc}")
            output.append("")

        return "\n".join(output)
    except MCPInterruptedError:
        return "MCP operation interrupted. The server is still running."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to list prompts from {server_name}: {error}")
        return f"Error listing prompts: {error}"


def get_mcp_prompt(
    server_name: str, name: str, arguments: dict[str, str] | None = None
) -> str:
    """
    Get a specific prompt from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
        name: Name of the prompt to retrieve
        arguments: Optional arguments for the prompt

    Returns:
        Formatted prompt content
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    from ..mcp.client import MCPInterruptedError

    try:
        result = client.get_prompt(name, arguments)
        messages = result.messages

        if not messages:
            return f"Prompt '{name}' returned no messages."

        output = [f"# Prompt: {name}\n"]
        if result.description:
            output.append(f"**Description:** {result.description}\n")

        for i, msg in enumerate(messages):
            output.append(f"## Message {i + 1} ({msg.role})")

            content = msg.content
            # Handle content as TextContent or ImageContent per MCP spec
            text = _extract_content_text(content)
            if text:
                output.append(text)
            output.append("")

        return "\n".join(output)
    except MCPInterruptedError:
        return "MCP operation interrupted. The server is still running."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to get prompt '{name}' from {server_name}: {error}")
        return f"Error getting prompt: {error}"


# Roots functions - client-side configuration for MCP servers


def list_mcp_roots(server_name: str | None = None) -> str:
    """
    List configured roots for MCP servers.

    Roots define operational boundaries (directories, URIs) that servers can access.
    They are advisory, helping servers understand the workspace context.

    Args:
        server_name: Optional server name. If provided, lists roots for that server only.
                     If None, lists roots for all loaded servers.

    Returns:
        Formatted list of configured roots
    """
    if server_name:
        client = _get_mcp_client(server_name)
        if not client:
            return f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."

        roots = client.get_roots()
        if not roots:
            return f"No roots configured for server '{server_name}'."

        output = [f"# Roots for {server_name}\n"]
        output.extend(
            f"- **{root.name or '(unnamed)'}**: `{root.uri}`" for root in roots
        )
        return "\n".join(output)
    # List roots for all loaded servers
    all_clients = {**_mcp_clients, **_dynamic_servers}
    if not all_clients:
        return "No MCP servers loaded."

    output = ["# Configured Roots\n"]
    for name, client in all_clients.items():
        roots = client.get_roots()
        output.append(f"## {name}")
        if roots:
            for root in roots:
                output.append(f"- **{root.name or '(unnamed)'}**: `{root.uri}`")
        else:
            output.append("_No roots configured_")
        output.append("")
    return "\n".join(output)


def add_mcp_root(server_name: str, uri: str, name: str | None = None) -> str:
    """
    Add a root to an MCP server.

    Roots tell servers what directories or URIs they can operate on.
    After adding, the server is notified of the change.

    Args:
        server_name: Name of the loaded MCP server
        uri: URI of the root (e.g., 'file:///path/to/project')
        name: Optional human-readable name for the root

    Returns:
        Success message or error
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    try:
        added = client.add_root(uri, name)
        if added:
            return f"Added root '{name or uri}' to server '{server_name}'."
        return f"Root '{uri}' already exists for server '{server_name}'."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to add root to {server_name}: {error}")
        return f"Error adding root: {error}"


def remove_mcp_root(server_name: str, uri: str) -> str:
    """
    Remove a root from an MCP server.

    After removing, the server is notified of the change.

    Args:
        server_name: Name of the loaded MCP server
        uri: URI of the root to remove

    Returns:
        Success message or error
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    try:
        removed = client.remove_root(uri)
        if removed:
            return f"Removed root '{uri}' from server '{server_name}'."
        return f"Root '{uri}' not found in server '{server_name}'."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to remove root from {server_name}: {error}")
        return f"Error removing root: {error}"


# Elicitation support functions


def _mcp_params_to_elicitation_request(
    params: mcp_types.ElicitRequestParams,
    server_name: str,
) -> ElicitationRequest:
    """Convert MCP ElicitRequestParams to gptme's ElicitationRequest.

    Maps MCP's JSON Schema-based requestedSchema to gptme's FormField-based
    form elicitation, allowing MCP servers to use the shared elicitation UI.

    Handles both MCP elicitation param types:
    - ElicitRequestFormParams (has requestedSchema)
    - ElicitRequestURLParams (has url, no schema)
    """
    from ..hooks.elicitation import ElicitationRequest, FormField

    prompt = f"MCP Server '{server_name}': {params.message}"

    # URL-mode params don't have a schema — treat as text
    schema = getattr(params, "requestedSchema", None)

    # If no schema, treat as simple text input
    if not schema or "properties" not in schema:
        return ElicitationRequest(type="text", prompt=prompt)

    # Convert JSON Schema properties to FormFields
    properties = schema.get("properties", {})
    required_fields = schema.get("required", [])
    fields: list[FormField] = []

    for field_name, field_info in properties.items():
        json_type = field_info.get("type", "string")
        field_desc = field_info.get("description", field_name)
        field_default = field_info.get("default")

        # Map JSON Schema types to FormField types
        form_type: Literal["text", "boolean", "number"]
        if json_type == "boolean":
            form_type = "boolean"
        elif json_type in ("integer", "number"):
            form_type = "number"
        else:
            form_type = "text"

        fields.append(
            FormField(
                name=field_name,
                prompt=field_desc,
                type=form_type,
                required=field_name in required_fields,
                default=str(field_default) if field_default is not None else None,
            )
        )

    return ElicitationRequest(type="form", prompt=prompt, fields=fields)


def _elicitation_response_to_mcp_result(
    response: ElicitationResponse,
) -> mcp_types.ElicitResult:
    """Convert gptme's ElicitationResponse to MCP's ElicitResult."""
    import mcp.types as mcp_types

    if response.cancelled:
        return mcp_types.ElicitResult(action="cancel", content=None)

    if response.value is None:
        return mcp_types.ElicitResult(action="decline", content=None)

    # For form responses, the value is a JSON string of field values
    try:
        content = json.loads(response.value)
        if isinstance(content, dict):
            return mcp_types.ElicitResult(action="accept", content=content)
    except (json.JSONDecodeError, TypeError):
        pass

    # For simple text responses, wrap in a content dict
    return mcp_types.ElicitResult(action="accept", content={"value": response.value})


def _create_elicitation_handler(server_name: str):
    """Create an elicitation callback for a server using the shared hook system.

    Uses gptme's unified elicitation system (hooks/elicitation.py) so MCP
    servers get the same rich input UI as native gptme elicitation. When
    WebUI support is added, MCP servers get it automatically.

    Returns an async callable compatible with MCPClient's elicitation_callback.
    """

    async def elicitation_callback(
        params: mcp_types.ElicitRequestParams,
    ) -> mcp_types.ElicitResult | mcp_types.ErrorData:
        """Handle elicitation request from MCP server via shared hook system."""
        import mcp.types as mcp_types

        from ..hooks.elicitation import elicit

        logger.info(f"Elicitation request from {server_name}: {params.message}")

        try:
            request = _mcp_params_to_elicitation_request(params, server_name)
            response = elicit(request)
            return _elicitation_response_to_mcp_result(response)
        except Exception as e:
            logger.error(
                f"Elicitation error for {server_name}: {_scrub_error(e, server_name)}"
            )
            return mcp_types.ErrorData(code=-32000, message=str(e))

    return elicitation_callback


def enable_mcp_elicitation(server_name: str) -> str:
    """
    Enable elicitation support for an MCP server.

    When enabled, the server can request user input during operations.
    A CLI-based handler prompts the user for input when requests come in.

    Args:
        server_name: Name of the loaded MCP server

    Returns:
        Success message or error
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    try:
        callback = _create_elicitation_handler(server_name)
        client.set_elicitation_callback(callback)
        return f"Elicitation enabled for server '{server_name}'. Server can now request user input."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to enable elicitation for {server_name}: {error}")
        return f"Error enabling elicitation: {error}"


def disable_mcp_elicitation(server_name: str) -> str:
    """
    Disable elicitation support for an MCP server.

    Args:
        server_name: Name of the loaded MCP server

    Returns:
        Success message or error
    """
    client = _get_mcp_client(server_name)
    if not client:
        return (
            f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."
        )

    try:
        client.set_elicitation_callback(None)
        return f"Elicitation disabled for server '{server_name}'."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to disable elicitation for {server_name}: {error}")
        return f"Error disabling elicitation: {error}"


def get_mcp_elicitation_status(server_name: str | None = None) -> str:
    """
    Get elicitation status for MCP servers.

    Args:
        server_name: Optional server name. If provided, shows status for that server.
                     If None, shows status for all loaded servers.

    Returns:
        Formatted elicitation status
    """
    if server_name:
        client = _get_mcp_client(server_name)
        if not client:
            return f"Server '{server_name}' is not loaded."

        enabled = client.has_elicitation_callback()
        status = "✅ Enabled" if enabled else "❌ Disabled"
        return f"Elicitation for '{server_name}': {status}"
    # Show status for all loaded servers
    all_clients = {**_mcp_clients, **_dynamic_servers}
    if not all_clients:
        return "No MCP servers loaded."

    output = ["# Elicitation Status\n"]
    for name, client in all_clients.items():
        enabled = client.has_elicitation_callback()
        status = "✅ Enabled" if enabled else "❌ Disabled"
        output.append(f"- **{name}**: {status}")
    return "\n".join(output)
