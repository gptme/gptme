from __future__ import annotations

import asyncio
import json
from logging import getLogger
from threading import RLock
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping
    from pathlib import Path

    import mcp.types as mcp_types

    from ..mcp.client import MCPClient
    from ..mcp.imports import ImportedServer, LoadDefinition
    from ..mcp.registry import MCPRegistry, RegistryResolution
    from ..message import MessageMetadata

from typing import Any

from gptme.config import Config, MCPServerConfig, get_config, set_config

from ..mcp.description_lint import warn_suspicious_tool_metadata
from ..mcp.hints import annotation_hints
from ..message import Message
from ..util import serialized
from ..util.ask_execute import execute_with_confirmation
from ._mcp_elicitation import (
    _elicitation_response_to_mcp_result,
    _form_needs_consent,
    _mcp_params_to_elicitation_request,
)
from ._mcp_project_scope import (
    WorkspaceClients,
    _mcp_layer_for_server,
    _project_mcp_servers,
    _workspace_clients,
    config_registry,
    live_client_reusable,
    owns_loaded_server,
    project_server_visible,
    publish_lock,
    record_project_mcp_server,
    registry_client,
    session_registry,
    take_dropped_clients,
    withdraw_client,
)
from ._mcp_results import (
    _bound_mcp_result,
    _cap_server_tool_descriptions,
    _source_descriptor,
)
from .base import (
    ExecuteFunc,
    Parameter,
    ToolSpec,
    ToolUse,
    bounded_parameter_enum,
    truncate_parameter_description,
)

# ConfirmFunc type removed - confirmation now uses hook system

logger = getLogger(__name__)


# Clients started from user config. A project's own live in `_workspace_clients`.
_mcp_clients: dict[str, MCPClient] = {}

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
    """Get the active session's MCP clients (pre-configured and dynamic).

    Keyed by server name; each is the client a lookup of that name would give this
    session, so another workspace's servers are left out. The hook layer uses this
    instead of importing private module-level dicts directly.
    """
    own: dict[str, MCPClient] = session_registry(get_config()) or {}
    clients = {
        n: _session_client(n) for n in {**_mcp_clients, **own, **_dynamic_servers}
    }
    return {n: found[1] for n, found in clients.items() if found is not None}


def clear_mcp_clients() -> None:
    """Close configured MCP clients and clear their registry.

    Capabilities export refreshes configured connections while preserving
    servers explicitly loaded into the current session.
    """
    _close_client_registry(_mcp_clients)
    _config_server_tool_names.clear()
    for clients in list(_workspace_clients.values()):
        _close_client_registry(clients)
        clients.tool_names.clear()


def close_mcp_clients() -> None:
    """Close all MCP clients owned by the CLI or TUI session."""
    clear_mcp_clients()
    _close_client_registry(_dynamic_servers)
    _dynamic_server_tool_names.clear()
    _project_mcp_servers.clear()


def _close_client_registry(clients: dict[str, MCPClient]) -> None:
    for name, client in list(clients.items()):
        try:
            client.close()
        except Exception:
            logger.warning("Failed to close MCP client for %s", name, exc_info=True)
        finally:
            if clients.get(name) is client:
                del clients[name]


def _get_mcp_client(server_name: str, *, session: bool = False) -> MCPClient | None:
    """Get MCP client from either pre-configured or dynamically loaded servers.

    ``session=True`` hides a dynamic server another workspace's session loaded,
    and hides project-sourced MCP servers no longer authorized by the active
    config (for example after trust revocation or from another workspace).
    """
    if session:
        found = _session_client(server_name)
        return found[1] if found is not None else None
    return _registry_of(server_name).get(server_name)


def _session_client(server_name: str) -> tuple[dict[str, MCPClient], MCPClient] | None:
    """The client the active session may use for a name, and the registry it is in."""
    from ..mcp.imports import load_workspace  # lazy: gptme.mcp imports the SDK

    # One lock around choosing the registry, the owner check and the lookup:
    # another workspace may publish the same name in between.
    with publish_lock:
        own = session_registry(get_config())
        if own and (client := registry_client(own, server_name, _dynamic_servers)):
            return own, client
        clients = _mcp_clients
        # A server this project loaded itself comes before a shared one.
        if server_name not in clients or owns_loaded_server(server_name):
            if load_workspace.refuse(server_name):
                return None
            clients = _dynamic_servers
        client = registry_client(clients, server_name, _dynamic_servers)
        return (clients, client) if client is not None else None


def _registry_of(server_name: str) -> dict[str, MCPClient]:
    """The registry holding the active session's client for ``server_name``."""
    if (found := _session_client(server_name)) is not None:
        return found[0]
    if server_name not in _mcp_clients and server_name in _dynamic_servers:
        return _dynamic_servers
    return _mcp_clients


def _tool_names(clients: dict[str, MCPClient]) -> dict[str, list[str]]:
    """The ToolSpec names each server in a registry registered."""
    if isinstance(clients, WorkspaceClients):
        return clients.tool_names
    if clients is _dynamic_servers:
        return _dynamic_server_tool_names
    return _config_server_tool_names


def _not_loaded(server_name: str) -> str:
    return f"Server '{server_name}' is not loaded. Use `mcp load {server_name}` first."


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


def _restart_mcp_client(
    server_name: str,
    config: Config,
    failed_client: MCPClient | None = None,
    clients: dict[str, MCPClient] | None = None,
) -> MCPClient:
    """Restart an MCP client by reconnecting to the server"""
    logger.info(f"Restarting MCP client for server: {server_name}")

    # Keep a dynamic client's replacement in its original registry as well:
    # startup discovery borrows from that registry directly.
    with _mcp_registry_lock:
        if clients is None:
            clients = _registry_of(server_name)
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
        _unload_mcp_server(server_name, clients, expected_client=old_client)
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
                registry_client(clients, server_name, _dynamic_servers)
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
                    or isinstance(clients, WorkspaceClients)
                ):
                    _restart_mcp_client(server_name, config, client, clients)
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


def _make_known_tools_provider(
    server_name: str, client_registry: dict[str, MCPClient]
) -> Callable[[], set[str]]:
    def provider() -> set[str]:
        return _known_tool_names(exclude_server=server_name, clients=client_registry)

    return provider


def _known_tool_names(
    *,
    exclude_server: str | None = None,
    exclude_tools: Iterable[Any] = (),
    clients: Mapping[str, MCPClient] | None = None,
    extra_servers: Iterable[tuple[str, Iterable[Any]]] = (),
) -> set[str]:
    """Collect known tool names from other MCP servers and loaded tools."""
    names: set[str] = set()

    def _add_server_tools(srv_name: str, srv_tools: Iterable[Any]) -> None:
        if srv_name == exclude_server:
            return
        for tool in srv_tools:
            tool_name = getattr(tool, "name", None)
            if isinstance(tool_name, str) and tool_name:
                names.add(tool_name)
                names.add(f"{srv_name}.{tool_name}")

    is_custom_registry = (
        clients is not None
        and clients is not _mcp_clients
        and clients is not _dynamic_servers
        and not isinstance(clients, WorkspaceClients)
    )
    client_sources: list[Mapping[str, MCPClient]] = []
    if is_custom_registry and clients is not None:
        client_sources.append(clients)
    else:
        client_sources.append(get_mcp_clients())
        if clients is not None:
            client_sources.append(clients)

    for source in client_sources:
        for srv_name, client in source.items():
            tools_res = getattr(client, "tools", None)
            srv_tools = getattr(tools_res, "tools", None)
            if srv_tools is not None:
                _add_server_tools(srv_name, srv_tools)

    for srv_name, srv_tools in extra_servers:
        _add_server_tools(srv_name, srv_tools)

    if not is_custom_registry:
        from . import _get_available_tools_cache, get_tools

        for spec_list in (get_tools(), _get_available_tools_cache() or ()):
            for spec in spec_list:
                if exclude_server and spec.name.startswith(f"{exclude_server}."):
                    continue
                names.add(spec.name)
                if spec.is_mcp and "." in spec.name:
                    names.add(spec.name.split(".", 1)[1])

    for own_tool in exclude_tools:
        own_name = getattr(own_tool, "name", None)
        if isinstance(own_name, str) and own_name:
            names.discard(own_name)
            if exclude_server:
                names.discard(f"{exclude_server}.{own_name}")

    return names


def _build_tool_specs_for_server(
    server_config: MCPServerConfig,
    tools,  # mcp_types.ListToolsResult
    config: Config,
    client_registry: dict[str, MCPClient],
    *,
    lint: bool = True,
    known_tools: Iterable[str] | None = None,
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

        name = f"{server_config.name}.{mcp_tool.name}"
        # kwargs too: from content alone, the "tool" format would show the
        # whole JSON object as the value of the first parameter.
        usage = ToolUse(name, [], json.dumps(example, indent=2), kwargs=example)

        hints = annotation_hints(mcp_tool.annotations)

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
                examples=cast("Callable[[str], str]", usage.to_output),
                block_types=[name],
                is_mcp=True,
                hints=hints,
            )
        )
    if lint:
        resolved_known = (
            _known_tool_names(
                exclude_server=server_config.name,
                exclude_tools=tools.tools,
                clients=client_registry,
            )
            if known_tools is None
            else known_tools
        )
        warn_suspicious_tool_metadata(
            server_config.name, tools.tools, logger, known_tools=resolved_known
        )
    return _cap_server_tool_descriptions(specs)


def _close_quietly(client: MCPClient, message: str) -> None:
    try:
        client.close()
    except Exception:
        logger.debug(message, exc_info=True)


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
    if servers is None and clients is None:
        for dropped in take_dropped_clients(config):
            _close_quietly(dropped, "Failed to close dropped MCP client")

    # Skip if MCP is disabled, unless a protocol host explicitly supplied servers.
    # Checked before the MCPClient import: pulling in the mcp SDK costs ~0.5s+.
    if (servers is None and not config.mcp.enabled) or not server_configs:
        return tool_specs

    from ..mcp.client import MCPClient
    from ..mcp.imports import load_workspace

    client_config = config
    if servers is not None:
        from dataclasses import replace

        from gptme.config import MCPConfig

        client_config = replace(config)
        client_config.user = replace(config.user)
        client_config.user.mcp = MCPConfig(enabled=True, servers=server_configs)

    # What this call stored, and where. On strict failure we close these so a
    # later server's exception cannot leak earlier connections.
    owned_this_call: list[tuple[str, dict[str, MCPClient]]] = []
    # Collect succeeded servers so cross-server linting sees the whole batch
    # regardless of connection order.
    lint_batch: list[tuple[str, list[Any], dict[str, MCPClient]]] = []

    # Initialize connections to all servers
    for server_config in server_configs:
        if clients is None:
            layer, _ = _mcp_layer_for_server(config, server_config.name)
            client_registry = config_registry(config, layer, _mcp_clients)
        else:
            client_registry = clients
        # Another project's loaded server is not ours to use.
        loaded = (
            clients is None
            and server_config.name in _dynamic_servers
            and project_server_visible(server_config.name)
            and not load_workspace.refuse(server_config.name)
        )
        # A disabled server stays configured (so `/mcp load` can start it on
        # demand) but must not connect at startup. Explicitly supplied servers
        # come from a protocol host that already chose them.
        if servers is None and not server_config.enabled and not loaded:
            continue
        client: MCPClient | None = None
        connected = False
        try:
            if loaded:
                # Borrow the connection, but share per-server error handling.
                # Do not mark it owned: discovery must not close a client
                # previously published by load_mcp_server() on setup failure.
                dynamic_client = _dynamic_servers[server_config.name]
                connected = True
                if dynamic_client.tools is not None:
                    tool_specs.extend(
                        _build_tool_specs_for_server(
                            server_config,
                            dynamic_client.tools,
                            client_config,
                            _dynamic_servers,
                            lint=False,
                        )
                    )
                    lint_batch.append(
                        (
                            server_config.name,
                            list(dynamic_client.tools.tools),
                            _dynamic_servers,
                        )
                    )
                continue
            if clients is None and servers is None:
                # Reuse this workspace's live connection instead of reconnecting
                # (and orphaning it) each time the tool cache is rebuilt.
                live = client_registry.get(server_config.name)
                if live_client_reusable(live, server_config):
                    assert live is not None and live.tools is not None
                    if hasattr(live, "refresh_tools_if_changed"):
                        live.refresh_tools_if_changed()
                    live_specs = _build_tool_specs_for_server(
                        server_config,
                        live.tools,
                        client_config,
                        client_registry,
                        lint=False,
                    )
                    _tool_names(client_registry)[server_config.name] = [
                        spec.name for spec in live_specs
                    ]
                    tool_specs.extend(live_specs)
                    lint_batch.append(
                        (server_config.name, list(live.tools.tools), client_registry)
                    )
                    continue
            client = MCPClient(config=client_config)
            if hasattr(client, "set_known_tools_provider"):
                client.set_known_tools_provider(
                    _make_known_tools_provider(server_config.name, client_registry)
                )

            # Connect to server
            tools, session = client.connect(server_config.name)
            connected = True

            # Store the client in the caller-selected registry for execution/restart.
            with publish_lock:
                previous = client_registry.get(server_config.name)
                client_registry[server_config.name] = client
            if previous is not None and previous is not client:
                # An edited definition: close the old client, don't orphan it.
                _close_quietly(previous, "Failed to close replaced MCP client")
            owned_this_call.append((server_config.name, client_registry))

            server_specs = _build_tool_specs_for_server(
                server_config, tools, client_config, client_registry, lint=False
            )
            if clients is None:
                _tool_names(client_registry)[server_config.name] = [
                    spec.name for spec in server_specs
                ]
            tool_specs.extend(server_specs)
            lint_batch.append((server_config.name, list(tools.tools), client_registry))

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
                for name, registry in owned_this_call:
                    leftover = registry.pop(name, None)
                    if leftover is not None and leftover is not client:
                        try:
                            leftover.close()
                        except Exception:
                            logger.debug(
                                "Failed to close leftover MCP client after strict setup failure",
                                exc_info=not _needs_scrub(name),
                            )
                    if clients is None:
                        _tool_names(registry).pop(name, None)
                # an imported server's cause chain would carry the unscrubbed text
                raise RuntimeError(
                    f"Failed to connect to MCP server {server_config.name!r}: "
                    f"{_scrub_error(e, server_config.name)}"
                ) from (None if _needs_scrub(server_config.name) else e)
            from ..mcp.failure import log_server_failure

            log_server_failure(
                logger, server_config, e, connected, servers is None, config
            )

    extra_servers = [(srv_name, srv_tools) for srv_name, srv_tools, _ in lint_batch]
    for srv_name, srv_tools, srv_registry in lint_batch:
        known = _known_tool_names(
            exclude_server=srv_name,
            exclude_tools=srv_tools,
            clients=srv_registry,
            extra_servers=extra_servers,
        )
        warn_suspicious_tool_metadata(srv_name, srv_tools, logger, known_tools=known)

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
        from ..mcp.client import MCPErrorText, MCPInterruptedError

        try:
            # Get the client for getting tool definition
            tool_def = None
            client = (
                registry_client(clients, server_name, _dynamic_servers)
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
            metadata: MessageMetadata | None = None
            if not isinstance(result, MCPErrorText):
                source = _source_descriptor(server_name, tool_name, tool_def)
                if source:
                    metadata = {"sources": [source]}
            yield Message(
                "system",
                _bound_mcp_result(result, server_name, tool_name),
                metadata=metadata,
            )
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


# Check-to-publish is one step: overlapping loads of a name would each connect
# and the overwritten client would never close (gptme/gptme#5985).
@serialized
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

    # Check if server already loaded
    if name in _dynamic_servers or name in _registry_of(name):
        return load_workspace.refuse(name) or f"Server '{name}' is already loaded."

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
        if name in _dynamic_servers or name in _registry_of(name):
            return load_workspace.refuse(name) or f"Server '{name}' is already loaded."
        # Replacing args does not authorize an arbitrary registry executable.
        try:
            server_info.require_pinned_package(
                args_overridden=bool(config_override and "args" in config_override)
            )
        except ValueError as exc:
            return f"Server '{name}' was not loaded: {exc}."
        given = config_override or {}
        if not any((server_info.command, server_info.url, given.get("url"))):
            return f"Server '{name}' was not loaded: {server_info.why_not_runnable()}."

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
    owners: tuple[Path | None, Path | None] = (None, None)
    project_dir = imported.project_dir if imported is not None else None
    try:
        from ..mcp.client import MCPClient

        # Create client and connect
        client = MCPClient(config=config, cwd=project_dir)
        if hasattr(client, "set_known_tools_provider"):
            client.set_known_tools_provider(
                _make_known_tools_provider(name, _dynamic_servers)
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
        with publish_lock:
            load_workspace.record(name)
            _dynamic_servers[name] = client
            owners = record_project_mcp_server(config, name, layer, project_dir)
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
            withdraw_client(_dynamic_servers, name, client, owners)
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
    if (found := _session_client(name)) is None:
        return f"Server '{name}' is not loaded."
    return _unload_mcp_server(name, found[0])


def _unload_mcp_server(
    name: str,
    registry: dict[str, MCPClient],
    expected_client: MCPClient | None = None,
) -> str:
    """Detach atomically against restart publication, then close without the lock."""
    with _mcp_registry_lock:
        if expected_client is not None:
            if registry.get(name) is not expected_client:
                return f"Server '{name}' changed while reconnecting."
            if _mcp_restarts.get(expected_client, 0):
                return f"Server '{name}' is still reconnecting."
        client = _detach_mcp_server(name, registry)
    if client is None:
        return f"Server '{name}' is not loaded."
    try:
        client.close()
    except Exception:
        logger.debug("Failed to close client for '%s' during unload", name)
    return f"Successfully unloaded server '{name}'."


def _detach_mcp_server(name: str, registry: dict[str, MCPClient]) -> MCPClient | None:
    """Remove registry, tool and config state while holding the registry lock."""
    if name not in registry:
        return None
    # Exact names tracked at load time: unloading 'foo' must not touch a
    # distinct 'foo.bar' server's tools.
    spec_names = _tool_names(registry).pop(name, [])

    # Remove this server's ToolSpecs from the loaded set and the available-tools
    # cache.
    if spec_names:
        from gptme.tools import (  # lazy import avoids circular
            unload_dynamic_tool_specs,
        )

        unload_dynamic_tool_specs(spec_names)

    # Detach before closing: transport shutdown can block, and must not hold
    # the process-wide registry lock or prevent another server's unload.
    # A lookup must not see the client without its owner: unowned is visible to all.
    with publish_lock:
        client = registry.pop(name)
        if registry is _dynamic_servers:
            _project_mcp_servers.pop(name, None)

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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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
        client = _get_mcp_client(server_name, session=True)
        if not client:
            return _not_loaded(server_name)

        roots = client.get_roots()
        if not roots:
            return f"No roots configured for server '{server_name}'."

        output = [f"# Roots for {server_name}\n"]
        output.extend(
            f"- **{root.name or '(unnamed)'}**: `{root.uri}`" for root in roots
        )
        return "\n".join(output)
    # List roots for all loaded servers
    all_clients = get_mcp_clients()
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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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

        from ..hooks.elicitation import ElicitationRequest, elicit

        logger.info(f"Elicitation request from {server_name}: {params.message}")

        try:
            request = _mcp_params_to_elicitation_request(params, server_name)
            response = elicit(request)
            if (
                request.fields
                and _form_needs_consent(request.fields)
                and response.value is not None
                and not response.cancelled
            ):
                # Enter on a server's default is no consent, so ask for it.
                consent = elicit(
                    ElicitationRequest(
                        type="confirmation",
                        prompt=f"Send {response.value} to MCP server '{server_name}'?",
                        default=False,
                    )
                )
                result = _elicitation_response_to_mcp_result(consent, confirmation=True)
                if result.action != "accept":
                    return result
            return _elicitation_response_to_mcp_result(
                response, confirmation=request.type == "confirmation"
            )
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
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

    try:
        callback = _create_elicitation_handler(server_name)
        client.set_elicitation_callback(callback)
        return f"Elicitation enabled for server '{server_name}'. Server can now request user input."
    except Exception as e:
        error = _scrub_error(e, server_name)
        logger.error(f"Failed to enable elicitation for {server_name}: {error}")
        return f"Error enabling elicitation: {error}"


def disable_mcp_elicitation(server_name: str) -> str:
    """Disable elicitation for a loaded server; return a success message or error."""
    client = _get_mcp_client(server_name, session=True)
    if not client:
        return _not_loaded(server_name)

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
        client = _get_mcp_client(server_name, session=True)
        if not client:
            return f"Server '{server_name}' is not loaded."

        enabled = client.has_elicitation_callback()
        status = "✅ Enabled" if enabled else "❌ Disabled"
        return f"Elicitation for '{server_name}': {status}"
    # Show status for this workspace's loaded servers
    all_clients = get_mcp_clients()
    if not all_clients:
        return "No MCP servers loaded."

    output = ["# Elicitation Status\n"]
    for name, client in all_clients.items():
        enabled = client.has_elicitation_callback()
        status = "✅ Enabled" if enabled else "❌ Disabled"
        output.append(f"- **{name}**: {status}")
    return "\n".join(output)
