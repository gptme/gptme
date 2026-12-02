"""
MCP server discovery and management tool.

Allows searching for MCP servers in registries and dynamically loading/unloading them.

Available Commands:

- ``/mcp search [query]`` - Search for MCP servers across all registries
- ``/mcp info <server-name>`` - Get detailed information about a specific server
- ``/mcp load <server-name> [config-json]`` - Dynamically load an MCP server into the current session
- ``/mcp unload <server-name>`` - Unload a previously loaded MCP server
- ``/mcp list`` - List all currently configured and loaded MCP servers

The search command queries the Official MCP Registry (registry.modelcontextprotocol.io).
Once loaded, server tools are available as ``<server-name>.<tool-name>``.
"""

import json
from collections.abc import Generator
from logging import getLogger
from typing import cast

from ..hooks import confirm
from ..hooks.confirm import ConfirmAction, get_confirmation
from ..message import Message
from .base import (
    Parameter,
    ToolFormat,
    ToolSpec,
    ToolUse,
    get_current_tool_use,
)
from .mcp_adapter import (
    add_mcp_root,
    disable_mcp_elicitation,
    enable_mcp_elicitation,
    get_mcp_elicitation_status,
    get_mcp_prompt,
    get_mcp_server_info,
    list_loaded_servers,
    list_mcp_prompts,
    list_mcp_resource_templates,
    list_mcp_resources,
    list_mcp_roots,
    load_mcp_server,
    read_mcp_resource,
    remove_mcp_root,
    search_mcp_servers,
    unload_mcp_server,
)

logger = getLogger(__name__)


def _get_local_server_info(name: str) -> str | None:
    """Get info about a locally configured server, or None if not found.

    Returns formatted info string if server is configured locally, None otherwise.
    """
    from ..config import get_config
    from ..mcp.display import redact_url
    from ..mcp.imports import (
        find_imported_server,
        imported_source,
        url_origin,
        was_imported,
    )

    config = get_config()
    local_server = next((s for s in config.mcp.servers if s.name == name), None)
    origin = "configured locally"
    # Imported command/args can hold credentials expanded from the environment
    # (``/bin/run --token=${TOKEN}``), and this text is saved in the
    # conversation, so hide the values, both before and after the server is
    # loaded. The approval prompt shows the definition as written.
    hide_imported = was_imported(name)
    if source := imported_source(name):
        origin = f"loaded from {source}"

    if not local_server:
        imported = find_imported_server(config, name)
        if imported is None:
            return None
        local_server = imported.config
        origin = f"from {imported.source}, not started; `/mcp load {name}` starts it"
        hide_imported = True

    result = f"# {local_server.name} ({origin})\n\n"
    result += f"**Type:** {'HTTP' if local_server.is_http else 'stdio'}\n"
    result += f"**Enabled:** {'Yes' if local_server.enabled else 'No'}\n\n"

    if local_server.is_http:
        url = (
            url_origin(local_server.url)
            if hide_imported
            else redact_url(local_server.url)
        )
        result += f"**URL:** {url}\n"
        if local_server.headers:
            result += f"**Headers:** {len(local_server.headers)} configured\n"
    else:
        if hide_imported:
            result += "**Command:** (hidden)\n"
        else:
            result += f"**Command:** {local_server.command}\n"
        if local_server.args:
            if hide_imported:
                result += f"**Args:** {len(local_server.args)} (hidden)\n"
            else:
                result += f"**Args:** {', '.join(local_server.args)}\n"

    return result


def _load_server_with_approval(name: str, config_override: dict | None) -> str:
    """Load a server, granting lasting project trust only to a person.

    Both the tool-block path (``execute_mcp``) and the direct command entry
    point (``_cmd_mcp_load``) go through here so neither can save an approval
    that a non-interactive auto-confirm fabricated.
    """
    from ..config import get_config
    from ..mcp.imports import (
        approve_project_server,
        describe_project_server,
        find_imported_server,
        project_server_trusted,
    )

    question = f"Load MCP server '{name}'?"
    config = get_config()
    repo_server = None
    if not any(s.name == name for s in config.mcp.servers):
        repo_server = find_imported_server(config, name)
    if repo_server is not None and repo_server.project_entry is not None:
        # A repository wrote this definition: show what it runs.
        question = (
            f"Load MCP server '{name}' from a project .mcp.json?\n"
            f"{describe_project_server(repo_server)}"
        )
    # ``get_confirmation`` short-circuits to an unattributed auto-confirm when
    # there is no current ToolUse in context, so it would never consult an
    # interactive hook. The tool-block path sets that context, but a direct
    # entry point (``_cmd_mcp_load``) may not: supply a synthetic ToolUse so a
    # person can still approve, while the no-hook/auto-confirm default keeps
    # ``is_human`` false and cannot grant lasting trust.
    confirmation = get_confirmation(
        tool_use=get_current_tool_use() or ToolUse("mcp", [], f"load {name}"),
        preview=question,
    )
    if confirmation.action != ConfirmAction.CONFIRM:
        return "Cancelled"
    if repo_server is not None and not project_server_trusted(config, repo_server):
        # Saving the approval is a lasting decision, so it needs a person.
        # confirm() returns True with nobody asked in non-interactive and
        # auto-confirm modes, and a model can emit ``mcp load`` itself:
        # auto-confirming must not grant a repo server permanent trust that
        # later runs inherit.
        if not confirmation.is_human:
            return (
                f"Server '{name}' comes from a project .mcp.json and has "
                "not been approved in gptme. Approving it here would save "
                "a lasting trust decision nobody reviewed. Run `/mcp "
                "load` in an interactive session, or `gptme-util mcp "
                "test`, to review and approve it."
            )
        approve_project_server(config, repo_server)
    return load_mcp_server(name, config_override)


def execute_mcp(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Execute MCP management commands."""
    if code is None and kwargs:
        code = kwargs.get("command")
    if not code:
        yield Message("system", "No command provided")
        return

    try:
        # Parse command and arguments
        lines = code.strip().split("\n")
        command = lines[0].strip()

        # Get additional arguments if provided
        command_args = {}
        if len(lines) > 1:
            # Try to parse as JSON
            try:
                command_args = json.loads("\n".join(lines[1:]))
            except json.JSONDecodeError:
                pass

        if command.startswith("search"):
            # search [query] [--registry=all] [--limit=10]
            parts = command.split(maxsplit=1)
            query = parts[1] if len(parts) > 1 else ""
            registry = command_args.get("registry", "all")
            limit = int(command_args.get("limit", "10"))

            result = search_mcp_servers(query, registry, limit)
            yield Message("system", result)

        elif command.startswith("info"):
            # info <server-name>
            parts = command.split()
            if len(parts) < 2:
                yield Message("system", "Usage: info <server-name>")
                return

            name = parts[1]

            # First check if server is configured locally
            local_info = _get_local_server_info(name)

            if local_info:
                yield Message("system", local_info)
            else:
                # Not found locally, search registries
                result = get_mcp_server_info(name)
                if "not found" in result.lower():
                    result = f"Server '{name}' not configured locally.\n\n" + result
                yield Message("system", result)

        elif command.startswith("load"):
            # load <server-name> [config-override]
            parts = command.split()
            if len(parts) < 2:
                yield Message("system", "Usage: load <server-name> [config-override]")
                return

            yield Message(
                "system",
                _load_server_with_approval(parts[1], command_args or None),
            )

        elif command.startswith("unload"):
            # unload <server-name>
            parts = command.split()
            if len(parts) < 2:
                yield Message("system", "Usage: unload <server-name>")
                return

            name = parts[1]

            # Ask for confirmation
            if not confirm(f"Unload MCP server '{name}'?"):
                yield Message("system", "Cancelled")
                return

            result = unload_mcp_server(name)
            yield Message("system", result)

        elif command == "list":
            # list
            result = list_loaded_servers()
            yield Message("system", result)

        elif command.startswith("resources list"):
            # resources list <server-name>
            parts = command.split()
            if len(parts) < 3:
                yield Message("system", "Usage: resources list <server-name>")
                return

            server_name = parts[2]
            result = list_mcp_resources(server_name)
            yield Message("system", result)

        elif command.startswith("resources read"):
            # resources read <server-name> <uri>
            parts = command.split(maxsplit=3)
            if len(parts) < 4:
                yield Message("system", "Usage: resources read <server-name> <uri>")
                return

            server_name = parts[2]
            uri = parts[3]
            result = read_mcp_resource(server_name, uri)
            yield Message("system", result)

        elif command.startswith("templates list"):
            # templates list <server-name>
            parts = command.split()
            if len(parts) < 3:
                yield Message("system", "Usage: templates list <server-name>")
                return

            server_name = parts[2]
            result = list_mcp_resource_templates(server_name)
            yield Message("system", result)

        elif command.startswith("prompts list"):
            # prompts list <server-name>
            parts = command.split()
            if len(parts) < 3:
                yield Message("system", "Usage: prompts list <server-name>")
                return

            server_name = parts[2]
            result = list_mcp_prompts(server_name)
            yield Message("system", result)

        elif command.startswith("prompts get"):
            # prompts get <server-name> <prompt-name> [arguments-json]
            parts = command.split(maxsplit=4)
            if len(parts) < 4:
                yield Message(
                    "system",
                    "Usage: prompts get <server-name> <prompt-name> [arguments-json]",
                )
                return

            server_name = parts[2]
            prompt_name = parts[3]
            arguments = None
            if len(parts) > 4:
                try:
                    arguments = json.loads(parts[4])
                except json.JSONDecodeError as e:
                    yield Message("system", f"Invalid JSON arguments: {e}")
                    return

            result = get_mcp_prompt(server_name, prompt_name, arguments)
            yield Message("system", result)

        elif command.startswith("roots list"):
            # roots list [server-name]
            parts = command.split()
            roots_server_name = parts[2] if len(parts) > 2 else None
            result = list_mcp_roots(roots_server_name)
            yield Message("system", result)

        elif command.startswith("roots add"):
            # roots add <server-name> <uri> [name]
            parts = command.split(maxsplit=4)
            if len(parts) < 4:
                yield Message("system", "Usage: roots add <server-name> <uri> [name]")
                return

            add_server_name = parts[2]
            add_uri = parts[3]
            add_name = parts[4] if len(parts) > 4 else None
            result = add_mcp_root(add_server_name, add_uri, add_name)
            yield Message("system", result)

        elif command.startswith("roots remove"):
            # roots remove <server-name> <uri>
            parts = command.split()
            if len(parts) < 4:
                yield Message("system", "Usage: roots remove <server-name> <uri>")
                return

            remove_server_name = parts[2]
            remove_uri = parts[3]
            result = remove_mcp_root(remove_server_name, remove_uri)
            yield Message("system", result)

        elif command.startswith("elicitation enable"):
            # elicitation enable <server-name>
            parts = command.split()
            if len(parts) < 3:
                yield Message("system", "Usage: elicitation enable <server-name>")
                return

            elicit_server = parts[2]
            result = enable_mcp_elicitation(elicit_server)
            yield Message("system", result)

        elif command.startswith("elicitation disable"):
            # elicitation disable <server-name>
            parts = command.split()
            if len(parts) < 3:
                yield Message("system", "Usage: elicitation disable <server-name>")
                return

            elicit_server = parts[2]
            result = disable_mcp_elicitation(elicit_server)
            yield Message("system", result)

        elif command.startswith("elicitation status"):
            # elicitation status [server-name]
            parts = command.split()
            status_server: str | None = parts[2] if len(parts) > 2 else None
            result = get_mcp_elicitation_status(status_server)
            yield Message("system", result)

        else:
            yield Message(
                "system",
                f"Unknown MCP command: {command}\n\n"
                "Available commands:\n"
                "  search [query] - Search MCP registries\n"
                "  info <name> - Get detailed server information\n"
                "  load <name> - Dynamically load a server\n"
                "  unload <name> - Unload a server\n"
                "  list - List loaded servers\n"
                "  resources list <server> - List resources from a server\n"
                "  resources read <server> <uri> - Read a resource\n"
                "  templates list <server> - List resource templates\n"
                "  prompts list <server> - List prompts from a server\n"
                "  prompts get <server> <name> [args] - Get a prompt\n"
                "  roots list [server] - List configured roots\n"
                "  roots add <server> <uri> [name] - Add a root\n"
                "  roots remove <server> <uri> - Remove a root\n"
                "  elicitation enable <server> - Enable elicitation for a server\n"
                "  elicitation disable <server> - Disable elicitation\n"
                "  elicitation status [server] - Show elicitation status",
            )

    except Exception as e:
        logger.error(f"Error executing MCP command: {e}")
        yield Message("system", f"Error: {e}")


def examples(tool_format: str) -> str:
    """Return example usage."""

    fmt = cast(ToolFormat, tool_format)
    return "\n\n".join(
        [
            ToolUse("mcp", [], "search sqlite").to_output(fmt),
            ToolUse("mcp", [], "info sqlite").to_output(fmt),
            ToolUse("mcp", [], "load sqlite").to_output(fmt),
            ToolUse("mcp", [], "list").to_output(fmt),
            ToolUse("mcp", [], "unload sqlite").to_output(fmt),
            ToolUse(
                "mcp",
                [],
                'load my-server\n{"command": "uvx", "args": ["my-mcp-server", "--option"]}',
            ).to_output(fmt),
            ToolUse("mcp", [], "resources list sqlite").to_output(fmt),
            ToolUse("mcp", [], "resources read sqlite db://main/users").to_output(fmt),
            ToolUse("mcp", [], "templates list sqlite").to_output(fmt),
            ToolUse("mcp", [], "prompts list sqlite").to_output(fmt),
            ToolUse(
                "mcp", [], 'prompts get sqlite create-query {"table": "users"}'
            ).to_output(fmt),
            ToolUse("mcp", [], "roots list").to_output(fmt),
            ToolUse(
                "mcp", [], "roots add filesystem file:///home/user/project Project"
            ).to_output(fmt),
            ToolUse(
                "mcp", [], "roots remove filesystem file:///home/user/project"
            ).to_output(fmt),
        ]
    )


def _cmd_mcp_search(query: str = "", registry: str = "all", limit: int = 10) -> str:
    """Search for MCP servers.

    Args:
        query: Search query
        registry: Registry to search (all, official, mcp.so)
        limit: Maximum number of results to return
    """
    return search_mcp_servers(query, registry, limit)


def _cmd_mcp_info(name: str) -> str:
    """Get info about an MCP server."""
    local_info = _get_local_server_info(name)

    if local_info:
        return local_info
    result = get_mcp_server_info(name)
    if "not found" in result.lower():
        result = f"Server '{name}' not configured locally.\n\n" + result
    return result


def _cmd_mcp_list() -> str:
    """List loaded MCP servers."""
    return list_loaded_servers()


def _cmd_mcp_load(name: str, config_json: str = "") -> str:
    """Load an MCP server."""
    config_override = None
    if config_json:
        try:
            config_override = json.loads(config_json)
        except json.JSONDecodeError as e:
            return f"Error parsing config JSON: {e}"

    # Same approval gate as the tool-block path: a repo-supplied server may
    # not gain lasting trust from this entry point either.
    return _load_server_with_approval(name, config_override)


def _cmd_mcp_unload(name: str) -> str:
    """Unload an MCP server."""
    return unload_mcp_server(name)


def _cmd_mcp_resources_list(server_name: str) -> str:
    """List resources from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
    """
    return list_mcp_resources(server_name)


def _cmd_mcp_resources_read(server_name: str, uri: str) -> str:
    """Read a resource from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
        uri: URI of the resource to read
    """
    return read_mcp_resource(server_name, uri)


def _cmd_mcp_templates_list(server_name: str) -> str:
    """List resource templates from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
    """
    return list_mcp_resource_templates(server_name)


def _cmd_mcp_prompts_list(server_name: str) -> str:
    """List prompts from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
    """
    return list_mcp_prompts(server_name)


def _cmd_mcp_prompts_get(
    server_name: str, prompt_name: str, arguments: dict[str, str] | None = None
) -> str:
    """Get a specific prompt from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
        prompt_name: Name of the prompt to retrieve
        arguments: Optional arguments for the prompt
    """
    return get_mcp_prompt(server_name, prompt_name, arguments)


def _cmd_mcp_roots_list(server_name: str | None = None) -> str:
    """List configured roots for MCP servers.

    Args:
        server_name: Optional server name to list roots for
    """
    return list_mcp_roots(server_name)


def _cmd_mcp_roots_add(server_name: str, uri: str, name: str | None = None) -> str:
    """Add a root to an MCP server.

    Args:
        server_name: Name of the loaded MCP server
        uri: URI of the root (e.g., file:///path/to/project)
        name: Optional human-readable name
    """
    return add_mcp_root(server_name, uri, name)


def _cmd_mcp_roots_remove(server_name: str, uri: str) -> str:
    """Remove a root from an MCP server.

    Args:
        server_name: Name of the loaded MCP server
        uri: URI of the root to remove
    """
    return remove_mcp_root(server_name, uri)


tool = ToolSpec(
    name="mcp",
    desc="Search, discover, and manage MCP servers",
    instructions="""
### When to use the mcp tool

Use mcp to discover, load, inspect, and manage MCP servers:
- `/mcp search <capability>` finds new servers
- `/mcp load <server-name>` loads one
- `/mcp list` shows what is already loaded, plus servers the user configured
  in other MCP clients (Claude Code, Codex, ...) that can be loaded by name

Do not use mcp to call loaded tools; invoke them directly as
`<server-name>.<tool-name>`.

Search uses the Official MCP Registry (registry.modelcontextprotocol.io).

Other commands:
- `info <server>` shows server details
- `resources list/read` browses server resources
- `templates list` lists resource templates
- `prompts list/get` lists or fetches prompts
- `roots list/add/remove` manages advisory workspace roots
""".strip(),
    examples=examples,
    execute=execute_mcp,
    block_types=["mcp"],
    commands={
        "mcp search": _cmd_mcp_search,
        "mcp info": _cmd_mcp_info,
        "mcp list": _cmd_mcp_list,
        "mcp load": _cmd_mcp_load,
        "mcp unload": _cmd_mcp_unload,
        "mcp resources list": _cmd_mcp_resources_list,
        "mcp resources read": _cmd_mcp_resources_read,
        "mcp templates list": _cmd_mcp_templates_list,
        "mcp prompts list": _cmd_mcp_prompts_list,
        "mcp prompts get": _cmd_mcp_prompts_get,
        "mcp roots list": _cmd_mcp_roots_list,
        "mcp roots add": _cmd_mcp_roots_add,
        "mcp roots remove": _cmd_mcp_roots_remove,
    },
    parameters=[
        Parameter(
            name="command",
            type="string",
            description="MCP management command (search, info, load, unload, list, resources list, resources read, templates list)",
            required=True,
        ),
    ],
)
__doc__ = tool.get_doc(__doc__)
