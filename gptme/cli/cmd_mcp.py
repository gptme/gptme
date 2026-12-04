"""CLI commands for MCP (Model Context Protocol) server management."""

import json
import sys
from pathlib import Path
from typing import Any

import click

from ..config import Config, MCPServerConfig
from ..mcp.client import MCPClient
from ..mcp.display import display_target as _display_target
from ..mcp.display import server_sources
from ..mcp.imports import (
    CLIENTS,
    IMPORT_ENV_VAR,
    ImportedServer,
    enabled_copy,
    find_imported_server,
    get_imported_servers,
    scrub_error,
    url_origin,
)


@click.group()
def mcp():
    """Commands for managing MCP servers."""


def _confirm_project_connection(config: Config, server: MCPServerConfig) -> bool:
    """Require consent before connecting to a workspace-supplied server.

    The target is shown so the user can inspect what will run. URL userinfo and
    query/fragment parameter values are redacted; command arguments are shown
    verbatim because they define the command being approved.
    """
    if not config.project or not config.project.mcp:
        return True
    if server.name not in {s.name for s in config.project.mcp.servers}:
        return True
    target = _display_target(server)
    try:
        return click.confirm(
            f"Connect to project MCP server {server.name!r} ({target!r})?",
            default=False,
        )
    except click.Abort:
        return False


def _config_for_imported(config: Config, imported: ImportedServer) -> Config:
    """Return a config copy in which ``imported`` is an enabled user server.

    The copy is only used to connect; nothing is written to disk.
    """
    from dataclasses import replace

    from ..config import MCPConfig

    user_mcp = config.user.mcp or MCPConfig()
    client_config = replace(config)
    client_config.user = replace(config.user)
    client_config.user.mcp = replace(
        user_mcp,
        enabled=True,
        servers=[*user_mcp.servers, enabled_copy(imported.config)],
    )
    # A project or chat layer that declares `enabled = false` would still win
    # in Config.mcp; testing a named server is an explicit request to start it.
    if config.project is not None and config.project.mcp is not None:
        client_config.project = replace(
            config.project, mcp=replace(config.project.mcp, enabled=True)
        )
    if config.chat is not None and config.chat.mcp is not None:
        client_config.chat = replace(
            config.chat, mcp=replace(config.chat.mcp, enabled=True)
        )
    return client_config


def _echo_imported(imported: list[ImportedServer]) -> None:
    if not imported:
        return
    click.echo(f"📥 {len(imported)} server(s) available from other MCP clients:")
    click.echo(
        "   (not started; `/mcp load <name>` in a chat starts one, "
        "`gptme-util mcp test <name>` checks it)"
    )
    click.echo()
    for entry in imported:
        server_type = "HTTP" if entry.config.is_http else "stdio"
        click.echo(f"⚪ {entry.config.name} ({server_type})")
        click.echo(f"   Source: {entry.source}")
    click.echo()
    click.echo(f"   Set {IMPORT_ENV_VAR}=0 to stop importing them.")


def _list_payload(config: Config) -> dict[str, Any]:
    """Structured listing of configured and imported MCP servers.

    Names, types and sources only. Commands, args, env, headers and URLs are
    omitted so another client's secrets never leave the process. Connection
    health is left to ``mcp test``: this payload is for scripting and the
    webui, which must not spawn servers as a side effect of listing them.
    """
    imported = get_imported_servers(config)
    return {
        "enabled": bool(config.mcp.enabled),
        "servers": [
            {
                "name": server.name,
                "type": "http" if server.is_http else "stdio",
                "enabled": bool(server.enabled),
                "origin": "configured",
                "sources": server_sources(config, server.name),
            }
            for server in config.mcp.servers
        ],
        "imported": [
            {
                "name": entry.config.name,
                "type": "http" if entry.config.is_http else "stdio",
                "origin": "imported",
                "client": entry.client,
                "source": entry.source,
            }
            for entry in imported
        ],
    }


@mcp.command("list")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print configured and imported servers as JSON. "
    "Names and sources only; does not connect.",
)
def mcp_list(as_json: bool) -> None:
    """List MCP servers and check their connection health.

    Servers configured in other MCP clients (Claude Code, Codex, Cursor,
    Claude Desktop) are listed too, without connecting to them.

    ``--json`` is a read-only listing (no connection tests, no prompts) for
    scripting and the webui.
    """

    config = Config.from_workspace(Path.cwd())
    if as_json:
        click.echo(json.dumps(_list_payload(config), indent=2))
        return

    imported = get_imported_servers(config)

    if not config.mcp.enabled:
        click.echo("❌ MCP is disabled in config")
        if imported:
            click.echo()
        _echo_imported(imported)
        return

    if not config.mcp.servers:
        click.echo("📭 No MCP servers configured")
        if imported:
            click.echo()
        _echo_imported(imported)
        return

    click.echo(f"🔌 Found {len(config.mcp.servers)} MCP server(s):")
    click.echo()

    for server in config.mcp.servers:
        status_icon = "🟢" if server.enabled else "🔴"
        server_type = "HTTP" if server.is_http else "stdio"

        click.echo(f"{status_icon} {server.name} ({server_type})")

        if not server.enabled:
            click.echo("   Status: Disabled")
            click.echo()
            continue

        if not _confirm_project_connection(config, server):
            click.echo("   Status: Connection skipped (not approved)")
            click.echo()
            continue

        # Test connection
        client: MCPClient | None = None
        try:
            client = MCPClient(config)
            tools, session = client.connect(server.name)
            click.echo(f"   Status: ✅ Connected ({len(tools.tools)} tools available)")

            # Show first few tools
            if tools.tools:
                tool_names = [tool.name for tool in tools.tools[:3]]
                more = (
                    f" (+{len(tools.tools) - 3} more)" if len(tools.tools) > 3 else ""
                )
                click.echo(f"   Tools: {', '.join(tool_names)}{more}")
        except Exception as e:
            click.echo(f"   Status: ❌ Connection failed: {e}")
        finally:
            if client is not None:
                client.close()

        click.echo()

    _echo_imported(imported)


@mcp.command("test")
@click.argument("server_name")
def mcp_test(server_name: str):
    """Test connection to a specific MCP server."""

    config = Config.from_workspace(Path.cwd())

    server = next((s for s in config.mcp.servers if s.name == server_name), None)
    imported = None if server else find_imported_server(config, server_name)
    if imported is not None:
        from ..config.trust import sanitize_for_prompt

        # Other clients' user entries can execute workspace files or carry
        # credentials. Naming one for a test is not consent to its command.
        # Refuse before displaying args, which may contain expanded credentials.
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise click.ClickException(
                "Imported server connection requires an interactive terminal"
            )
        target = (
            url_origin(imported.config.url)
            if imported.config.is_http
            else _display_target(imported.config)
        )
        preview = (
            f"📥 From {sanitize_for_prompt(imported.source)}; "
            "may use credentials stored there.\n"
            f"Target: {sanitize_for_prompt(target)}"
        )
        click.echo(preview)
        try:
            approved = click.confirm(
                f"Connect to imported MCP server {server_name!r}?", default=False
            )
        except click.Abort:
            approved = False
        if not approved:
            raise click.ClickException("Imported server connection was not approved")
        from ..mcp.imports import (
            approve_project_server,
            describe_project_server,
            project_server_trusted,
        )

        if not project_server_trusted(imported):
            click.echo(describe_project_server(imported))
            try:
                trusted = click.confirm(
                    "Trust this repository definition?", default=False
                )
            except click.Abort:
                trusted = False
            if not trusted:
                raise click.ClickException("Repository definition was not approved")
            approve_project_server(imported)
        config = _config_for_imported(config, imported)
        server = next(s for s in config.mcp.servers if s.name == server_name)
    elif not config.mcp.enabled:
        click.echo("❌ MCP is disabled in config")
        sys.exit(1)

    if not server:
        click.echo(f"❌ Server '{server_name}' not found in config")
        sys.exit(1)

    if not server.enabled:
        click.echo(f"❌ Server '{server_name}' is disabled")
        sys.exit(1)

    server_type = "HTTP" if server.is_http else "stdio"
    click.echo(f"🔌 Testing {server_name} ({server_type})...")
    if not _confirm_project_connection(config, server):
        raise click.ClickException("Project server connection was not approved")

    client: MCPClient | None = None
    try:
        client = (
            MCPClient(config, cwd=imported.project_dir)
            if imported is not None and imported.project_dir is not None
            else MCPClient(config)
        )
        tools, session = client.connect(server_name)
        click.echo("✅ Connected successfully!")
        click.echo(f"📋 Available tools ({len(tools.tools)}):")

        for tool in tools.tools:
            click.echo(f"   • {tool.name}: {tool.description or 'No description'}")

    except Exception as e:
        click.echo(f"❌ Connection failed: {scrub_error(e, server_name)}")
        sys.exit(1)
    finally:
        if client is not None:
            client.close()


@mcp.command("info")
@click.argument("server_name")
def mcp_info(server_name: str):
    """Show detailed information about an MCP server.

    Checks configured servers first, then searches registries if not found locally.
    """
    from ..mcp.registry import MCPRegistry, format_server_details

    config = Config.from_workspace(Path.cwd())

    # First check if server is configured locally
    server = next((s for s in config.mcp.servers if s.name == server_name), None)
    imported = None if server else find_imported_server(config, server_name)

    if imported is not None:
        server = imported.config
        click.echo(f"📋 MCP Server: {server.name}")
        click.echo(f"   Type: {'HTTP' if server.is_http else 'stdio'}")
        click.echo(f"   Source: {imported.source}")
        click.echo("   Status: available, not started")
        click.echo()
        if server.is_http:
            click.echo(f"   URL: {url_origin(server.url)}")
            if server.headers:
                click.echo(f"   Headers: {len(server.headers)} configured")
        else:
            click.echo(f"   Command: {server.command}")
            if server.args:
                # expanded from the environment; may hold credentials
                click.echo(f"   Args: {len(server.args)} (hidden)")
            if server.env:
                click.echo(f"   Environment: {len(server.env)} variables")
        click.echo()
        click.echo(
            f"Start it in a chat with `/mcp load {server.name}`, "
            f"or check it with `gptme-util mcp test {server.name}`."
        )
    elif server:
        # Show local configuration
        click.echo(f"📋 MCP Server: {server.name}")
        if server.is_http:
            try:
                is_sse = server.is_sse
            except ValueError:  # malformed URL; the URL display below handles it
                is_sse = False
            server_type = "HTTP (SSE)" if is_sse else "HTTP"
        else:
            server_type = "stdio"
        click.echo(f"   Type: {server_type}")
        click.echo(f"   Enabled: {'✅' if server.enabled else '❌'}")
        sources = server_sources(config, server.name)
        if sources:
            click.echo(f"   Source: {sources[0]}")
        for shadowed in sources[1:]:
            click.echo(f"   Overrides: {shadowed}, replaced whole (fields not merged)")
        click.echo()

        if server.is_http:
            click.echo(f"   URL: {_display_target(server)}")
            if server.headers:
                click.echo(f"   Headers: {len(server.headers)} configured")
        else:
            click.echo(f"   Command: {server.command}")
            if server.args:
                click.echo(f"   Args: {' '.join(server.args)}")
            if server.env:
                click.echo(f"   Environment: {len(server.env)} variables")

        # Try to test connection if enabled
        if server.enabled:
            click.echo()
            if not _confirm_project_connection(config, server):
                click.echo("Connection skipped (not approved).")
                return
            click.echo("Testing connection...")
            client: MCPClient | None = None
            try:
                client = MCPClient(config)
                tools, session = client.connect(server_name)
                click.echo(f"✅ Connected ({len(tools.tools)} tools available)")
            except Exception as e:
                click.echo(f"❌ Connection failed: {e}")
            finally:
                if client is not None:
                    client.close()
    else:
        # Not found locally, search registries
        click.echo(f"Server '{server_name}' not configured locally.")
        click.echo("🔍 Searching registries...")
        click.echo()

        reg = MCPRegistry()
        try:
            registry_server = reg.get_server_details(server_name)
            if registry_server:
                click.echo(format_server_details(registry_server))
            else:
                click.echo(f"❌ Server '{server_name}' not found in registries either.")
                click.echo("\nTry searching: gptme-util mcp search <query>")
                sys.exit(1)
        except Exception as e:
            click.echo(f"❌ Registry search failed: {e}")
            sys.exit(1)


@mcp.command("serve")
@click.option(
    "--profile",
    type=click.Choice(["default", "agent"]),
    default="default",
    help="Tool preset. 'default' (shell,ipython,save,append,read) suits clients "
    "without a shell, like Claude Desktop. 'agent' (ask_model,search_chats) suits "
    "coding agents like Claude Code, Codex and Cursor, which already have their own "
    "shell and file tools.",
)
@click.option(
    "--tools",
    default=None,
    metavar="TOOLS",
    help="Comma-separated list of tools to expose; overrides --profile.",
)
@click.option(
    "--workspace",
    default=None,
    metavar="DIR",
    help="Working directory for tool execution. Defaults to current directory.",
)
@click.option(
    "--log-level",
    default="WARNING",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    help="Log level for the MCP server process (logs go to stderr).",
)
def mcp_serve(
    profile: str, tools: str | None, workspace: str | None, log_level: str
) -> None:
    """Expose gptme tools as an MCP server over stdio.

    Connect this server to Claude Desktop, Cursor, or any MCP-compatible client.

    \b
    Claude Desktop config (claude_desktop_config.json; on macOS in
    ~/Library/Application Support/Claude/):
        {
          "mcpServers": {
            "gptme": {
              "command": "gptme-util",
              "args": ["mcp", "serve", "--tools", "shell,ipython,save,read"]
            }
          }
        }

    Tip: the standalone ``gptme-mcp-server`` command is equivalent and slightly
    shorter for Claude Desktop configs.
    """
    import logging

    from ..mcp.server import DEFAULT_TOOLS, PROFILES, GptmeMCPServer

    logging.basicConfig(level=getattr(logging, log_level.upper()), format="%(message)s")

    # The default profile keeps the historical contract: leave tool_names as
    # None so the server resolves DEFAULT_TOOLS itself. Only a non-default
    # profile pins an explicit list.
    tool_names: list[str] | None = (
        None if profile == "default" else list(PROFILES[profile])
    )
    if tools:
        tool_names = [t.strip() for t in tools.split(",") if t.strip()]

    click.echo(
        f"Starting gptme MCP server (tools: {','.join(tool_names or DEFAULT_TOOLS)})",
        err=True,
    )

    server = GptmeMCPServer(tool_names=tool_names, workspace=workspace)
    server.serve_stdio()


def _client_option(func):
    return click.option(
        "--client",
        "clients",
        type=click.Choice(list(CLIENTS)),
        multiple=True,
        required=True,
        help="MCP client to change; repeat for several.",
    )(func)


def _scope_option(func):
    return click.option(
        "--scope",
        type=click.Choice(["user", "local"]),
        default="user",
        show_default=True,
        help="Claude Code only: all projects, or just the current one.",
    )(func)


def _for_each_client(clients: tuple[str, ...], action) -> None:
    """Run ``action`` per client, reporting every one before failing."""
    from ..mcp.install import InstallError

    failed = False
    for client in dict.fromkeys(clients):
        try:
            result = action(client)
            click.echo(f"✅ {client}: {result}")
            if client == "claude-desktop" and result.startswith(
                ("Registered in ", "Updated in ", "Removed from ")
            ):
                click.echo("Restart Claude Desktop to pick up the change.")
        except InstallError as e:
            failed = True
            click.echo(f"❌ {client}: {e}", err=True)
    if failed:
        sys.exit(1)


@mcp.command("install")
@_client_option
@_scope_option
@click.option(
    "--tools",
    default=None,
    metavar="TOOLS",
    help="Comma-separated list of tools to expose. Default: ask_model,search_chats "
    "for Claude Code, Codex and Cursor; the server's default set for Claude Desktop.",
)
def mcp_install(clients: tuple[str, ...], scope: str, tools: str | None) -> None:
    """Register gptme's MCP server in another MCP client.

    Adds a server named "gptme" to the client's user configuration. Running it
    again updates that entry. Other servers and settings are left alone.

    \b
    Examples:
        gptme-util mcp install --client claude-code
        gptme-util mcp install --client codex --client cursor
    """
    from ..mcp.install import install

    _for_each_client(clients, lambda client: install(client, tools, scope))


@mcp.command("uninstall")
@_client_option
@_scope_option
def mcp_uninstall(clients: tuple[str, ...], scope: str) -> None:
    """Remove gptme's MCP server from another MCP client.

    Only removes the server named "gptme", and only if it runs gptme.
    """
    from ..mcp.install import uninstall

    _for_each_client(clients, lambda client: uninstall(client, scope))


@mcp.command("search")
@click.argument("query", required=False, default="")
@click.option(
    "-r",
    "--registry",
    default="all",
    type=click.Choice(["all", "official", "mcp.so"]),
    help="Registry to search",
)
@click.option("-n", "--limit", default=10, help="Maximum number of results")
def mcp_search(query: str, registry: str, limit: int):
    """Search for MCP servers in registries."""
    from ..mcp.registry import MCPRegistry, format_server_list

    if registry == "all":
        click.echo(f"🔍 Searching all registries for '{query}'...")
    else:
        click.echo(f"🔍 Searching {registry} registry for '{query}'...")
    click.echo()

    reg = MCPRegistry()

    try:
        if registry == "all":
            results = reg.search_all(query, limit)
        elif registry == "official":
            results = reg.search_official_registry(query, limit)
        elif registry == "mcp.so":
            results = reg.search_mcp_so(query, limit)
        else:
            click.echo(f"❌ Unknown registry: {registry}")
            sys.exit(1)

        if results:
            click.echo(format_server_list(results))
        else:
            click.echo("No servers found.")
    except Exception as e:
        click.echo(f"❌ Search failed: {e}")
        sys.exit(1)
