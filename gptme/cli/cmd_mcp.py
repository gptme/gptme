"""CLI commands for MCP (Model Context Protocol) server management."""

import itertools
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import click

from ..config import Config, MCPServerConfig
from ..config import user as user_config
from ..config.user import add_mcp_server, remove_mcp_server
from ..credentials import delete_stored_mcp_secrets, set_stored_mcp_secrets
from ..mcp.connectors import (
    SERVER_NAME_RE,
    ConnectorError,
    ConnectorPlan,
    Prompt,
    default_server_name,
    enable_needs_confirmation,
    name_from_url,
    plan_from_registry,
    plan_from_url,
    secret_destination,
)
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
from ..util import path_with_tilde

if TYPE_CHECKING:
    from ..mcp.client import MCPClient
else:

    def MCPClient(*args: Any, **kwargs: Any):
        """Build an MCPClient, importing the MCP SDK only when a command needs it.

        Importing ..mcp.client at module level pulled in mcp, starlette and
        uvicorn (~0.3 s) just to render --help for any gptme-util mcp command.
        Kept as a module attribute so tests can patch gptme.cli.cmd_mcp.MCPClient.
        """
        from ..mcp.client import MCPClient as _MCPClient

        return _MCPClient(*args, **kwargs)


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


def _withheld_servers(config: Config) -> list[str]:
    """Names of the servers in a project gptme.toml that is not approved.

    They are left out of the loaded config, so without this they look as if they
    were never configured.
    """
    from ..config.trust import trust_source

    if config.project is None:
        return []
    original = trust_source(config.project).mcp
    if original is None:
        return []
    # An explicit `enabled = false` keeps the layer but still drops its servers.
    mcp = config.project.mcp
    loaded = {server.name for server in mcp.servers} if mcp else set()
    return [server.name for server in original.servers if server.name not in loaded]


def _echo_withheld(names: list[str]) -> None:
    from ..config.trust import sanitize_for_prompt

    shown = ", ".join(sanitize_for_prompt(name) for name in names)
    click.echo(f"🔒 This project's MCP servers are not approved yet: {shown}")
    click.echo("   To review its gptme.toml, start `gptme` in this directory")


def _echo_disabled(config: Config) -> None:
    from ..config.trust import trust_source
    from ..config.user import get_user_config_paths

    if withheld := _withheld_servers(config):
        _echo_withheld(withheld)
        # Approving only turns MCP on if the project says so itself.
        assert config.project is not None
        original = trust_source(config.project).mcp
        if original is not None and original.enabled:
            return
    click.echo("❌ MCP is disabled in config")
    click.echo(
        "   To enable it, set `enabled = true` under `[mcp]` in "
        f"{path_with_tilde(get_user_config_paths()[0])}"
    )
    click.echo("   (a project gptme.toml with `[mcp] enabled = false` also wins)")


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
        _echo_disabled(config)
        if imported:
            click.echo()
        _echo_imported(imported)
        return

    withheld = _withheld_servers(config)
    if withheld:
        _echo_withheld(withheld)
        click.echo()

    if not config.mcp.servers:
        if not withheld:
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
                tool_names = [_readable(tool.name) for tool in tools.tools[:3]]
                more = (
                    f" (+{len(tools.tools) - 3} more)" if len(tools.tools) > 3 else ""
                )
                click.echo(f"   Tools: {', '.join(tool_names)}{more}")
        except Exception as e:
            _echo_connection_failed(client, server.name, e, "   Status: ")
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
        _echo_disabled(config)
        sys.exit(1)

    if not server:
        if server_name in (withheld := _withheld_servers(config)):
            _echo_withheld(withheld)
        else:
            click.echo(f"❌ Server '{server_name}' not found in config")
        sys.exit(1)

    if not server.enabled:
        click.echo(f"❌ Server '{server_name}' is disabled")
        sys.exit(1)

    server_type = "HTTP" if server.is_http else "stdio"
    click.echo(f"🔌 Testing {server_name} ({server_type})...")
    if not _confirm_project_connection(config, server):
        raise click.ClickException("Project server connection was not approved")

    if not _connection_test(
        config, server_name, cwd=imported.project_dir if imported else None
    ):
        sys.exit(1)


def _connection_test(
    config: Config, server_name: str, *, cwd: Path | None = None
) -> bool:
    """Connect to ``server_name``, print its tools, and say whether it worked."""
    client: MCPClient | None = None

    try:
        client = MCPClient(config, cwd=cwd) if cwd else MCPClient(config)
        tools, session = client.connect(server_name)
        click.echo("✅ Connected successfully!")
        click.echo(f"📋 Available tools ({len(tools.tools)}):")

        for tool in tools.tools:
            # Tool names/descriptions are server-controlled; escape terminal
            # control and invisible characters before printing them.
            click.echo(
                f"   • {_readable(tool.name)}: "
                f"{_readable(tool.description, allow_newlines=True) if tool.description else 'No description'}"
            )

        _echo_description_lint(tools.tools)
        return True
    except Exception as e:
        _echo_connection_failed(client, server_name, e)
        return False
    finally:
        if client is not None:
            client.close()


# How many of a failed server's last lines are shown.
_SERVER_OUTPUT_LINES = 12


def _readable(text: object, *, allow_newlines: bool = False) -> str:
    """Text from a server or registry, with control and invisible characters escaped."""
    from ..config.trust import sanitize_for_prompt
    from ..mcp.description_lint import visible

    return visible(sanitize_for_prompt(str(text), allow_newlines=allow_newlines))


def _echo_connection_failed(
    client: "MCPClient | None", server_name: str, error: Exception, label: str = ""
) -> None:
    """Say that a connection failed and, for a stdio server, what it printed.

    A server that crashes at startup only leaves "Connection closed" as the
    error; the reason is in its own output.
    """
    reason = scrub_error(error, server_name) or type(error).__name__
    reason = _readable(reason, allow_newlines=True)
    click.echo(f"{label}❌ Connection failed: {reason}")
    output = client.failed_server_output if client is not None else ""
    # Scrub before cutting: a credential can span several lines.
    lines = scrub_error(output, server_name).splitlines()
    lines = [line.rstrip() for line in lines if line.strip()]
    if not lines:
        return
    click.echo("   The server's last output:")
    for line in lines[-_SERVER_OUTPUT_LINES:]:
        click.echo(f"     {_readable(line)}")
    if client is not None and client.failed_server_log is not None:
        click.echo(f"   Full log: {path_with_tilde(client.failed_server_log)}")


def _echo_description_lint(tools) -> None:
    """Print tool-poisoning findings for the tools a server advertises."""
    from ..mcp.description_lint import lint_tools, summarize

    findings = lint_tools(tools)
    if not findings:
        click.echo("🔎 Tool description lint: no suspicious tool metadata found")
        return
    counts = summarize(findings)
    click.echo(
        f"⚠️  Tool description lint: {counts['high']} high, "
        f"{counts['medium']} medium, {counts['low']} low finding(s)"
    )
    for finding in findings:
        # Excerpts already escape invisible characters.
        click.echo(f"   {finding.format()}")
    click.echo(
        "   Tool descriptions are sent to the model as-is; review this server "
        "before trusting it."
    )


def _ask(prompt: Prompt) -> str:
    from ..config.trust import sanitize_for_prompt

    if prompt.description:
        click.echo(f"   {sanitize_for_prompt(prompt.description)}")
    suffix = "" if prompt.required else " (optional, Enter to skip)"
    return click.prompt(
        sanitize_for_prompt(prompt.label) + suffix,
        hide_input=prompt.secret,
        default="",
        show_default=False,
    )


def _echo_plan(plan: ConnectorPlan) -> None:
    """Show what will be run or contacted, before anything is asked or written."""
    from ..config.trust import sanitize_for_prompt

    click.echo(f"➕ MCP server {plan.name!r}")
    server = MCPServerConfig(**plan.config_entry())
    label = "URL" if server.is_http else "Command"
    click.echo(f"   {label}: {sanitize_for_prompt(_display_target(server))}")
    for kind, values in (("Header", plan.headers), ("Env", plan.env)):
        for key, value in values.items():
            click.echo(f"   {kind}: {sanitize_for_prompt(f'{key}={value}')}")
    if server.is_http and urlsplit(plan.url).query:
        click.echo("   ⚠️  The URL's query string is saved in config.toml as written.")
    if plan.url.startswith("http://") and plan.inputs:
        click.echo("   ⚠️  Plain http: headers are sent unencrypted.")


@mcp.command("add")
@click.argument("registry_id", required=False)
@click.option("--from-url", "url", help="Add an HTTP server that no registry lists.")
@click.option(
    "--header",
    "headers",
    multiple=True,
    metavar="NAME[=VALUE]",
    help="Header for --from-url; repeatable. Give only NAME to be asked for the "
    "value, which keeps it out of your shell history.",
)
@click.option("--name", help="Local name for the server (default: derived).")
def mcp_add(
    registry_id: str | None,
    url: str | None,
    headers: tuple[str, ...],
    name: str | None,
) -> None:
    """Add an MCP server to your user config, then test it.

    Takes the exact ID of a registry server (see ``mcp search``), or any HTTP
    server with --from-url. Values you are asked for, and --header values, are
    stored in credentials.toml, never in config.toml or gptme.toml.

    \b
    Examples:
        gptme-util mcp add com.microsoft/microsoft-learn-mcp
        gptme-util mcp add --from-url https://example.com/mcp --header Authorization
    """
    if bool(registry_id) == bool(url):
        raise click.UsageError("Give either a registry ID or --from-url")
    if headers and not url:
        raise click.UsageError("--header only applies to --from-url")
    name = name or (
        default_server_name(registry_id) if registry_id else name_from_url(url or "")
    )
    if not SERVER_NAME_RE.fullmatch(name):
        raise click.UsageError("--name may only contain letters, digits, '-' and '_'")

    config = Config.from_workspace(Path.cwd())
    if any(s.name == name for s in config.mcp.servers):
        sources = ", ".join(server_sources(config, name))
        raise click.ClickException(
            f"A server named {name!r} already exists in {sources}. "
            f"Pass --name, or run `gptme-util mcp remove {name}` first."
        )

    try:
        if url:
            plan = plan_from_url(url, headers, name)
        else:
            from ..mcp.registry import MCPRegistry

            info = MCPRegistry().get_exact_server(registry_id or "")
            if info is None:
                raise ConnectorError(
                    f"No registry server with the ID {registry_id!r} (or the registry "
                    "is unreachable). Try `gptme-util mcp search <query>`."
                )
            plan = plan_from_registry(info, name, _ask)

        _echo_plan(plan)
        from ..config.trust import sanitize_for_prompt

        target = _display_target(MCPServerConfig(**plan.config_entry()))
        if not click.confirm(
            f"Add and start {sanitize_for_prompt(target)}?", default=False
        ):
            raise ConnectorError("Nothing was added")

        secrets: dict[str, dict[str, str]] = {"headers": {}, "env": {}}
        for item in plan.inputs:
            value = item.resolve(_ask)
            if value is not None:
                secrets[item.kind][item.name] = value
    except ConnectorError as e:
        raise click.ClickException(str(e)) from None

    enable, needs_confirmation = enable_needs_confirmation(config)
    enable_declined = False
    if needs_confirmation:
        # A global disable also covers trusted projects outside this workspace.
        enable = click.confirm(
            "MCP is disabled. Enable it globally? This also enables your other "
            "servers, including trusted project servers in other workspaces.",
            default=False,
        )
        enable_declined = not enable

    entry = plan.config_entry()
    # Serialize the name check, credentials and config save together. A second
    # add may have finished while this one was waiting for the person's input.
    with user_config._config_write_lock(user_config.get_user_config_paths()[0]):
        current = user_config.load_user_config().mcp
        if current and any(s.name == name for s in current.servers):
            raise click.ClickException(f"A server named {name!r} already exists")
        # also clears anything left over from an earlier server of this name
        delete_stored_mcp_secrets(name)
        if any(secrets.values()):
            stored_in = set_stored_mcp_secrets(
                name, secret_destination(entry), secrets["headers"], secrets["env"]
            )
            click.echo(f"🔑 Secrets stored in {path_with_tilde(stored_in)}")
        try:
            written = add_mcp_server(entry, enable=enable)
        except BaseException:
            delete_stored_mcp_secrets(name)
            raise
    click.echo(f"✅ Added {name!r} to {path_with_tilde(written)}")

    if enable_declined:
        click.echo(
            "MCP global enablement declined; the server was saved but not started."
        )
        return

    config = Config.from_workspace(Path.cwd())
    if enable and config.mcp.enabled:
        click.echo("✅ Enabled MCP")
    if not config.mcp.enabled:
        _echo_disabled(config)
        return
    click.echo(f"🔌 Testing {name}...")
    if not _connection_test(config, name):
        click.echo(
            f"The server stays configured. Retry with `gptme-util mcp test {name}`, "
            f"or undo with `gptme-util mcp remove {name}`."
        )
        sys.exit(1)


@mcp.command("remove")
@click.argument("name")
def mcp_remove(name: str) -> None:
    """Remove an MCP server from your user config, with its stored secrets."""
    from ..mcp.oauth import token_storage_path

    # Use add's outer lock through credential deletion, so a replacement cannot
    # be added in the gap and then lose its newly saved secrets (or OAuth token).
    with user_config._config_write_lock(user_config.get_user_config_paths()[0]):
        config = Config.from_workspace(Path.cwd())
        user_mcp = config.user.mcp
        server = (
            next((s for s in user_mcp.servers if s.name == name), None)
            if user_mcp
            else None
        )

        changed = remove_mcp_server(name)
        forgot = delete_stored_mcp_secrets(name)
        if server is not None and server.url and changed:
            token_storage_path(name, server.url).unlink(missing_ok=True)
    for path in changed:
        click.echo(f"✅ Removed {name!r} from {path_with_tilde(path)}")
    if forgot:
        click.echo(f"🔑 Deleted the stored secrets of {name!r}")

    config = Config.from_workspace(Path.cwd())
    if any(s.name == name for s in config.mcp.servers):
        sources = ", ".join(server_sources(config, name)) or "another config layer"
        raise click.ClickException(
            f"{name!r} is still defined in {sources}; remove it there"
        )
    if not changed and not forgot:
        raise click.ClickException(f"No server named {name!r} in your user config")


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
                _echo_connection_failed(client, server_name, e)
            finally:
                if client is not None:
                    client.close()
    elif server_name in (withheld := _withheld_servers(config)):
        _echo_withheld(withheld)
        sys.exit(1)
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
            click.echo(
                f"❌ Registry search failed: {_readable(e, allow_newlines=True)}"
            )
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
    from .cmd_mcp_serve import serve

    serve(profile, tools, workspace, log_level)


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
    from ..mcp.registry import MCPRegistry, format_server_list, short_query_error

    if error := short_query_error(query):
        if registry == "official":
            raise click.UsageError(error)
        if registry == "all":
            click.echo(f"Skipping official registry: {error}")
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
        click.echo(f"❌ Search failed: {_readable(e, allow_newlines=True)}")
        sys.exit(1)


@mcp.command("strip-secrets")
@click.argument(
    "roots",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--apply",
    is_flag=True,
    help="Write the changes. Without it, only report what would change.",
)
def mcp_strip_secrets(roots: tuple[Path, ...], apply: bool) -> None:
    """Remove inherited MCP secrets from saved conversation configs.

    ROOTS are conversation-log directories (such as ~/.local/share/gptme/logs)
    or single conversation directories; none is assumed. Nothing is written
    unless --apply is given, and secret values are never printed.

    A server is cleaned only when it matches a server in your *current* user or
    project config by name and destination. Servers that hold credentials but
    do not match (conversation-only servers, or ones whose global definition
    has since changed or been removed) are listed and left alone. User and
    project config are only read; no MCP server is started.

    This covers the files under ROOTS only, not backups, synced copies or other
    machines: revoke any credential that was exposed. Only env and header values
    with secret-looking names are recognised, not credentials in args, a URL or
    a conversation's own [env] table. Stop gptme and pause directory sync first;
    a file edited during the run is skipped, and an older synced copy can bring
    removed secrets back.
    """
    from ..config.project import get_project_config
    from ..mcp.snapshot_cleanup import (
        APPLIED,
        CHANGED,
        CLEAN,
        FAILED,
        KEPT,
        KEPT_DESTINATION_CHANGED,
        KEPT_NO_GLOBAL,
        PLANNED,
        SKIPPED,
        UNVERIFIED,
        FileReport,
        apply_file,
        ensure_project_config_readable,
        find_conversation_configs,
        plan_file,
    )

    # Read-only: a preview must not create the config or strip unknown keys.
    # No existence gate: servers may come from config.local.toml or
    # config.runtime.toml, which this load merges. With no config at all every
    # credential-bearing row is reported as kept and nothing is written.
    user_mcp = user_config.load_user_config(read_only=True).mcp

    def load_project_mcp(workspace: Path):
        ensure_project_config_readable(workspace)
        project = get_project_config(workspace, quiet=True)
        return project.mcp if project else None

    labels = {
        "remove": "remove row (same server as in your config)",
        "strip": "drop secret keys",
        "kept-no-global": "kept: no current global server of this name",
        "kept-destination-changed": "kept: global server differs (changed since?)",
    }
    totals = {
        CLEAN: 0,
        KEPT: 0,
        PLANNED: 0,
        APPLIED: 0,
        SKIPPED: 0,
        UNVERIFIED: 0,
        FAILED: 0,
        CHANGED: 0,
    }
    kept_rows = 0
    kept_files = 0
    configs, linked, unlistable = find_conversation_configs(roots)
    if not configs and not linked and not unlistable:
        click.echo("No conversations found directly under the given directories.")
    reason = "the directory is a symlink; name it directly to clean it"
    skipped = [FileReport(path, SKIPPED, reason=reason) for path in linked]
    skipped += [FileReport(path, UNVERIFIED, reason=why) for path, why in unlistable]

    def check(path: Path) -> FileReport:
        report = plan_file(path, user_mcp, load_project_mcp)
        return apply_file(report) if apply else report

    # Lazy, so each file is reported as soon as it is handled.
    for report in itertools.chain(skipped, map(check, configs)):
        totals[report.status] = totals.get(report.status, 0) + 1
        if report.status == CLEAN:
            continue
        suffix = f": {report.reason}" if report.reason else ""
        click.echo(f"{path_with_tilde(report.path)} [{report.status}]{suffix}")
        file_kept_rows = 0
        for finding in report.findings:
            if finding.action in (KEPT_NO_GLOBAL, KEPT_DESTINATION_CHANGED):
                file_kept_rows += 1
            keys = ", ".join(finding.keys) or "no secret keys"
            click.echo(f"  {finding.server}: {labels[finding.action]} ({keys})")
        if file_kept_rows:
            kept_rows += file_kept_rows
            kept_files += 1

    click.echo(
        f"\n{totals[APPLIED]} written, {totals[PLANNED]} to change, "
        f"{kept_rows} secret-bearing row(s) left in place in "
        f"{kept_files} file(s), "
        f"{totals[CHANGED]} changed during run, {totals[FAILED]} failed, "
        f"{totals[UNVERIFIED]} unverified, {totals[SKIPPED]} skipped, "
        f"{totals[CLEAN]} with no recognised secret env/header keys."
    )
    if not apply and totals[PLANNED]:
        click.echo("Dry run. Re-run with --apply to write these changes.")
    if totals[CHANGED] or totals[FAILED] or totals[UNVERIFIED]:
        sys.exit(1)
