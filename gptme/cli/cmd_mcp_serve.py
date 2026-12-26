"""
CLI entrypoint for gptme-mcp-server.

Expose gptme tools as an MCP server (stdio transport).
"""

from __future__ import annotations

import logging
import os

import click


@click.command("mcp-server")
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
def main(
    profile: str,
    tools: str | None,
    workspace: str | None,
    log_level: str,
) -> None:
    """Expose gptme tools as an MCP server over stdio.

    Connect this server to Claude Desktop, Cursor, or any MCP-compatible client.
    For a coding agent such as Claude Code, use ``--profile agent``.

    \b
    Claude Desktop config (claude_desktop_config.json; on macOS in
    ~/Library/Application Support/Claude/):
        {
          "mcpServers": {
            "gptme": {
              "command": "gptme-mcp-server",
              "args": ["--tools", "shell,ipython,save,read"]
            }
          }
        }
    """
    serve(profile, tools, workspace, log_level)


def serve(
    profile: str, tools: str | None, workspace: str | None, log_level: str
) -> None:
    """Run the server; also behind ``gptme-util mcp serve``."""
    logging.basicConfig(level=getattr(logging, log_level.upper()), format="%(message)s")

    if workspace and not os.path.isdir(os.path.expanduser(workspace)):
        raise click.BadParameter(
            f"The folder {workspace} does not exist.", param_hint="--workspace"
        )

    from ..util.stdio import capture_stdio_transport

    real_stdin, real_stdout = capture_stdio_transport()

    from ..mcp.server import DEFAULT_TOOLS, PROFILES, GptmeMCPServer
    from ..tools import UnknownToolError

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
    try:
        server.serve_stdio(stdin=real_stdin, stdout=real_stdout)
    except UnknownToolError as e:
        raise click.BadParameter(str(e), param_hint="--tools") from None
