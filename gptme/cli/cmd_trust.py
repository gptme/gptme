"""List the projects whose ``gptme.toml`` was approved, and take an approval back."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from ..util import path_with_tilde


@click.group()
def trust() -> None:
    """Show and take back approvals of project gptme.toml files."""


@trust.command("list")
def trust_list() -> None:
    """List the directories with an approval."""
    from ..config.trust import approved_workspaces, sanitize_for_prompt

    workspaces = approved_workspaces()
    if not workspaces:
        click.echo("No approved projects")
        return
    for workspace in workspaces:
        click.echo(sanitize_for_prompt(str(path_with_tilde(Path(workspace)))))


@trust.command("revoke")
@click.argument("directory", type=click.Path(path_type=Path), default=".")
def trust_revoke(directory: Path) -> None:
    """Take back every approval for DIRECTORY (default: the current one).

    gptme asks again the next time you start it there. A session that is already
    running keeps the settings it started with, such as environment variables,
    plugins and MCP servers. End it if you no longer trust the project.
    """
    from ..config.trust import (
        approved_workspaces,
        revoke_approvals,
        sanitize_for_prompt,
    )

    directory = directory.resolve()
    shown = sanitize_for_prompt(str(path_with_tilde(directory)))
    revoked, saved = revoke_approvals(directory)
    # A repository's approvals can be split between its root and a subdirectory.
    parents = [
        sanitize_for_prompt(str(path_with_tilde(workspace)))
        for workspace in map(Path, approved_workspaces())
        if workspace in directory.parents
    ]
    if not revoked:
        click.echo(f"Nothing is approved for {shown}")
        for parent in parents:
            click.echo(f"⚠ Its parent directory {parent} is approved: revoke that one")
        click.echo("See `gptme-util trust list` for the directories with an approval")
        sys.exit(1)
    if not saved:
        click.echo(f"❌ Could not save this; {shown} may still be approved", err=True)
        sys.exit(1)
    click.echo(f"✅ {shown} is no longer approved; gptme will ask again")
    for parent in parents:
        click.echo(f"⚠ Its parent directory {parent} is still approved")
