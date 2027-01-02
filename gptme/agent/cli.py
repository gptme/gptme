"""
CLI commands for gptme agent management.

Usage:
    gptme-agent scan                # Show live agent processes across runtimes
    gptme-agent status              # Show all agent statuses
    gptme-agent create <path>       # Create a new agent workspace
    gptme-agent install [--timer]   # Install systemd/launchd services
    gptme-agent start [<name>]      # Start agent(s)
    gptme-agent stop [<name>]       # Stop agent(s)
    gptme-agent logs [<name>]       # View agent logs
    gptme-agent run [<name>]        # Manual trigger (immediate run)
    gptme-agent list                # List configured agents
"""

import logging
import re
import shlex
import sys
import time
from pathlib import Path

import click

from ..cli.cmd_agents import run_scan
from ..util.stdio import allow_unencodable_stdout
from .doctor import run_doctor
from .service import (
    ServiceManager,
    ServiceStatus,
    detect_service_manager,
    get_service_manager,
)
from .workspace import (
    DEFAULT_FORK_SCRIPT,
    DEFAULT_TEMPLATE_BRANCH,
    DEFAULT_TEMPLATE_REPO,
    DetectedWorkspace,
    WorkspaceError,
    create_workspace_from_template,
    create_workspace_structure,
    detect_workspaces,
)
from .workspace import init_conversation as init_agent_conversation

logger = logging.getLogger(__name__)


def _print_status(status: ServiceStatus) -> None:
    """Print formatted status for an agent."""
    state_emoji = "🟢" if status.running else "⚪"
    enabled_str = "enabled" if status.enabled else "disabled"

    click.echo(f"{state_emoji} {status.name}")
    click.echo(
        f"   State: {'running' if status.running else 'stopped'} ({enabled_str})"
    )

    if status.pid:
        click.echo(f"   PID: {status.pid}")
    if status.last_run:
        click.echo(f"   Last run: {status.last_run}")
    if status.next_run:
        click.echo(f"   Next run: {status.next_run}")
    if status.exit_code is not None and status.exit_code != 0:
        click.echo(f"   Last exit code: {status.exit_code}")


def _print_workspace(workspace: DetectedWorkspace) -> None:
    """Print formatted info for a detected workspace."""
    emoji = "📦" if workspace.has_run_script else "📁"
    click.echo(f"{emoji} {workspace.name}")
    click.echo(f"   Path: {workspace.path}")
    if workspace.has_run_script:
        click.echo("   Ready: yes (has autonomous-run.sh)")
    else:
        click.echo("   Ready: no (missing autonomous-run.sh)")


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose output.")
def main(verbose: bool = False):
    """Manage gptme autonomous agents.

    This command helps you set up, install, and manage autonomous gptme agents
    that run on a schedule using your system's service manager (systemd on Linux,
    launchd on macOS).

    \b
    Quick start:
      gptme-agent create ~/my-agent   # Create a new agent workspace
      gptme-agent install             # Install services
      gptme-agent status              # Check status

    \b
    Common workflows:
      gptme-agent scan                # See active local agents across runtimes
      gptme-agent logs --follow       # Monitor agent activity
      gptme-agent run                 # Trigger an immediate run
      gptme-agent stop                # Pause scheduled runs
    """
    allow_unencodable_stdout()
    if verbose:
        logging.basicConfig(level=logging.DEBUG)


@main.command("scan")
@click.option(
    "--workspace",
    "-w",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Only show agents whose CWD is under this path. "
    "By default all agents on the host are shown.",
)
@click.option(
    "--all",
    "show_all",
    is_flag=True,
    default=False,
    help="Include stale/stuck agents (excluded by default).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Output as JSON.",
)
def scan_cmd(workspace: Path | None, show_all: bool, as_json: bool):
    """Scan for live agent processes (gptme, claude-code, codex, aider, …).

    Inspects currently running processes on this host. This is about live
    sessions and processes — NOT about persistent agents, brain-workspaces,
    or agent identities. A result here means a process is actively running
    right now; it says nothing about that agent's workspace or identity files.

    To create or manage a persistent agent workspace, see: gptme-agent create
    """
    sys.exit(run_scan(workspace=workspace, show_all=show_all, as_json=as_json))


@main.command("status")
@click.argument("name", required=False)
@click.option(
    "--all",
    "-a",
    "show_all",
    is_flag=True,
    help="Show all detected workspaces, including not installed",
)
def status_cmd(name: str | None, show_all: bool):
    """Show status of agent(s).

    If NAME is provided, shows status for that specific agent.
    Otherwise, shows status for all installed agents.

    Use --all to also show detected workspaces that haven't been installed yet.
    """
    manager = get_service_manager()

    # Get installed agents (if service manager available)
    installed_agents = manager.list_agents() if manager else []

    if name:
        # Show specific agent
        if manager:
            status = manager.status(name)
            if status:
                _print_status(status)
                return

        # Check if it's a detected but not installed workspace
        workspaces = detect_workspaces(installed_agents=installed_agents)
        for ws in workspaces:
            if ws.name == name:
                _print_workspace(ws)
                click.echo()
                click.echo(
                    "💡 To install: gptme-agent install --workspace " + str(ws.path)
                )
                return

        click.echo(f"Agent '{name}' not found")
        sys.exit(1)
    else:
        # Show all agents
        has_output = False

        # Show installed agents
        if installed_agents:
            click.echo(f"📋 Installed agents ({len(installed_agents)}):\n")
            for agent_name in installed_agents:
                if manager:
                    status = manager.status(agent_name)
                    if status:
                        _print_status(status)
                        click.echo()
            has_output = True

        # Show detected workspaces (if --all or no agents installed)
        if show_all or not installed_agents:
            workspaces = detect_workspaces(installed_agents=installed_agents)
            not_installed = [ws for ws in workspaces if not ws.installed]

            if not_installed:
                if has_output:
                    click.echo()
                click.echo(
                    f"📦 Detected workspaces ({len(not_installed)} not installed):\n"
                )
                for ws in not_installed:
                    _print_workspace(ws)
                    click.echo()
                has_output = True

        if not has_output:
            if not manager:
                click.echo(f"❌ No supported service manager found on {sys.platform}")
                click.echo("   Supported: systemd (Linux), launchd (macOS)")
            click.echo("No agents found")
            click.echo()
            click.echo("To create a new agent:")
            click.echo("  gptme-agent create <workspace-path>")


@main.command("list")
def list_cmd():
    """List all installed agents."""
    manager = get_service_manager()
    if not manager:
        click.echo(f"❌ No supported service manager found on {sys.platform}")
        sys.exit(1)

    agents = manager.list_agents()
    if not agents:
        click.echo("No agents installed")
        return

    click.echo(f"Installed agents ({len(agents)}):")
    for name in agents:
        click.echo(f"  - {name}")


@main.command("create")
@click.argument("path", type=click.Path(exists=False))
@click.option("--name", "-n", help="Agent name (defaults to directory name)")
@click.option(
    "--template/--no-template",
    "-t/-T",
    default=True,
    help="Use template repository (default: yes)",
)
@click.option(
    "--template-repo",
    default=DEFAULT_TEMPLATE_REPO,
    help=f"Template repository URL (default: {DEFAULT_TEMPLATE_REPO})",
)
@click.option(
    "--template-branch",
    default=DEFAULT_TEMPLATE_BRANCH,
    help=f"Template branch (default: {DEFAULT_TEMPLATE_BRANCH})",
)
@click.option(
    "--init-conversation",
    is_flag=True,
    help="Initialize first conversation for the agent",
)
def create_cmd(
    path: str,
    name: str | None,
    template: bool,
    template_repo: str,
    template_branch: str,
    init_conversation: bool,
):
    """Create a new persistent agent workspace.

    PATH is the directory where the agent workspace will be created.
    A persistent agent workspace contains identity files (SOUL.md, GOALS.md, …),
    knowledge, lessons, and automation scaffolding — not just a service runner.

    \b
    Template-based (default, recommended):
    - Clones gptme-agent-template (https://github.com/gptme/gptme-agent-template)
    - Runs fork.sh to customize for your agent name
    - Includes identity files, lessons, knowledge structure, and automation

    \b
    Minimal (--no-template):
    - Creates basic directory structure (journal/, tasks/, knowledge/, lessons/)
    - Generates minimal gptme.toml and autonomous run script
    - Use when you want to supply your own identity/config files

    \b
    Related:
      gptme service init  # Lightweight alternative: minimal service scaffold
                          # (systemd/launchd) + basic config; no full identity files

    \b
    Example:
      gptme-agent create ~/my-agent                    # Template-based (recommended)
      gptme-agent create ~/my-agent --name bob         # Custom agent name
      gptme-agent create ~/my-agent --no-template      # Minimal workspace
      gptme-agent create ~/my-agent --init-conversation  # Also create first conversation
    """
    workspace = Path(path).expanduser().resolve()
    agent_name = name or workspace.name

    click.echo(f"🚀 Creating agent workspace: {workspace}")
    click.echo(f"   Agent name: {agent_name}")
    click.echo(f"   Mode: {'template-based' if template else 'minimal'}")

    if workspace.exists():
        if not workspace.is_dir():
            click.echo(f"❌ Path exists and is not a directory: {workspace}")
            sys.exit(1)

        # Check if it looks like an existing workspace
        gptme_toml = workspace / "gptme.toml"
        if gptme_toml.exists():
            click.echo("✓ Existing workspace detected (has gptme.toml)")
            click.echo("   Use 'gptme-agent install' to install services")
            return

        if any(workspace.iterdir()):
            click.echo(f"❌ Directory is not empty: {workspace}")
            click.echo("   Please use an empty directory or remove existing files")
            sys.exit(1)

    click.echo()

    try:
        if template:
            # Template-based (recommended)
            click.echo(f"📦 Cloning template from {template_repo}...")
            click.echo(f"   Branch: {template_branch}")

            # Template fork.sh is invoked as argv: ./scripts/fork.sh <path> <name>
            create_workspace_from_template(
                path=workspace,
                agent_name=agent_name,
                template_repo=template_repo,
                template_branch=template_branch,
                fork_command=DEFAULT_FORK_SCRIPT,
            )
            click.echo("✓ Template cloned and customized")
        else:
            # Minimal (fallback)
            click.echo("📁 Creating minimal workspace structure...")
            create_workspace_structure(workspace, agent_name)
            click.echo("✓ Created directory structure")
            click.echo("✓ Created autonomous run script")
            click.echo("✓ Created gptme.toml")
            click.echo("✓ Created README.md")

        # Optionally initialize first conversation
        if init_conversation:
            click.echo()
            click.echo("💬 Initializing first conversation...")
            conversation_id = init_agent_conversation(workspace)
            click.echo(f"✓ Created conversation: {conversation_id}")

    except WorkspaceError as e:
        click.echo(f"❌ Setup failed: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception("Unexpected error during workspace creation")
        click.echo(f"❌ Unexpected error: {e}")
        sys.exit(1)

    click.echo()
    click.echo("✅ Workspace created!")
    _approve_workspace_config(workspace)
    click.echo()
    click.echo("Next steps:")
    click.echo(f"  1. cd {workspace}")
    click.echo("  2. gptme-onboard          # Choose a model provider (once)")
    click.echo('  3. gptme "hello"          # First conversation')
    click.echo("  4. gptme-agent install    # Run it on a schedule")
    click.echo("  5. gptme-agent status     # Check status")


def _stdin_is_tty() -> bool:
    return sys.stdin.isatty()


def _approve_workspace_config(workspace: Path) -> None:
    """Ask once whether scheduled runs may use the new workspace's gptme.toml.

    Unattended runs skip an unapproved project config (context_cmd, MCP,
    plugins, env), so without this the agent's first scheduled run would
    silently run without its own context.
    """
    from ..config.project import get_project_config
    from ..config.trust import check_project_trust, is_project_trusted, trust_source

    try:
        project = get_project_config(workspace)
    except Exception as e:
        click.echo(f"⚠️  Could not read gptme.toml: {e}")
        return
    if project is None:
        return
    source = trust_source(project)
    # Scheduled runs don't inherit this shell's GPTME_TRUST_PROJECT_SHELL.
    if is_project_trusted(source, workspace, stored_only=True):
        return
    click.echo()
    if _stdin_is_tty():
        check_project_trust(project, workspace, interactive=True)
        if is_project_trusted(source, workspace, stored_only=True):
            return
    click.echo("⚠️  gptme.toml is not approved yet: scheduled runs will skip its")
    click.echo("   context_cmd, MCP servers, plugins and env. Run `gptme` in the")
    click.echo("   workspace once and approve it before `gptme-agent install`.")


@main.command("install")
@click.option("--name", "-n", help="Agent name (defaults to current directory name)")
@click.option("--workspace", "-w", type=click.Path(exists=True), help="Workspace path")
@click.option(
    "--schedule",
    "-s",
    default="*:00/30",
    help="Schedule (systemd calendar format). Default: every 30 minutes",
)
def install_cmd(name: str | None, workspace: str | None, schedule: str):
    """Install agent services.

    Creates and enables systemd service/timer (Linux) or launchd plist (macOS)
    for the agent to run on the specified schedule.

    \b
    Schedule format (systemd OnCalendar):
      *:00/30     - Every 30 minutes
      *:00        - Every hour
      *-*-* 06:00 - Daily at 6 AM
      Mon *:00    - Every hour on Mondays

    \b
    Example:
      gptme-agent install                     # Install with defaults
      gptme-agent install --schedule "*:00"   # Every hour
    """
    manager = get_service_manager()
    if not manager:
        click.echo(f"❌ No supported service manager found on {sys.platform}")
        click.echo("   Supported: systemd (Linux), launchd (macOS)")
        sys.exit(1)

    ws_path = Path(workspace).resolve() if workspace else Path.cwd().resolve()
    agent_name = name or ws_path.name

    # Verify workspace looks valid
    run_script = ws_path / "scripts" / "runs" / "autonomous" / "autonomous-run.sh"
    if not run_script.exists():
        click.echo(f"❌ No autonomous run script found at {run_script}")
        click.echo(
            "   Run 'gptme-agent create' first to create the workspace structure"
        )
        sys.exit(1)

    # It becomes part of a file name; systemd allows few other characters
    systemd = detect_service_manager() == "systemd"
    if not re.fullmatch(r"[A-Za-z0-9:_.@-]+" if systemd else r"[^/]+", agent_name):
        click.echo(f"❌ '{agent_name}' can't be the name of a service")
        click.echo("   Choose one without spaces or slashes: --name my-agent")
        sys.exit(1)

    # Two workspaces can have the same folder name. The second would take over the
    # first one's schedule. One that was moved may be installed again.
    current = manager.launcher(agent_name)
    if current and current[0].exists() and current[0].resolve() != ws_path:
        click.echo(
            f"❌ Agent '{agent_name}' is already installed for another workspace:"
        )
        click.echo(f"   {current[0]}")
        click.echo("   Choose another name for this one with --name, or first run")
        click.echo(f"   gptme-agent uninstall {agent_name}")
        sys.exit(1)

    click.echo(f"📦 Installing agent '{agent_name}'")
    click.echo(f"   Workspace: {ws_path}")
    click.echo(f"   Schedule: {schedule}")
    click.echo(f"   Service manager: {detect_service_manager()}")
    click.echo()

    if manager.install(agent_name, ws_path, schedule=schedule):
        click.echo("✅ Agent installed successfully!")
        click.echo()
        click.echo("Commands:")
        click.echo(f"  gptme-agent status {agent_name}   # Check status")
        click.echo(f"  gptme-agent logs {agent_name}     # View logs")
        click.echo(
            f"  gptme-agent run {agent_name}      # Start a run now, not on schedule"
        )
        if detect_service_manager() == "systemd":
            click.echo("  loginctl enable-linger   # Keep the timer when you log out")
    else:
        click.echo("❌ Installation failed")
        sys.exit(1)


@main.command("uninstall")
@click.argument("name")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation")
def uninstall_cmd(name: str, yes: bool):
    """Uninstall an agent's services.

    Removes the systemd/launchd service files for the specified agent.
    This does NOT delete the workspace directory.
    """
    manager = get_service_manager()
    if not manager:
        click.echo("❌ No supported service manager found")
        sys.exit(1)

    if manager.status(name) is None and name not in manager.list_agents():
        click.echo(f"❌ No agent '{name}' is installed (see: gptme-agent list)")
        sys.exit(1)

    if not yes:
        if not click.confirm(f"Uninstall agent '{name}'?"):
            return

    if manager.uninstall(name):
        click.echo(f"✅ Agent '{name}' uninstalled")
    else:
        click.echo(f"❌ Failed to uninstall agent '{name}'")
        sys.exit(1)


@main.command("start")
@click.argument("name", required=False)
def start_cmd(name: str | None):
    """Start agent(s).

    Enables the timer/scheduler for the agent to run on schedule.
    If NAME is not provided, starts the agent in the current directory.
    """
    manager = get_service_manager()
    if not manager:
        click.echo("❌ No supported service manager found")
        sys.exit(1)

    agent_name = name or Path.cwd().name

    if manager.start(agent_name):
        click.echo(f"✅ Agent '{agent_name}' started")
    else:
        click.echo(f"❌ Failed to start agent '{agent_name}'")
        sys.exit(1)


@main.command("stop")
@click.argument("name", required=False)
def stop_cmd(name: str | None):
    """Stop agent(s).

    Disables the timer/scheduler to pause scheduled runs.
    If NAME is not provided, stops the agent in the current directory.
    """
    manager = get_service_manager()
    if not manager:
        click.echo("❌ No supported service manager found")
        sys.exit(1)

    agent_name = name or Path.cwd().name

    if manager.stop(agent_name):
        click.echo(f"✅ Agent '{agent_name}' stopped")
    else:
        click.echo(f"❌ Failed to stop agent '{agent_name}'")
        sys.exit(1)


@main.command("restart")
@click.argument("name", required=False)
def restart_cmd(name: str | None):
    """Restart agent(s).

    If NAME is not provided, restarts the agent in the current directory.
    """
    manager = get_service_manager()
    if not manager:
        click.echo("❌ No supported service manager found")
        sys.exit(1)

    agent_name = name or Path.cwd().name

    if manager.restart(agent_name):
        click.echo(f"✅ Agent '{agent_name}' restarted")
    else:
        click.echo(f"❌ Failed to restart agent '{agent_name}'")
        sys.exit(1)


# The launcher takes (deletes) this file and then skips its check for new work.
RUN_REQUEST = Path("state") / "run-requested"
RUN_WATCH_SECONDS = 5.0


def _leave_run_request(workspace: Path) -> Path | None:
    """Tell the launcher that somebody asked for this run."""
    request = workspace / RUN_REQUEST
    try:
        request.parent.mkdir(exist_ok=True)
        request.touch()
    except OSError as e:
        logger.warning("Could not write %s: %s", request, e)
        return None
    return request


def _watch_run(manager: ServiceManager, name: str, request: Path | None) -> bool | None:
    """Watch the first seconds of a run.

    True if it is still going, False if it is already over, None if the service
    manager doesn't answer.
    """
    started = False
    deadline = time.monotonic() + manager.start_seconds
    while time.monotonic() < deadline:
        time.sleep(0.5)
        status = manager.status(name)
        if status is None:
            return None
        if not started and (status.running or (request and not request.exists())):
            started = True
            deadline = time.monotonic() + RUN_WATCH_SECONDS
        if started and not status.running:
            return False
    # Never seen: it was over between two looks.
    return started


def _echo_forced_start(workspace: Path, script: Path) -> None:
    """How to start a run with a launcher that doesn't know the request."""
    click.echo(
        f"  cd {shlex.quote(str(workspace))} && "
        f"FORCE_SESSION=1 {shlex.quote(str(script))}"
    )


@main.command("run")
@click.argument("name", required=False)
def run_cmd(name: str | None):
    """Trigger an immediate agent run.

    Starts a one-time execution of the agent's autonomous run script.
    This is useful for testing or manually triggering work.

    If NAME is not provided, runs the agent in the current directory.
    """
    manager = get_service_manager()
    if not manager:
        click.echo("❌ No supported service manager found")
        sys.exit(1)

    agent_name = name or Path.cwd().name

    status = manager.status(agent_name)
    if status and status.running:
        click.echo(f"⏳ Agent '{agent_name}' is already running, no second run started")
        click.echo(f"Follow it: gptme-agent logs {agent_name} --follow")
        return

    launcher = manager.launcher(agent_name)
    request = _leave_run_request(launcher[0]) if launcher else None

    click.echo(f"🚀 Triggering run for agent '{agent_name}'...")
    try:
        if not manager.run(agent_name):
            click.echo("❌ Failed to trigger run")
            sys.exit(1)
        running = _watch_run(manager, agent_name, request)
    finally:
        # Older launchers don't know the request: never leave it for a later run.
        ignored = request is not None and request.exists()
        if request:
            request.unlink(missing_ok=True)
    # A unit of one's own may start an interpreter: no command to show then.
    old_launcher = (
        launcher if launcher and ignored and launcher[1].suffix == ".sh" else None
    )

    if running is not False:
        click.echo("✅ The agent is running" if running else "✅ Run triggered")
        click.echo()
        click.echo(f"Follow it: gptme-agent logs {agent_name} --follow")
        if old_launcher:
            click.echo("It can still end early if it finds nothing new to do. Then:")
            _echo_forced_start(*old_launcher)
        return

    status = manager.status(agent_name)
    exit_code = status.exit_code if status else None
    if exit_code:
        click.echo(f"❌ The run ended at once, with exit code {exit_code}")
    else:
        click.echo("⚠️  The run is already over")
    click.echo("The end of the agent's log:")
    click.echo()
    click.echo(manager.logs(agent_name, lines=10).rstrip() or "(empty)")
    if old_launcher and not exit_code:
        click.echo()
        click.echo("If it found nothing new to do, this starts it anyway:")
        _echo_forced_start(*old_launcher)
    if exit_code:
        sys.exit(1)


@main.command("logs")
@click.argument("name", required=False)
@click.option("--lines", "-n", default=50, help="Number of lines to show")
@click.option("--follow", "-f", is_flag=True, help="Follow log output")
def logs_cmd(name: str | None, lines: int, follow: bool):
    """View agent logs.

    Shows recent log output from the agent's autonomous runs.

    If NAME is not provided, shows logs for the agent in the current directory.

    \b
    Example:
      gptme-agent logs              # Last 50 lines
      gptme-agent logs -n 100       # Last 100 lines
      gptme-agent logs -f           # Follow (live) output
    """
    manager = get_service_manager()
    if not manager:
        click.echo("❌ No supported service manager found")
        sys.exit(1)

    agent_name = name or Path.cwd().name

    # For follow mode, logs() will exec and not return
    output = manager.logs(agent_name, lines=lines, follow=follow)
    if output:
        click.echo(output)
    else:
        click.echo(f"No logs found for agent '{agent_name}'")


@main.command("doctor")
@click.argument("path", required=False, type=click.Path(exists=True))
@click.option("--fix", is_flag=True, help="Attempt to fix simple issues automatically")
def doctor_cmd(path: str | None, fix: bool):
    """Check workspace health and readiness.

    Validates that an agent workspace is properly configured for autonomous
    operation. Checks core files, configuration, directory structure, tools,
    git setup, and more.

    PATH is the workspace directory to check. Defaults to the current directory.

    \b
    Example:
      gptme-agent doctor              # Check current directory
      gptme-agent doctor ~/my-agent   # Check specific workspace
      gptme-agent doctor --fix        # Auto-fix simple issues
    """
    workspace = Path(path).resolve() if path else Path.cwd().resolve()

    click.echo(f"🔍 Checking workspace: {workspace}")
    click.echo()

    report = run_doctor(workspace, fix=fix)

    for result in report.results:
        color = {"pass": "green", "warn": "yellow", "fail": "red"}[result.status]
        click.echo(
            click.style(f"  {result.emoji} ", fg=color)
            + f"{result.name}: {result.message}"
        )

    click.echo()
    summary_parts = [click.style(f"{report.passes} passed", fg="green")]
    if report.warnings:
        summary_parts.append(click.style(f"{report.warnings} warnings", fg="yellow"))
    if report.errors:
        summary_parts.append(click.style(f"{report.errors} errors", fg="red"))

    click.echo(f"Summary: {', '.join(summary_parts)}")

    if report.errors:
        click.echo()
        if not fix:
            click.echo("💡 Run with --fix to auto-fix simple issues")
        sys.exit(1)
    elif report.warnings:
        click.echo()
        click.echo(
            "⚠️  Some warnings found — workspace may work but check the items above"
        )
    else:
        click.echo()
        click.echo("✅ Workspace is healthy!")


if __name__ == "__main__":
    main()
