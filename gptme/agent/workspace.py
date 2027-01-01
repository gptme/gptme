"""
Shared workspace module for agent creation.

This module provides functions for creating and managing agent workspaces,
shared between the CLI (gptme-agent) and server (API v2 agents endpoint).

Key functions:
- create_workspace_from_template: Clone gptme-agent-template and customize
- create_workspace_structure: Create standard directories (fallback)
- write_agent_config: Write gptme.toml using ProjectConfig
- generate_run_script: Create autonomous run script
- init_conversation: Initialize first conversation for agent
"""

import logging
import os
import re
import shlex
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

import tomlkit

from gptme.config import (
    AgentConfig,
    ChatConfig,
    ProjectConfig,
    get_project_config,
)

from ..config.project import get_agent_config
from ..config.trust import trust_source
from ..config.user import _back_up_before_reencoding, _read_config_text
from ..dirs import get_logs_dir
from ..util.git_cmd import GIT_CMD

logger = logging.getLogger(__name__)

# Default template repository
DEFAULT_TEMPLATE_REPO = "https://github.com/gptme/gptme-agent-template"
DEFAULT_TEMPLATE_BRANCH = "master"

# Template fork script. Callers (CLI and API) must not pass a free-form command;
# only a relative ./scripts/*.sh from the cloned template is executed, as argv.
DEFAULT_FORK_SCRIPT = "./scripts/fork.sh"
_FORK_COMMAND_ERROR = (
    "fork_command must be a relative script under ./scripts/ "
    "(for example ./scripts/fork.sh)"
)
_FORK_EXTRA_ARGS_ERROR = (
    "fork_command extra arguments are not supported; only the legacy "
    "form './scripts/fork.sh {path} {name}' is accepted. The server "
    "always invokes [script, dest_path, agent_name]"
)
_LEGACY_FORK_PLACEHOLDERS = frozenset({"{path}", "{name}"})


class WorkspaceError(Exception):
    """Error during workspace creation or management."""


class DestinationExistsError(WorkspaceError):
    """Something at the destination is in the way, so nothing was created."""


class WorkspaceTimeoutError(WorkspaceError):
    """A subprocess exceeded the workspace operation's deadline."""


class PartialCreateError(WorkspaceError):
    """A create into the user's own directory failed and left files there.

    Nothing in that directory is deleted, because the user may have saved files
    there meanwhile. The message says what failed and how to retry.
    """

    def __init__(self, path: Path, cause: Exception):
        self.path = path
        self.cause = cause
        message = str(cause).rstrip() or type(cause).__name__
        super().__init__(
            f"{message}\n{path} still has files from this create. Nothing in it "
            "was deleted, because you may have saved files there meanwhile. "
            "Empty it, then try again."
        )


def _destination_taken(path: Path, with_fork_script: bool) -> DestinationExistsError:
    if not with_fork_script:  # an empty directory is refused too
        return DestinationExistsError(
            f"Destination path already exists: {path}. Without a fork script, "
            "use a path that doesn't exist yet."
        )
    return DestinationExistsError(
        f"Destination path already exists and is not an empty directory: {path}. "
        "Use a new or empty directory. If an earlier create failed and left "
        "files there, empty it, then try again."
    )


def parse_fork_script(fork_command: str) -> str:
    """Return the relative script path from an allowlisted fork command.

    Allowed: a relative path under ``./scripts/`` ending in ``.sh``, optionally
    followed by the legacy ``{path} {name}`` placeholders. Execution always
    uses argv ``[script, dest_path, agent_name]`` — extra tokens are not
    forwarded. Unsupported trailing tokens (flags, interpolated paths, etc.)
    are rejected so callers get a 400 instead of a silently dropped argv.

    Interpreters (``bash -c``, ``python -c``), absolute paths, and ``..``
    traversal are rejected.
    """
    if not fork_command or not fork_command.strip():
        raise WorkspaceError(_FORK_COMMAND_ERROR)
    try:
        parts = shlex.split(fork_command)
    except ValueError as e:
        raise WorkspaceError(_FORK_COMMAND_ERROR) from e
    if not parts:
        raise WorkspaceError(_FORK_COMMAND_ERROR)
    script = parts[0]
    if not _is_allowed_fork_script(script):
        raise WorkspaceError(_FORK_COMMAND_ERROR)
    extra = parts[1:]
    if extra and (
        len(extra) != len(_LEGACY_FORK_PLACEHOLDERS)
        or set(extra) != _LEGACY_FORK_PLACEHOLDERS
    ):
        raise WorkspaceError(_FORK_EXTRA_ARGS_ERROR)
    return script


def _is_allowed_fork_script(script: str) -> bool:
    """True iff *script* is a relative path under scripts/ ending in .sh."""
    if not script or script.startswith(("/", "~")):
        return False
    path = Path(script)
    if path.is_absolute():
        return False
    parts = path.parts
    if ".." in parts:
        return False
    if parts and parts[0] == ".":
        parts = parts[1:]
    if len(parts) < 2 or parts[0] != "scripts":
        return False
    if not parts[-1].endswith(".sh"):
        return False
    return all(re.fullmatch(r"[A-Za-z0-9._-]+", part) is not None for part in parts)


def _fork_script_argv(
    script: str, dest_path: Path, agent_name: str, clone_dir: Path
) -> list[str]:
    """Resolve an allowlisted script inside *clone_dir* to an argv list."""
    resolved = (clone_dir / script).resolve()
    try:
        resolved.relative_to(clone_dir.resolve())
    except ValueError as e:
        raise WorkspaceError("fork script must be inside the cloned template") from e
    if not resolved.is_file():
        raise WorkspaceError(f"fork script not found: {script}")
    return [str(resolved), str(dest_path), agent_name]


def _can_create_at(path: Path, with_fork_script: bool) -> bool:
    """Whether an agent can be created at *path* without touching user files.

    An existing empty directory is accepted only with a fork script, which fills
    it itself (the template's ``fork.sh`` accepts one). Without a fork script the
    clone would have to be moved in entry by entry, and that can overwrite a
    file the user saves there meanwhile (gptme/gptme#8187).
    """
    try:
        if not path.exists():
            return True
        return with_fork_script and path.is_dir() and not any(path.iterdir())
    except OSError:  # can't be listed, so it may hold something
        return False


def _move_clone_to(clone: Path, path: Path) -> None:
    """Move the finished clone to *path*, which must still be free.

    Something can be made at *path* after the last check. ``shutil.move`` would
    nest the clone into a directory made there, and history set up afterwards
    would commit the files in it (gptme/gptme#8187). ``os.rename`` refuses a
    file or a directory with files in it (on Windows anything that exists), so
    what was made there is left as it is. POSIX does let it replace an empty
    directory; nothing in it is lost then, since it is empty.
    """
    try:
        os.rename(clone, path)
    except OSError as e:
        if os.path.lexists(path):
            raise _destination_taken(path, with_fork_script=False) from e
        raise WorkspaceError(f"Failed to move the workspace to {path}: {e}") from e


def create_workspace_from_template(
    path: Path,
    agent_name: str,
    template_repo: str = DEFAULT_TEMPLATE_REPO,
    template_branch: str = DEFAULT_TEMPLATE_BRANCH,
    fork_command: str | None = None,
    project_config: ProjectConfig | None = None,
    timeout: int = 300,
) -> Path:
    """
    Create an agent workspace by cloning a template repository.

    This is the recommended approach for creating agent workspaces.
    It clones the gptme-agent-template repository and runs the fork script
    to customize it for the new agent.

    Args:
        path: Destination path for the workspace. With a fork command it may
            be an existing empty directory, which is then filled in place: the
            fork script gets it as it is, and a failed create deletes nothing
            in it. Without a fork command it must not exist.
        agent_name: Name of the agent
        template_repo: Git URL of the template repository
        template_branch: Branch to clone
        fork_command: Allowlisted relative script under ./scripts/ (default
            callers pass DEFAULT_FORK_SCRIPT). The legacy
            ``./scripts/fork.sh {path} {name}`` form is accepted; other extra
            tokens are rejected. Arbitrary commands are rejected. None skips
            the fork script and falls back to in-process template string
            replacement.
        project_config: Optional ProjectConfig to merge with template config
        timeout: Timeout for git operations in seconds

    Returns:
        Path to the created workspace

    Raises:
        WorkspaceError: If creation fails
    """
    path = Path(path).expanduser().resolve()

    with_fork_script = bool(fork_command)
    if not _can_create_at(path, with_fork_script):
        raise _destination_taken(path, with_fork_script)

    # Validate before cloning so a rejected payload never reaches subprocess.
    fork_script: str | None = None
    if fork_command:
        fork_script = parse_fork_script(fork_command)

    # Clone beside the destination, not into the system's temp folder: that is
    # often mounted noexec, and the fork script runs from the clone. One level
    # down, so that ``detect_workspaces`` doesn't take the clone for an agent.
    temp_root = path.with_name(f".{path.name}.{uuid.uuid4()}")
    temp_dir = temp_root / "template"
    temp_dir.mkdir(parents=True, exist_ok=True)

    _success = False
    claim = path.with_name(f".{path.name}.creating")
    claimed = False
    owns_path = False
    keep_dir = False  # the user made the directory, and may be working in it
    reported = False  # the caller got a PartialCreateError
    try:
        # Clone template repository
        clone_cmd = [GIT_CMD, "clone"]
        if template_branch:
            clone_cmd.extend(["--branch", template_branch])
        clone_cmd.extend([template_repo, str(temp_dir)])

        logger.info(f"Cloning template from {template_repo}")
        result = subprocess.run(
            clone_cmd, capture_output=True, check=False, timeout=timeout
        )
        if result.returncode != 0:
            raise WorkspaceError(f"Failed to clone template: {result.stderr.decode()}")

        # Update submodules
        logger.info("Updating submodules")
        result = subprocess.run(
            [GIT_CMD, "submodule", "update", "--init", "--recursive"],
            capture_output=True,
            check=False,
            cwd=temp_dir,
            timeout=timeout,
        )
        if result.returncode != 0:
            raise WorkspaceError(
                f"Failed to update submodules: {result.stderr.decode()}"
            )

        # The clone can take minutes, and another create may have made the
        # destination meanwhile. Theirs is not ours to write to or clean up, so
        # claim it first: mkdir succeeds for only one of several creates. The
        # claim is a directory beside the destination, because a fork script may
        # refuse a destination that exists (the template's accepts an empty one).
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            claim.mkdir()
        except FileExistsError:
            raise WorkspaceError(
                f"Another create for {path} is running. If not, remove {claim}"
            ) from None
        claimed = True
        if not _can_create_at(path, with_fork_script):
            raise _destination_taken(path, with_fork_script)

        # Run the allowlisted template fork script if provided
        if fork_script:
            keep_dir = path.exists()  # the script fills it in place
            owns_path = True
            argv = _fork_script_argv(fork_script, path, agent_name, temp_dir)
            logger.info(f"Running fork command: {argv}")

            # Ensure git identity is configured (fork.sh makes commits;
            # CI environments and containers often lack user.name/email)
            env = os.environ.copy()
            env.setdefault("GIT_AUTHOR_NAME", "gptme-agent")
            env.setdefault("GIT_AUTHOR_EMAIL", "agent@gptme.org")
            env.setdefault("GIT_COMMITTER_NAME", "gptme-agent")
            env.setdefault("GIT_COMMITTER_EMAIL", "agent@gptme.org")

            result = subprocess.run(
                argv,
                capture_output=True,
                check=False,
                cwd=temp_dir,
                timeout=timeout,
                env=env,
            )
            if result.returncode != 0:
                error_msg = result.stderr.decode() or result.stdout.decode()
                raise WorkspaceError(f"Fork command failed: {error_msg}")
            # Merge project config with template config
            _merge_project_config(path, agent_name, project_config)
        else:
            # No fork command - finish the workspace in the clone, with clean
            # git history (without this, the full template repo history would
            # be included), and only then move it to the destination.
            _replace_template_strings(temp_dir, agent_name)
            _reset_git_history(temp_dir, agent_name)
            _merge_project_config(temp_dir, agent_name, project_config)
            _move_clone_to(temp_dir, path)
            owns_path = True

        _success = True
        return path

    except Exception as e:
        err: Exception = e
        if isinstance(e, subprocess.TimeoutExpired):
            err = WorkspaceTimeoutError(f"Operation timed out: {e}")
        if keep_dir and not _can_create_at(path, with_fork_script=True):
            # Tell the caller (the API returns only the error), not just the log.
            reported = True
            err = PartialCreateError(path, err)
        if err is e:
            raise
        raise err from e
    finally:
        # The fork script copies out of the clone, so the clone is left over
        # after a successful run too.
        shutil.rmtree(temp_root, ignore_errors=True)
        if keep_dir and not _success:
            # The user may have put files there meanwhile, so delete nothing.
            # An interrupt (Ctrl-C, Stop) gets no PartialCreateError, so log it.
            if not reported and not _can_create_at(path, with_fork_script=True):
                logger.warning(
                    f"{path} has files from the failed create. "
                    "Empty it before you try again."
                )
        elif owns_path and not _success and path.exists():
            # If a step failed after something was written to the destination,
            # clean up the partially-created workspace so callers can retry
            # without hitting "Destination path already exists".
            shutil.rmtree(path, ignore_errors=True)
        if claimed:  # last, so that nobody else starts before the cleanup is done
            shutil.rmtree(claim, ignore_errors=True)


def create_workspace_structure(path: Path, agent_name: str) -> Path:
    """
    Create a basic agent workspace from scratch.

    This is a fallback when template-based creation is not desired or fails.
    Creates the standard directory structure and configuration files.

    Args:
        path: Destination path for the workspace
        agent_name: Name of the agent

    Returns:
        Path to the created workspace
    """
    path = Path(path).expanduser().resolve()

    # Create main workspace directory
    path.mkdir(parents=True, exist_ok=True)

    # Create standard directories
    directories = [
        "journal",
        "tasks",
        "knowledge",
        "lessons",
        "people",
        "scripts/runs/autonomous",
    ]
    for subdir in directories:
        (path / subdir).mkdir(parents=True, exist_ok=True)

    # Generate run script
    generate_run_script(path, agent_name)

    # Write configuration
    write_agent_config(path, agent_name)

    # Create README
    _create_readme(path, agent_name)

    return path


def _config_for_rewrite(path: Path) -> ProjectConfig | None:
    """The existing project config with nothing withheld, for writing it back.

    ``get_project_config()`` strips unapproved settings; saving that copy would
    delete them from the file. Do not use this to act on the settings.
    """
    config = get_project_config(path)
    return trust_source(config) if config else None


def write_agent_config(
    path: Path,
    agent_name: str,
    project_config: ProjectConfig | None = None,
) -> Path:
    """
    Write gptme.toml configuration for an agent.

    Uses tomlkit for proper TOML formatting and preserves comments
    if merging with existing config.

    Args:
        path: Workspace path
        agent_name: Name of the agent
        project_config: Optional ProjectConfig to use (creates default if None)

    Returns:
        Path to the written config file
    """
    path = Path(path)
    config_path = path / "gptme.toml"

    # Get existing config or create new
    existing_config = _config_for_rewrite(path)

    if project_config and existing_config:
        # Merge configs
        final_config = existing_config.merge(project_config)
    elif project_config:
        final_config = project_config
    elif existing_config:
        final_config = existing_config
    else:
        # Create default config
        final_config = ProjectConfig(
            agent=AgentConfig(name=agent_name),
        )

    # Ensure agent name is set
    if not final_config.agent or not final_config.agent.name:
        final_config.agent = AgentConfig(name=agent_name)

    # The existing config was read through _read_config_text, which may have
    # guessed a legacy codec; keep the original bytes before rewriting as UTF-8.
    _back_up_before_reencoding(config_path)

    # Write using tomlkit for proper formatting
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(tomlkit.dumps(final_config.to_dict()))

    return config_path


def generate_run_script(path: Path, agent_name: str) -> Path:
    """
    Generate the autonomous run script for an agent.

    Args:
        path: Workspace path
        agent_name: Name of the agent

    Returns:
        Path to the generated script
    """
    path = Path(path)
    scripts_dir = path / "scripts" / "runs" / "autonomous"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    run_script = scripts_dir / "autonomous-run.sh"
    run_script.write_text(
        f"""#!/bin/bash
# Autonomous run script for {agent_name}
# This script is called by the service manager (systemd/launchd)

set -e
cd "$(dirname "$0")/../../.."

# Load environment if exists
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

# Load local environment overrides if exists
if [ -f .env.local ]; then
    set -a
    source .env.local
    set +a
fi

# Run gptme with autonomous prompt
exec gptme --non-interactive --workspace . \\
    "You are {agent_name}, running in autonomous mode. Check your tasks and make progress."
""",
        encoding="utf-8",
    )
    run_script.chmod(0o755)

    return run_script


def init_conversation(
    workspace: Path,
    model: str | None = None,
) -> str:
    """
    Initialize the first conversation for an agent.

    Creates a new conversation in the logs directory with the proper
    system prompt and context for the agent.

    Args:
        workspace: Path to the agent workspace
        model: Optional model to use for the conversation

    Returns:
        The conversation ID
    """
    workspace = Path(workspace).resolve()

    # Create a new conversation ID
    conversation_id = str(uuid.uuid4())
    logdir = get_logs_dir() / conversation_id

    # Create the log directory
    logdir.mkdir(parents=True)

    # Load or create chat config
    request_config = ChatConfig(workspace=workspace, agent=workspace)
    chat_config = ChatConfig.load_or_create(logdir, request_config).save()

    # Override model if specified
    if model:
        chat_config.model = model

    # Deferred: gptme.prompts -> gptme.llm -> httpx/openai and gptme.tools cost
    # ~100 ms, and `gptme-agent --help/status` never reach this function.
    from ..logmanager import LogManager
    from ..prompts import get_prompt
    from ..tools import get_toolchain

    # Get system prompt with proper tools and context
    msgs = get_prompt(
        tools=list(get_toolchain(chat_config.tools, strict=False)),
        interactive=chat_config.interactive,
        tool_format=chat_config.tool_format or "markdown",
        model=chat_config.model,
        workspace=workspace,
        agent_path=chat_config.agent,
    )

    # Create and write the log
    log = LogManager.load(logdir=logdir, initial_msgs=msgs, create=True)
    log.write()

    return conversation_id


def _replace_template_strings(path: Path, agent_name: str) -> None:
    """Replace template placeholder strings with the agent name in all text files.

    When creating a workspace without a fork command, template files contain
    placeholder strings like "gptme-agent-template" and "gptme-agent" that need
    to be replaced with the actual agent name. This performs the same replacements
    that fork.sh would do.

    Respects .gitignore when the workspace has a git repo; falls back to hardcoded
    skip dirs (__pycache__, node_modules, .venv, .git) otherwise.
    """
    template_name = "gptme-agent"

    # Try to use git ls-files to enumerate files (respects .gitignore)
    files: list[Path] = []
    try:
        result = subprocess.run(
            [GIT_CMD, "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=path,
            capture_output=True,
            check=True,
            timeout=30,
        )
        files = [path / f for f in result.stdout.decode().split("\0") if f]
        logger.debug(
            "Using git ls-files for template replacement (respects .gitignore)"
        )
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        subprocess.TimeoutExpired,
    ):
        # Fall back to manual traversal if git is not available or fails
        skip_dirs = {"__pycache__", "node_modules", ".venv", ".git"}
        files = [
            filepath
            for filepath in path.rglob("*")
            if filepath.is_file()
            and not any(part in skip_dirs for part in filepath.parts)
            and not filepath.name.startswith(".")
        ]
        logger.debug(
            "git not available, using manual file traversal for template replacement"
        )

    for filepath in files:
        if not filepath.is_file():
            continue
        try:
            content = filepath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, PermissionError):
            continue
        original = content
        # Replace "gptme-agent-template" first (more specific, avoids double-replace)
        content = content.replace(f"{template_name}-template", agent_name)
        # Then replace "gptme-agent"
        content = content.replace(template_name, agent_name)
        # Strip template comment blocks
        content = re.sub(
            r"<!--template-->.*?<!--/template-->", "", content, flags=re.DOTALL
        )
        if content != original:
            filepath.write_text(content, encoding="utf-8")
            logger.debug(f"Replaced template strings in {filepath}")
    logger.info(f"Replaced template strings with '{agent_name}' in workspace")


def _reset_git_history(path: Path, agent_name: str) -> None:
    """Reset git history to a single clean initial commit.

    When creating a workspace without a fork command, the cloned template
    repository includes its full git history. This function replaces that
    with a single clean initial commit for the new agent.
    """
    git_dir = path / ".git"
    if git_dir.exists():
        shutil.rmtree(git_dir)

    # Use -c flags to bypass global git hooks and set identity for CI environments
    # where user.email/user.name may not be configured globally
    git_no_hooks = [
        GIT_CMD,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "user.email=agent@gptme.org",
        "-c",
        "user.name=gptme-agent",
    ]
    subprocess.run(
        [*git_no_hooks, "init"],
        cwd=str(path),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    subprocess.run(
        [*git_no_hooks, "add", "."],
        cwd=str(path),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    subprocess.run(
        [
            *git_no_hooks,
            "commit",
            "-m",
            f"feat: initialize {agent_name} agent workspace",
        ],
        cwd=str(path),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    logger.info(f"Created clean git history for {agent_name}")


def _merge_project_config(
    path: Path,
    agent_name: str,
    project_config: ProjectConfig | None,
) -> None:
    """Merge project config with any existing config in the workspace."""
    config_path = path / "gptme.toml"
    if project_config is None and config_path.exists():
        # Nothing to merge: only ensure the agent name, editing in place so the
        # template's [prompt] section, comments, and unset defaults survive.
        # Round-tripping through ProjectConfig.to_dict() flattens [prompt] into
        # the legacy top-level form and freezes every default into the file.
        doc = tomlkit.parse(_read_config_text(config_path))
        agent = doc.get("agent")
        if agent is None:
            agent = tomlkit.table()
            doc["agent"] = agent
        if not agent.get("name"):
            agent["name"] = agent_name
            # _read_config_text may have guessed a legacy codec for these bytes.
            _back_up_before_reencoding(config_path)
            config_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
        return

    existing_config = _config_for_rewrite(path)

    if not existing_config and not project_config:
        # No config exists, create default
        final_config = ProjectConfig(agent=AgentConfig(name=agent_name))
    elif existing_config and project_config:
        # Merge configs
        final_config = existing_config.merge(project_config)
    elif existing_config:
        final_config = existing_config
    else:
        assert project_config is not None
        final_config = project_config

    # Ensure agent name is set
    if not final_config.agent or not final_config.agent.name:
        final_config.agent = AgentConfig(name=agent_name)

    # _config_for_rewrite reads through _read_config_text, which may have guessed
    # a legacy codec; keep the original bytes before rewriting as UTF-8.
    _back_up_before_reencoding(path / "gptme.toml")

    # Write the config
    with open(path / "gptme.toml", "w", encoding="utf-8") as f:
        f.write(tomlkit.dumps(final_config.to_dict()))


@dataclass
class DetectedWorkspace:
    """Represents a detected agent workspace."""

    path: Path
    name: str
    installed: bool = False

    @property
    def has_run_script(self) -> bool:
        """Check if workspace has autonomous run script."""
        return (
            self.path / "scripts" / "runs" / "autonomous" / "autonomous-run.sh"
        ).exists()


def detect_workspaces(
    search_paths: list[Path] | None = None,
    installed_agents: list[str] | None = None,
) -> list[DetectedWorkspace]:
    """
    Detect agent workspaces by scanning for gptme.toml with [agent] section.

    Args:
        search_paths: Paths to search. If None, uses default locations:
            - Current directory
            - ~/Programming/*
            - ~/projects/*
            - ~/.local/share/gptme/agents/*
        installed_agents: List of already installed agent names (to mark as installed)

    Returns:
        List of detected workspaces
    """
    if search_paths is None:
        home = Path.home()
        search_paths = [
            Path.cwd(),
            home / "Programming",
            home / "projects",
            home / ".local" / "share" / "gptme" / "agents",
        ]

    installed_set = set(installed_agents or [])
    workspaces: dict[str, DetectedWorkspace] = {}

    for base_path in search_paths:
        if not base_path.exists():
            continue

        try:
            # Check if base_path itself is a workspace
            agent = get_agent_config(base_path)
            if agent and agent.name:
                name = agent.name
                if name not in workspaces:
                    workspaces[name] = DetectedWorkspace(
                        path=base_path.resolve(),
                        name=name,
                        installed=name in installed_set,
                    )

            # Search subdirectories (depth 1)
            if base_path.is_dir():
                for subdir in base_path.iterdir():
                    if not subdir.is_dir():
                        continue
                    try:
                        agent = get_agent_config(subdir)
                        if agent and agent.name:
                            name = agent.name
                            if name not in workspaces:
                                workspaces[name] = DetectedWorkspace(
                                    path=subdir.resolve(),
                                    name=name,
                                    installed=name in installed_set,
                                )
                    except (PermissionError, OSError):
                        # Skip directories we can't read
                        continue
        except (PermissionError, OSError):
            # Skip paths we can't access
            continue

    return list(workspaces.values())


def is_agent_workspace(path: Path, quiet: bool = True) -> bool:
    """
    Check if a directory is a valid agent workspace.

    A valid workspace has:
    - gptme.toml with [agent] section containing name

    Args:
        path: Path to check
        quiet: Suppress log messages (default True for quick checks)
    """
    config = get_project_config(path, quiet=quiet)
    return config is not None and config.agent is not None and bool(config.agent.name)


def get_workspace_name(path: Path, quiet: bool = True) -> str | None:
    """
    Get the agent name from a workspace, if valid.

    Args:
        path: Path to check
        quiet: Suppress log messages (default True for quick checks)

    Returns:
        Agent name or None if not a valid agent workspace
    """
    config = get_project_config(path, quiet=quiet)
    if config and config.agent and config.agent.name:
        return config.agent.name
    return None


def _create_readme(path: Path, agent_name: str) -> Path:
    """Create a README.md for the workspace."""
    readme_path = path / "README.md"
    readme_path.write_text(
        f"""# {agent_name}

An autonomous AI agent built on [gptme](https://gptme.org).

## Quick Start

```sh
# Install services
gptme-agent install

# Check status
gptme-agent status

# View logs
gptme-agent logs --follow

# Manual run
gptme-agent run
```

## Structure

- `journal/` - Daily activity logs
- `tasks/` - Task tracking
- `knowledge/` - Documentation and learnings
- `lessons/` - Behavioral patterns and constraints
- `people/` - Contact profiles
- `scripts/` - Automation scripts

## Configuration

Edit `gptme.toml` to customize agent behavior:
- Agent name and personality
- Included context files
- Lesson directories
- Plugin configuration

## Resources

- [gptme documentation](https://gptme.org/docs/)
- [gptme-agent-template](https://github.com/gptme/gptme-agent-template)
""",
        encoding="utf-8",
    )
    return readme_path
