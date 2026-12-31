"""
Pre-commit hook tool that automatically runs pre-commit checks after file saves.

This tool automatically runs pre-commit checks in two scenarios:

1. **Per-file checks (FILE_SAVE_POST (file.save.post))**: After each file is saved,
   only when ``GPTME_CHECK_PER_FILE=true`` (off by default)

   - Runs pre-commit on the specific saved file
   - Provides immediate feedback on formatting/linting issues

2. **Full checks (TURN_POST (turn.post))**: After message processing completes

   - Runs pre-commit on all modified files
   - Ensures all changes pass checks before auto-commit

Commands:

- /pre-commit: Manually run pre-commit checks

Pre-commit checks include:

- Code formatting (black, prettier, etc.)
- Linting (ruff, eslint, etc.)
- Type checking (mypy, etc.)
- Other configured hooks

The tool will report any failures and suggest fixes.

Enable with: --tools precommit
Or configure pre-commit checks via: GPTME_CHECK=true
"""

import contextlib
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING

from ..commands import CommandContext
from ..config import get_config
from ..hooks import HookType, StopPropagation
from ..logmanager import check_for_modifications
from ..message import Message
from ..util.context import md_codeblock
from ..util.git_cmd import GIT_CMD, git_inspect_cmd, git_inspect_env
from ..util.processes import list_descendants, list_marked, marked_env
from ..util.win_pipe import kill_process_tree
from ..util.workspace import current_workspace
from .base import (
    ToolSpec,
)

if TYPE_CHECKING:
    from ..logmanager import Log, LogManager

logger = logging.getLogger(__name__)

# Both runners accept .pre-commit-config.yaml and the same ``run`` subcommands
# (``--all-files``/``--files``); prek also prefers its native prek.toml. Prefer the reference
# implementation, fall back to prek (the Rust reimplementation) when only it
# is installed — otherwise checks silently disable in prek-only repos.
PRECOMMIT_RUNNERS = ("pre-commit", "prek")

# How long hooks get to exit by themselves before they are killed.
_STOP_GRACE_SECONDS = 1.0


def _stop_runner(process: subprocess.Popen[str], marker: str) -> None:
    """Stop a runner and the hooks it started, which carry ``marker``."""
    if sys.platform == "win32":
        kill_process_tree(process)
        return

    def find(roots: set[int]) -> set[int]:
        # Once reaped, the runner's PID can belong to an unrelated process.
        if process.poll() is not None:
            roots = roots - {process.pid}
        # A hook can outlive the runner. Parentage no longer finds it then.
        roots = roots | list_marked(marker)
        if not roots:
            return set()
        try:
            return list_descendants(roots)
        except (OSError, subprocess.SubprocessError, ValueError):
            logger.warning("Could not list the running hooks", exc_info=True)
            return roots

    def signal_all(pids: set[int], sig: int) -> set[int]:
        """Signal the processes and return those that were still there."""
        found = set()
        for pid in pids:
            try:
                if pid == process.pid:
                    # Popen checks/reaps its child before signalling, unlike
                    # os.kill on a PID retained from before the runner exited.
                    process.send_signal(sig)
                    if process.returncode is not None:
                        continue
                else:
                    os.kill(pid, sig)
                found.add(pid)
            except (ProcessLookupError, PermissionError):
                pass
        return found

    # Hooks stay in gptme's own process group, so that closing the terminal or
    # Ctrl-Z still reaches them. That is why they are looked up one by one here.
    # Ask first, so that a formatter can finish the file it is writing.
    running = signal_all(find({process.pid}), signal.SIGTERM)
    deadline = time.monotonic() + _STOP_GRACE_SECONDS
    try:
        while running and time.monotonic() < deadline:
            time.sleep(0.05)
            process.poll()  # reap the runner, or it looks alive
            # A hook can start another process while it shuts down.
            running = signal_all(running | list_marked(marker), 0)
    finally:  # also on a second Ctrl-C
        # Look until nothing is found twice in a row: a process that is just
        # being started doesn't show its marker yet.
        empty = 0
        for _ in range(20):
            running = find(running)
            signal_all(running, signal.SIGKILL)
            empty = 0 if running else empty + 1
            if empty == 2:
                break
            running = set()
            time.sleep(0.02)


def _run_runner(
    cmd: list[str], *, cwd: Path | None = None, timeout: float, check: bool = False
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run`` for a runner, which also stops its hooks when it ends early.

    ``subprocess.run`` kills only the runner on a timeout. Its hooks would keep
    running, and keep rewriting files, after the user was told the check ended.
    """
    env, marker = marked_env()
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",  # hooks print lines of files in any encoding
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:  # timeout or Ctrl-C
        try:
            _stop_runner(process, marker)
        finally:  # a second Ctrl-C must not leave a zombie and open pipes
            # Bounded: a hook that was not found can hold the pipes open.
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.communicate(timeout=5)
        raise
    result = subprocess.CompletedProcess(cmd, process.returncode, stdout, stderr)
    if check:
        result.check_returncode()
    return result


def get_precommit_runner() -> str | None:
    """Return an absolute runner path, or None if neither is installed."""
    for candidate in PRECOMMIT_RUNNERS:
        if executable := shutil.which(candidate):
            # PATH entries may be relative to the caller; execution can use a
            # different cwd. Preserve the selected entry (including symlinks).
            return os.path.join(os.getcwd(), executable)
    return None


def _resolve_check_config() -> tuple[str | None, Path | None, Path | None]:
    """Select the runner and its nearest config within the current repository."""
    runner = get_precommit_runner()
    root = _get_repo_root()
    if runner is None:
        return None, root, None
    names = (
        ("prek.toml", ".pre-commit-config.yaml")
        if Path(runner).name.lower() in ("prek", "prek.exe")
        else (".pre-commit-config.yaml",)
    )
    workspace = current_workspace()
    if root is None:
        # No git repo: do not walk to /. An ancestor config such as
        # ~/.pre-commit-config.yaml must not run against a non-git workspace.
        return runner, None, None
    for parent in (workspace, *workspace.parents):
        for name in names:
            config = parent / name
            if config.is_file():
                return runner, root, config
        if parent == root:
            break
    return runner, root, None


def use_checks() -> bool:
    """Whether checks are explicitly enabled or their actual config is approved."""
    runner, _, config = _resolve_check_config()
    return _checks_enabled(runner, config)


def _checks_enabled(runner: str | None, config_path: Path | None) -> bool:
    """Check if pre-commit checks are enabled.

    Pre-commit checks are enabled when either:

    1. GPTME_CHECK=true is set explicitly, or
    2. The selected runner's config exists within the repository and the
       user has approved that config (its hooks run arbitrary code, so a
       cloned repository must not enable them on its own)

    Any issues found are included in the context, helping catch and fix code quality
    issues before the user continues the conversation.
    """
    flag = get_config().get_env("GPTME_CHECK", "") or ""
    explicit_enabled = flag.lower() in ("1", "true", "yes")
    explicit_disabled = flag.lower() in ("0", "false", "no")
    if explicit_disabled:
        return False

    workspace = current_workspace()

    if explicit_enabled and config_path is None:
        logger.warning(
            "GPTME_CHECK is enabled but no runner config (.pre-commit-config.yaml / prek.toml) found"
        )

    enabled = explicit_enabled
    if not enabled and config_path is not None and runner:
        from ..config.trust import check_precommit_trust

        # Auto-enable only for an approved config: same TOFU gate as gptme.toml.
        # Never prompt here: this runs from an automatic post-edit hook, where a
        # stdin read would hang a server or non-interactive session. Startup
        # asks once (trust.approve_precommit_config).
        # Key on the config's directory, the same key startup approval uses;
        # ``current_workspace()`` can differ (nested cwd, symlink, subagent).
        enabled = check_precommit_trust(config_path, config_path.parent, prompt=False)
        if not enabled:
            logger.info(
                "Pre-commit config %s is not approved for %s; skipping automatic "
                "checks. Run gptme interactively once to approve it, or set "
                "GPTME_CHECK=true.",
                config_path,
                workspace,
            )

    # Check for a pre-commit runner (pre-commit or prek)
    if enabled and not runner:
        logger.warning("neither pre-commit nor prek found, disabling pre-commit checks")
        return False

    return enabled


def run_checks_per_file() -> bool:
    """
    Whether to support running pre-commit checks on each modified file immediately after save.
    Not always a good idea for multi-step/multi-file changes, so disabled by default.
    """
    flag = get_config().get_env("GPTME_CHECK_PER_FILE", "false") or "false"
    return flag.lower() in (
        "1",
        "true",
        "yes",
    )


def _get_repo_root() -> Path | None:
    """Resolve the root without stripping meaningful path whitespace."""
    try:
        result = subprocess.run(
            [GIT_CMD, "rev-parse", "--show-toplevel"],
            cwd=current_workspace(),
            capture_output=True,
            check=False,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout:
            # Git appends exactly one LF; the path itself can end with LF too.
            return Path(os.fsdecode(result.stdout.removesuffix(b"\n")))
    except (subprocess.TimeoutExpired, FileNotFoundError):
        logger.debug("Failed to get repository root from git")
    return None


def _get_modified_files(root: Path | None = None) -> list[str]:
    """Get list of modified, staged, and untracked files in the git working tree.

    Returns a combined list of:
    - Modified files (tracked, with unstaged changes)
    - Staged files (in the index, ready to commit)
    - Untracked files (new files not yet tracked)
    """
    root = root if root is not None else _get_repo_root()
    if root is None:
        return []
    files: set[str] = set()
    inspect = git_inspect_cmd(root)
    # Separate index/worktree diffs also work before the first commit and retain
    # paths whose staged and unstaged changes cancel relative to HEAD.
    for args in (
        ["diff", "--name-only", "-z", "--ignore-submodules=dirty"],
        ["diff", "--cached", "--name-only", "-z", "--ignore-submodules=dirty"],
        ["ls-files", "--others", "--exclude-standard", "-z"],
    ):
        try:
            result = subprocess.run(
                [*inspect, *args],
                cwd=root,
                capture_output=True,
                check=False,
                timeout=10,
                env=git_inspect_env(),
            )
            if result.returncode == 0:
                files.update(
                    os.fsdecode(path) for path in result.stdout.split(b"\0") if path
                )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.debug("Failed to get modified files from git")

    # Deleted paths cannot be checked; keep surviving changes, including dangling
    # symlinks (the runner decides which configured hooks apply to them).
    return sorted(path for path in files if os.path.lexists(root / path))


def run_precommit_checks(*, all_files: bool = True) -> tuple[bool, str | None]:
    """Run pre-commit checks and return output if there are issues.

    Args:
        all_files: If True, run on all files (``--all-files``).
            If False, run only on modified/staged/untracked files.
            Falls back to ``--all-files`` when no modified files are found.

    Pre-commit checks will run if either:

    1. GPTME_CHECK=true is set explicitly, or
    2. A .pre-commit-config.yaml file exists in any parent directory

    Returns:
        A tuple (True, None) if no issues found,
        or (False, output) if issues found or timed out,
        or (False, None) if interrupted/not-enabled.
    """
    runner, root, config_path = _resolve_check_config()
    if not _checks_enabled(runner, config_path):
        logger.debug("Pre-commit checks not enabled")
        return False, None

    if runner is None:
        logger.debug("No pre-commit runner available")
        return False, None

    if all_files:
        cmd = [runner, "run", "--all-files"]
    else:
        modified = _get_modified_files(root)
        if modified:
            # Both runners parse leading dashes as options even after --files.
            paths = [f"./{path}" if path.startswith("-") else path for path in modified]
            cmd = [runner, "run", "--files", *paths]
        else:
            logger.debug("No modified files found, falling back to --all-files")
            cmd = [runner, "run", "--all-files"]
    if config_path is not None:
        # Pin execution to the exact file whose content was approved.
        cmd[2:2] = ["--config", str(config_path)]
    start_time = time.monotonic()
    logger.info(f"Running pre-commit checks: {' '.join(cmd)}")
    try:
        _run_runner(
            cmd,
            cwd=root if root is not None else current_workspace(),
            check=True,
            timeout=300,
        )
        return True, None  # No issues found
    except subprocess.TimeoutExpired:
        logger.error("Pre-commit checks timed out after 300s")
        return False, "Pre-commit checks timed out after 300s"
    except subprocess.CalledProcessError as e:
        # if exit code is 130, it means the user interrupted the process
        if e.returncode == 130:
            raise KeyboardInterrupt from None
        # If no pre-commit config found
        # Can happen in nested git repos, since we check parent dirs but the
        # runner only checks the current repo. The two runners word it
        # differently, and prek writes it to stderr:
        #   pre-commit: "=====> .pre-commit-config.yaml is not a file" (stdout)
        #   prek: "No `prek.toml` or `.pre-commit-config.yaml` found" (stderr)
        runner_output = f"{e.stdout or ''}\n{e.stderr or ''}"
        if (
            ".pre-commit-config.yaml is not a file" in runner_output
            or "No `prek.toml` or `.pre-commit-config.yaml` found" in runner_output
        ):
            return False, None

        logger.error(f"Pre-commit checks failed: {e}")

        output = "Pre-commit checks failed\n\n"

        # Add stdout if present
        if e.stdout.strip():
            output += md_codeblock("stdout", e.stdout.rstrip()) + "\n\n"

        # Add stderr if present
        if e.stderr.strip():
            output += md_codeblock("stderr", e.stderr.rstrip()) + "\n\n"

        # Add guidance about automated fixes
        if "files were modified by this hook" in e.stdout:
            output += "Note: Some issues were automatically fixed by the pre-commit hooks. No manual fixes needed for those changes."
        else:
            output += "Note: The above issues require manual fixes as they were not automatically resolved."

        return False, output.strip()
    finally:
        logger.info(
            f"Pre-commit checks completed in {time.monotonic() - start_time:.2f}s"
        )


def handle_precommit_command(ctx: CommandContext) -> Generator[Message, None, None]:
    """Handle the /pre-commit command to manually run pre-commit checks.

    Args:
        ctx: Command context with manager and confirm function

    Yields:
        Messages with pre-commit check results
    """
    from ..commands.base import as_command_output  # fmt: skip

    # Undo the command message itself
    ctx.manager.undo(1, quiet=True)

    try:
        # Run pre-commit checks on all files
        success, failed_check_message = run_precommit_checks()

        if not success and failed_check_message:
            yield Message("system", failed_check_message, quiet=False)
        elif success:
            yield as_command_output(Message("system", "Pre-commit checks passed ✓"))
        else:
            yield as_command_output(
                Message("system", "Pre-commit checks not enabled or no issues found")
            )

    except KeyboardInterrupt:
        raise
    except Exception as e:
        logger.exception(f"Error running pre-commit checks: {e}")
        yield Message("system", f"Pre-commit check failed: {e}")


def run_precommit_on_file(
    log: "Log | None",
    workspace: Path | None,
    path: Path,
    content: str,
    created: bool = False,
) -> Generator[Message, None, None]:
    """Hook function that runs pre-commit on saved files.

    Args:
        path: Path to the saved file
        content: Content that was saved
        created: Whether the file was newly created

    Yields:
        Messages with pre-commit results
    """
    runner, root, config_path = _resolve_check_config()
    if not _checks_enabled(runner, config_path):
        logger.debug("Pre-commit checks not enabled, skipping hook")
        return

    if not run_checks_per_file():
        logger.debug("Per-file pre-commit checks disabled, skipping hook")
        return

    if runner is None:
        logger.debug("No pre-commit runner available, skipping hook")
        return

    try:
        # Check if the runner is working
        check_result = _run_runner([runner, "--version"], timeout=5)
        if check_result.returncode != 0:
            logger.debug("pre-commit runner not available, skipping hook")
            return

    except KeyboardInterrupt:
        raise
    except (subprocess.TimeoutExpired, FileNotFoundError):
        logger.debug("pre-commit runner not found or timed out, skipping hook")
        return

    try:
        # Use the workspace-approved config even when the file is elsewhere.
        cmd = [runner, "run", "--files", str(path)]
        if config_path is not None:
            cmd[2:2] = ["--config", str(config_path)]
        from ..util import file_history

        unmodified = path.resolve() in {
            p.resolve() for p in file_history.unmodified_in_current_turn()
        }
        try:
            result = _run_runner(
                cmd,
                timeout=30,
                cwd=root if root is not None else current_workspace(),
            )
        finally:
            # A formatter may have rewritten the file before a later hook
            # timed out; its output is still gptme's, not an external edit.
            if unmodified:
                file_history.after_write(path)

        if result.returncode != 0:
            # Pre-commit checks failed
            output = result.stdout or result.stderr
            yield Message(
                "system",
                f"Pre-commit checks failed for {path.name}:\n{md_codeblock('', output)}",
            )
        else:
            # Pre-commit checks passed
            yield Message(
                "system",
                f"Pre-commit checks passed for {path.name}",
                hide=True,  # Hide success messages to reduce noise
            )

    except KeyboardInterrupt:
        raise
    except subprocess.TimeoutExpired:
        yield Message(
            "system", f"Pre-commit checks timed out for {path.name}", hide=True
        )
    except Exception as e:
        logger.exception(f"Error running pre-commit on {path}: {e}")
        yield Message(
            "system", f"Error running pre-commit on {path.name}: {e}", hide=True
        )


def check_precommit_available() -> bool:
    """Check if a pre-commit runner (pre-commit or prek) is available."""
    return get_precommit_runner() is not None


def run_full_precommit_checks(
    manager: "LogManager",
) -> Generator[Message | StopPropagation, None, None]:
    """Hook function that runs full pre-commit checks after message processing.

    Args:
        manager: Conversation manager with log and workspace

    Yields:
        Messages with pre-commit check results
    """
    # Check if pre-commit checks should run
    if not use_checks():
        logger.debug("Pre-commit checks not enabled, skipping hook")
        return

    # Check if there are modifications

    if not check_for_modifications(manager.log):
        logger.debug("No modifications, skipping pre-commit checks")
        return

    try:
        from ..util import file_history

        # Accepted trade-off: a file the user saves while the hooks run is
        # indistinguishable from a formatter write, so it is adopted as gptme's.
        unmodified = file_history.unmodified_in_current_turn()
        # Run pre-commit checks only on modified files (not --all-files)
        try:
            success, failed_check_message = run_precommit_checks(all_files=False)
        finally:
            # Also when interrupted: a formatter may already have rewritten files.
            for path in unmodified:
                file_history.after_write(path)

        if not success and failed_check_message:
            yield Message(
                "system",
                failed_check_message,
                quiet=False,
                metadata={"modification_check": True},
            )
            # Stop propagation to prevent autocommit from running with failed checks
            yield StopPropagation()
        elif success:
            yield Message(
                "system",
                "Pre-commit checks passed",
                hide=True,
                metadata={"precommit_success": True},
            )

    except KeyboardInterrupt:
        raise
    except Exception as e:
        logger.exception(f"Error running pre-commit checks: {e}")
        yield Message(
            "system",
            f"Pre-commit check failed: {e}",
            quiet=False,
            metadata={"modification_check": True},
        )
        # Autocommit would say that the checks have passed
        yield StopPropagation()


# Tool specification
tool = ToolSpec(
    name="precommit",
    desc="Automatic pre-commit checks on file saves and after message processing",
    instructions="""
""".strip(),
    available=check_precommit_available,
    available_hint="precommit needs pre-commit or prek on PATH",
    hooks={
        "precommit_file": (
            HookType.FILE_SAVE_POST.value,
            run_precommit_on_file,
            5,  # Priority: run after other hooks but before commits
        ),
        "precommit_full": (
            HookType.TURN_POST.value,
            run_full_precommit_checks,
            5,  # Priority: run before autocommit (priority 1)
        ),
    },
    commands={
        "pre-commit": handle_precommit_command,
    },
    # Note: Tool is enabled by default but hooks check use_checks() to determine if they should run
    # This matches previous behavior where pre-commit runs if GPTME_CHECK=true or .pre-commit-config.yaml exists
)

__all__ = ["tool"]
