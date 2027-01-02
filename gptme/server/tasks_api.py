"""
Tasks API endpoints for managing parallel workflows and task orchestration.

This API provides lightweight task management by leveraging the existing conversation
infrastructure. Tasks are metadata containers that reference one or more conversations,
with workspace and git information derived from the active conversation.
"""

import json
import logging
import os
import re
import subprocess
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, get_args

import flask
from pydantic import BaseModel, Field

from ..config import ChatConfig
from ..config.chat import declared_run_kind
from ..constants import INTERRUPTED_SUFFIX
from ..dirs import get_logs_dir
from ..hooks.server_elicit import list_pending_events
from ..logmanager import LogManager
from ..logmanager.conversations import iter_visible_rows_reversed
from ..message import Message
from ..prompts import get_prompt
from ..tools import ToolFormat, ToolUse, get_toolchain, tools_loaded_as
from ..util.file_write import fsync_directory
from ..util.git_cmd import GIT_CMD, git_inspect_cmd, git_inspect_env
from .auth import require_auth
from .openapi_docs import ErrorResponse, StatusResponse, api_doc_simple
from .pending_approvals import _has_queued_execution, has_saved_approvals
from .session_models import SessionManager

logger = logging.getLogger(__name__)

tasks_api = flask.Blueprint("tasks_api", __name__)

# Type definitions
TaskStatus = Literal["pending", "active", "completed", "failed"]
TargetType = Literal["stdout", "pr", "email", "tweet"]
TaskActivity = Literal["working", "waiting", "answered", "unanswered"]


@dataclass
class Task:
    """Task metadata container."""

    id: str
    content: str
    created_at: str
    status: TaskStatus
    target_type: TargetType
    target_repo: str | None = None
    conversation_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    archived: bool = False


def _find_git_workspace(task: Task, manager: LogManager) -> Path:
    """Find the git workspace directory for a task.

    Args:
        task: The task to find git workspace for
        manager: The log manager with workspace information

    Returns:
        Path to the git workspace directory
    """
    git_workspace = manager.workspace

    # If this is a cloned repo, the git repo might be in a subdirectory
    if task.target_repo and "/" in task.target_repo:
        repo_name = task.target_repo.split("/")[-1]
        potential_repo_path = manager.workspace / repo_name
        if potential_repo_path.exists() and (potential_repo_path / ".git").exists():
            git_workspace = potential_repo_path

    return git_workspace


# Pydantic models for OpenAPI
class TaskCreateRequest(BaseModel):
    """Request to create a new task."""

    content: str = Field(..., description="Task description or content")
    target_type: TargetType = Field("stdout", description="Target type for task output")
    target_repo: str | None = Field(
        None, description="Target repository (for PR tasks)"
    )
    workspace: str | None = Field(
        None,
        description="Existing folder to work in: an absolute path on the server, or one starting with ~. Without it the task gets a new folder of its own, with a clone of target_repo if one is given.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional task metadata"
    )


class TaskUpdateRequest(BaseModel):
    """Request to update a task."""

    content: str | None = Field(None, description="Updated task content")
    target_type: TargetType | None = Field(None, description="Updated target type")
    target_repo: str | None = Field(None, description="Updated target repository")
    metadata: dict[str, Any] | None = Field(None, description="Updated metadata")


class ConversationInfo(BaseModel):
    """Conversation information."""

    id: str = Field(..., description="Conversation ID")
    name: str = Field(..., description="Conversation name")
    message_count: int = Field(..., description="Number of messages in conversation")


class GitInfo(BaseModel):
    """Git repository information."""

    branch: str | None = Field(None, description="Current git branch")
    clean: bool | None = Field(None, description="Whether working directory is clean")
    files: list[str] = Field(default_factory=list, description="Modified files")
    remote_url: str | None = Field(None, description="Remote repository URL")
    pr_url: str | None = Field(None, description="Pull request URL")
    pr_status: str | None = Field(None, description="Pull request status")
    pr_merged: bool | None = Field(None, description="Whether PR is merged")
    error: str | None = Field(None, description="Error message if git info unavailable")


class TaskResponse(BaseModel):
    """Complete task information."""

    id: str = Field(..., description="Task ID")
    content: str = Field(..., description="Task content")
    created_at: str = Field(..., description="Task creation timestamp")
    status: TaskStatus = Field(..., description="Task status")
    activity: TaskActivity | None = Field(
        None,
        description="What the latest conversation is doing: working, waiting for "
        "the user to approve or answer something, answered, or unanswered",
    )
    target_type: TargetType = Field(..., description="Target type")
    target_repo: str | None = Field(None, description="Target repository")
    conversation_ids: list[str] = Field(
        default_factory=list, description="Associated conversation IDs"
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Task metadata")
    archived: bool = Field(False, description="Whether task is archived")
    workspace: str | None = Field(None, description="Task workspace path")
    conversation: ConversationInfo | None = Field(
        None, description="Active conversation info"
    )
    git: GitInfo | None = Field(None, description="Git repository information")
    error: str | None = Field(None, description="Error message if any")


class TaskListResponse(BaseModel):
    """Response containing a list of tasks."""

    tasks: list[TaskResponse] = Field(..., description="List of tasks")


# Task IDs must be alphanumeric with hyphens/underscores, no path separators.
# Length is capped: the id becomes "<id>.json" under the tasks dir, and an
# over-long id made Path.exists() raise OSError(ENAMETOOLONG) -> HTTP 500.
_TASK_ID_PATTERN = re.compile(r"[a-zA-Z0-9_-]{1,128}")


def _validate_task_id(task_id: str) -> bool:
    """Check that task_id doesn't contain path traversal characters."""
    return bool(_TASK_ID_PATTERN.fullmatch(task_id))


def _validate_task_id_response(
    task_id: str,
) -> tuple[flask.Response, int] | None:
    """Validate task_id for API route handlers.

    Returns None if valid, or (error_response, 400) if invalid.
    Mirrors ``_validate_conversation_id`` in api_v2_common so the tasks API
    rejects malformed IDs (null bytes, path separators, …) with an explicit
    400 rather than silently echoing them in a 404 message.
    """
    if not _validate_task_id(task_id):
        return flask.jsonify({"error": "Invalid task_id"}), 400
    return None


def _parse_workspace(value: object) -> Path | None:
    """The existing folder a request names, or None for a folder of the task's own.

    "." is what the web UI's workspace picker sends for "nothing chosen".

    Raises:
        ValueError: If the value is not the path of an existing folder
    """
    if value is None or value in ("", "."):
        return None
    if not isinstance(value, str):
        raise ValueError("workspace must be a string")
    try:
        path = Path(value).expanduser()
        resolved = path.resolve()
        is_dir = resolved.is_dir()
    except (OSError, RuntimeError, ValueError) as e:
        # Symlink loop, unknown ~user, NUL byte, unencodable or over-long path
        raise ValueError(f"workspace is not a usable path: {value!r}") from e
    if not path.is_absolute():
        raise ValueError(f"workspace must be an absolute path: {value}")
    if not is_dir:
        raise ValueError(f"workspace is not an existing folder: {value}")
    return resolved


def get_tasks_dir() -> Path:
    """Get the tasks storage directory."""
    return get_logs_dir().parent / "tasks"


def load_task(task_id: str) -> Task | None:
    """Load a task from storage."""
    if not _validate_task_id(task_id):
        logger.warning(f"Rejected load_task with invalid task_id: {task_id!r}")
        return None

    tasks_dir = get_tasks_dir()
    task_file = tasks_dir / f"{task_id}.json"

    if not task_file.exists():
        return None

    try:
        with open(task_file, encoding="utf-8") as f:
            data = json.load(f)
        return Task(**data)
    except Exception as e:
        logger.error(f"Error loading task {task_id}: {e}")
        return None


def save_task(task: Task) -> None:
    """Save a task to storage."""
    if not _validate_task_id(task.id):
        raise ValueError(f"Invalid task_id: {task.id!r}")

    tasks_dir = get_tasks_dir()
    tasks_dir.mkdir(parents=True, exist_ok=True)

    task_file = tasks_dir / f"{task.id}.json"

    tmp: str | None = None
    try:
        fd, tmp = tempfile.mkstemp(dir=tasks_dir, prefix=".tmp-")
        with os.fdopen(fd, "w") as f:
            json.dump(asdict(task), f, indent=2)
            # Flush data to disk before the rename: on XFS/btrfs a crash after
            # os.replace could otherwise leave an empty <id>.json.
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, task_file)
        fsync_directory(tasks_dir)
    except Exception as e:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        logger.error(f"Error saving task {task.id}: {e}")
        raise


def list_tasks(include_archived: bool = False) -> list[Task]:
    """List tasks from storage.

    Args:
        include_archived: If True, include archived tasks. Default False.
    """
    tasks_dir = get_tasks_dir()

    if not tasks_dir.exists():
        return []

    tasks = []
    for task_file in tasks_dir.glob("*.json"):
        task_id = task_file.stem
        task = load_task(task_id)
        if task and (include_archived or not task.archived):
            tasks.append(task)

    return sorted(tasks, key=lambda t: t.created_at, reverse=True)


def derive_task_status(task: Task) -> TaskStatus:
    """Derive task status from git/PR state and process information."""
    if not task.conversation_ids:
        return "pending"

    try:
        # Get the latest conversation
        latest_conv_id = task.conversation_ids[-1]

        # Check if conversation exists
        logdir = get_logs_dir() / latest_conv_id
        if not logdir.exists():
            return "failed"

        # Load conversation without lock for status check
        manager = LogManager.load(latest_conv_id, lock=False)

        # Check if process is active by looking for lock file
        lock_file = logdir / ".lock"
        if lock_file.exists():
            try:
                with open(lock_file, encoding="utf-8"):
                    pass  # If we can read it without blocking, no active process
            except OSError:
                # If we can't read it, likely an active process
                return "active"

        # Try to get git status for more accurate status determination
        if manager.workspace and manager.workspace.exists():
            git_workspace = manager.workspace

            git_workspace = _find_git_workspace(task, manager)

            try:
                git_info = get_git_status(git_workspace)
                if not git_info.get("error"):
                    return determine_task_status(task, git_info)
            except Exception as e:
                logger.debug(f"Could not get git status for task {task.id}: {e}")

        # Default to pending if no git status available
        return "pending"

    except Exception as e:
        logger.error(f"Error deriving status for task {task.id}: {e}")
        return "failed"


def _last_tool_call(conversation_id: str, reply: dict[str, Any]) -> str | None:
    """The tool that a logged reply called last, read with its conversation's tools."""
    config = ChatConfig.from_logdir(
        get_logs_dir() / conversation_id, create_workspace=False
    )
    tool_format = (reply.get("metadata") or {}).get("tool_format") or config.tool_format
    allowlist = None if config.tools is None else tuple(config.tools)
    return _last_tool_in(reply["content"], allowlist, tool_format)


@lru_cache(maxsize=256)
def _last_tool_in(
    content: str, allowlist: tuple[str, ...] | None, tool_format: ToolFormat | None
) -> str | None:
    """Kept per reply: the web UI asks every few seconds, and without MCP each
    ``get_toolchain`` discovers all tools again and repeats its warnings."""
    names = None if allowlist is None else list(allowlist)
    with tools_loaded_as(get_toolchain(names, strict=False, include_mcp=False)):
        calls = list(ToolUse.iter_from_content(content, tool_format))
    return calls[-1].tool if calls else None


def _is_answered(conversation_id: str) -> bool | None:
    """Whether gptme had the last word, or None without any message.

    A reply that calls a tool is not the last word, with or without the result
    after it: the server may have stopped while the tool ran. A system message
    after any other reply is a remark, such as a failed pre-commit check.
    """
    remark = False
    for row in iter_visible_rows_reversed(conversation_id):
        if row.get("role") == "system":
            remark = True
            continue
        if row.get("role") != "assistant" or row["content"].endswith(
            INTERRUPTED_SUFFIX
        ):
            return False
        return _last_tool_call(conversation_id, row) in (None, "complete")
    return False if remark else None


def get_task_activity(task: Task) -> TaskActivity | None:
    """What the task's latest conversation is doing right now.

    Unlike the status, this is never saved: it is about this moment.
    """
    if not task.conversation_ids:
        return None
    try:
        return _get_conversation_activity(task.conversation_ids[-1])
    except Exception:
        # One unreadable conversation must not take the whole list down
        logger.warning("Could not tell what task %s is doing", task.id, exc_info=True)
        return None


def _get_conversation_activity(conversation_id: str) -> TaskActivity | None:
    # A form is asked from inside a running tool, so it comes before "working"
    if list_pending_events(conversation_id):
        return "waiting"
    if (
        SessionManager.conversation_generating(conversation_id)
        or SessionManager.conversation_executing_current_tools(conversation_id)
        or _has_queued_execution(conversation_id)
    ):
        return "working"
    if any(
        session.pending_tools
        for session in SessionManager.get_sessions_for_conversation(conversation_id)
    ) or has_saved_approvals(conversation_id):
        return "waiting"
    answered = _is_answered(conversation_id)
    if answered is None:
        return None
    return "answered" if answered else "unanswered"


def get_task_info(task: Task) -> dict[str, Any]:
    """Get comprehensive task information with derived data."""
    current_status = task.status

    # Only derive status if we can potentially progress
    derived_status = derive_task_status(task)
    if is_status_progression(current_status, derived_status):
        task.status = derived_status

    result = asdict(task)
    result["activity"] = get_task_activity(task)

    if task.conversation_ids:
        try:
            # Get active conversation info
            active_conv_id = task.conversation_ids[-1]
            manager = LogManager.load(active_conv_id, lock=False)

            # Add workspace info
            result["workspace"] = str(manager.workspace)

            # Add conversation info
            result["conversation"] = {
                "id": active_conv_id,
                "name": manager.name,
                "message_count": len(manager.log.messages),
            }

            # Try to get git info from the actual git repository
            git_workspace = manager.workspace
            if manager.workspace.exists():
                git_workspace = _find_git_workspace(task, manager)

                try:
                    git_info = get_git_status(git_workspace)
                    result["git"] = git_info
                    logger.debug(f"Git info for task {task.id}: {git_info}")

                    # Update task status based on git info only if it's a valid progression
                    git_based_status = determine_task_status(task, git_info)
                    if git_based_status != task.status and is_status_progression(
                        task.status, git_based_status
                    ):
                        logger.debug(
                            f"Updating task {task.id} status from {task.status} to {git_based_status}"
                        )
                        task.status = git_based_status
                        result["status"] = git_based_status

                except Exception as e:
                    logger.error(f"Error getting git status for {task.id}: {e}")
                    result["git"] = {"error": f"Could not get git status: {e}"}
            else:
                result["git"] = {"error": "Workspace does not exist"}

        except Exception as e:
            logger.error(f"Error getting task info for {task.id}: {e}")
            result["error"] = f"Error getting task info: {e}"

    return result


def is_status_progression(current: TaskStatus, new: TaskStatus) -> bool:
    """Check if status transition is a valid progression."""
    # Define valid status progressions
    progressions = {
        "pending": ["active", "completed", "failed"],
        "active": ["pending", "completed", "failed"],
        "completed": [],  # No regression from completed
        "failed": ["pending"],  # Allow retry from failed
    }

    return new in progressions.get(current, [])


def _parse_utc(timestamp: str) -> datetime:
    """Parse an ISO timestamp; older tasks stored one without a timezone, which was UTC."""
    parsed = datetime.fromisoformat(timestamp)
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _pr_closed_before_task(task: Task, git_info: dict[str, Any]) -> bool:
    """Whether the branch's PR was over before the task began.

    A task in an existing checkout starts on whatever branch is checked out there,
    and that branch's old PR says nothing about the task.
    """
    closed_at = git_info.get("pr_closed_at")
    if not closed_at:
        return False
    return _parse_utc(closed_at) < _parse_utc(task.created_at)


def determine_task_status(
    task: Task, git_info: dict[str, Any] | None = None
) -> TaskStatus:
    """Determine task status based on git info and other conditions."""
    try:
        # If we have git info with PR status, use that
        if (
            git_info
            and git_info.get("pr_status")
            and not _pr_closed_before_task(task, git_info)
        ):
            pr_status = git_info.get("pr_status")
            pr_merged = git_info.get("pr_merged", False)

            if pr_merged or pr_status == "MERGED":
                return "completed"
            if pr_status == "CLOSED":
                return "failed"  # Closed without merge
            if pr_status == "OPEN":
                # PR is open, waiting for review
                return "pending"

        # Check if task has any associated commits
        if git_info:
            recent_commits = git_info.get("recent_commits", [])
            files_changed = git_info.get("diff_stats", {}).get("files_changed", 0)

            if recent_commits or files_changed > 0:
                # Work has been done
                return "pending"

        # Default to pending for new tasks
        return "pending"

    except Exception as e:
        logger.error(f"Error determining task status: {e}")
        return task.status  # Return current status if error


def get_git_status(workspace_path: Path) -> dict[str, Any]:
    """Get git status for a workspace."""
    try:
        logger.debug(f"Getting git status for workspace: {workspace_path}")

        # Check if workspace exists
        if not workspace_path.exists():
            logger.warning(f"Workspace path does not exist: {workspace_path}")
            return {"error": f"Workspace path does not exist: {workspace_path}"}

        # Check if it's a git repository
        result = subprocess.run(
            [*git_inspect_cmd(), "rev-parse", "--git-dir"],
            cwd=workspace_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env=git_inspect_env(),
        )

        if result.returncode != 0:
            logger.warning(f"Not a git repository: {workspace_path}")
            return {"error": f"Not a git repository: {workspace_path}"}

        # Get current branch
        branch_result = subprocess.run(
            [*git_inspect_cmd(), "branch", "--show-current"],
            cwd=workspace_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env=git_inspect_env(),
        )

        current_branch = (
            branch_result.stdout.strip() if branch_result.returncode == 0 else "unknown"
        )
        logger.debug(f"Current branch for {workspace_path}: {current_branch}")

        # Get status
        status_result = subprocess.run(
            [
                *git_inspect_cmd(workspace_path),
                "status",
                "--porcelain",
                "--ignore-submodules=dirty",
            ],
            cwd=workspace_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env=git_inspect_env(),
        )

        files = []
        if status_result.returncode == 0 and status_result.stdout.strip():
            files = [line.strip() for line in status_result.stdout.strip().split("\n")]

        # Determine upstream branch (try common default branches)
        upstream_branch = None
        for candidate in ["origin/main", "origin/master", "origin/develop"]:
            check_result = subprocess.run(
                [*git_inspect_cmd(), "rev-parse", "--verify", candidate],
                cwd=workspace_path,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
                env=git_inspect_env(),
            )
            if check_result.returncode == 0:
                upstream_branch = candidate
                break

        # Get diff statistics (lines added/removed since the branch left upstream).
        # Three dots: compared with upstream itself, what others have merged there
        # since would count as this branch's changes, the wrong way round.
        diff_stats = {"files_changed": 0, "lines_added": 0, "lines_removed": 0}
        if upstream_branch:
            diff_stat_result = subprocess.run(
                [*git_inspect_cmd(), "diff", "--stat", f"{upstream_branch}...HEAD"],
                cwd=workspace_path,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
                env=git_inspect_env(),
            )

            # Parse diff stats
            if diff_stat_result.returncode == 0 and diff_stat_result.stdout.strip():
                diff_output = diff_stat_result.stdout.strip()
                lines = diff_output.split("\n")

                # Parse the summary line (e.g., "3 files changed, 45 insertions(+), 2 deletions(-)")
                if lines:
                    summary_line = lines[-1]
                    if "changed" in summary_line:
                        # Extract numbers from summary
                        files_match = re.search(r"(\d+) files? changed", summary_line)
                        added_match = re.search(
                            r"(\d+) insertions?\(\+\)", summary_line
                        )
                        removed_match = re.search(
                            r"(\d+) deletions?\(-\)", summary_line
                        )

                        if files_match:
                            diff_stats["files_changed"] = int(files_match.group(1))
                        if added_match:
                            diff_stats["lines_added"] = int(added_match.group(1))
                        if removed_match:
                            diff_stats["lines_removed"] = int(removed_match.group(1))

        # Get commits that are on current branch but not on upstream
        commits = []
        if upstream_branch:
            log_result = subprocess.run(
                [*git_inspect_cmd(), "log", "--oneline", f"{upstream_branch}..HEAD"],
                cwd=workspace_path,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
                env=git_inspect_env(),
            )

            if log_result.returncode == 0 and log_result.stdout.strip():
                commits = log_result.stdout.strip().split("\n")
        else:
            # Fallback: show recent commits if no upstream found
            log_result = subprocess.run(
                [*git_inspect_cmd(), "log", "--oneline", "-5"],
                cwd=workspace_path,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
                env=git_inspect_env(),
            )

            if log_result.returncode == 0 and log_result.stdout.strip():
                commits = log_result.stdout.strip().split("\n")

        # Try to get remote info for PR detection
        remote_result = subprocess.run(
            [*git_inspect_cmd(), "config", "--get", "remote.origin.url"],
            cwd=workspace_path,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env=git_inspect_env(),
        )

        remote_url = (
            remote_result.stdout.strip() if remote_result.returncode == 0 else None
        )

        # Try to get PR info using gh CLI
        pr_url = None
        pr_status = None
        pr_merged = False
        pr_closed_at = None
        try:
            pr_result = subprocess.run(
                [
                    "gh",
                    "pr",
                    "view",
                    "--json",
                    "url,state,mergedAt,closedAt",
                    "-q",
                    '.url + "|" + .state + "|" + (.mergedAt != null | tostring) + "|" + (.closedAt // "")',
                ],
                cwd=workspace_path,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if pr_result.returncode == 0 and pr_result.stdout.strip():
                parts = pr_result.stdout.strip().split("|")
                if len(parts) >= 3:
                    pr_url = parts[0]
                    pr_status = parts[1]  # OPEN, MERGED, CLOSED
                    pr_merged = parts[2].lower() == "true"
                    pr_closed_at = (parts[3] if len(parts) > 3 else "") or None
                    logger.debug(
                        f"Found PR: {pr_url}, status: {pr_status}, merged: {pr_merged}"
                    )
        except Exception as e:
            logger.debug(f"Could not get PR info: {e}")

        git_info = {
            "branch": current_branch,
            "clean": len(files) == 0,
            "files": files,
            "remote_url": remote_url,
            "pr_url": pr_url,
            "pr_status": pr_status,  # OPEN, MERGED, CLOSED
            "pr_merged": pr_merged,
            "pr_closed_at": pr_closed_at,
            "diff_stats": diff_stats,
            "recent_commits": commits,
        }

        logger.debug(f"Git info for {workspace_path}: {git_info}")
        return git_info

    except Exception as e:
        logger.error(f"Error getting git status for {workspace_path}: {e}")
        return {"error": f"Could not get git status: {e}"}


def create_task_conversation(task: Task, workspace: Path | None = None) -> str:
    """Create a conversation for a task.

    Args:
        task: The task to create a conversation for
        workspace: Existing folder to work in. Without it the task gets its own.
    """
    if not _validate_task_id(task.id):
        raise ValueError(f"Invalid task_id: {task.id!r}")

    # Use simple incremental suffix instead of timestamp
    suffix = len(task.conversation_ids)
    conversation_id = f"{task.id}-{suffix}"
    logdir = get_logs_dir() / conversation_id

    # Create conversation directory (but not workspace subdirectory yet)
    logdir.mkdir(parents=True, exist_ok=True)

    # Without a chosen folder, use the task-level workspace
    # (all conversations for this task will share it)
    not_cloned = False
    if workspace is None:
        workspace = setup_task_workspace(task.id, task.target_repo)
        # A clone gets a folder of its own inside the task's.
        not_cloned = bool(task.target_repo) and workspace == (
            get_tasks_dir() / task.id / "workspace"
        )

    # The server's --tools allowlist bounds this conversation (None when
    # unrestricted), so /config and the prompt show what a step will load.
    tools = SessionManager.clamp_to_server_tools(None)
    chat_config = ChatConfig(
        name=task.content[:50] + "..." if len(task.content) > 50 else task.content,
        workspace=workspace,
        tools=tools,
        run_kind=declared_run_kind(),
        _logdir=logdir,
    )

    task_prompt = f"Task: {task.content}"
    if task.target_type == "pr" and task.target_repo:
        task_prompt += f"\n\nTarget: Create a PR in {task.target_repo}"
    if not_cloned:
        task_prompt += (
            f"\n\nNote: gptme could not clone {task.target_repo}, so its files are "
            "not in this folder. The name must have the form owner/repo and may be "
            "misspelled, the repository may be private, or the network may be down. "
            "Tell the user before doing anything that needs the repository."
        )

    from .api_v2 import (
        _effective_model,
        _invalidate_conversations_cache,
        _resolve_prompt_tool_format,
    )

    # Create initial system messages
    messages = get_prompt(
        tools=list(get_toolchain(tools, strict=False)),
        interactive=True,
        tool_format=_resolve_prompt_tool_format(chat_config),
        model=_effective_model(chat_config),
        prompt="full",
        workspace=workspace,
        agent_path=None,
        initial_prompt=task_prompt,
    )

    messages.append(Message("user", task_prompt))

    # Create and write conversation
    with LogManager(messages, logdir=logdir) as manager:
        manager.write()

    # Save chat config
    chat_config.save()
    _invalidate_conversations_cache()

    return conversation_id


def setup_task_workspace(task_id: str, target_repo: str | None = None) -> Path:
    """Setup workspace for task. All conversations for this task will share this workspace."""
    if not _validate_task_id(task_id):
        raise ValueError(f"Invalid task_id: {task_id!r}")

    # Use task-level workspace that all conversations for this task will share
    task_dir = get_tasks_dir() / task_id
    workspace = task_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)

    if target_repo and "/" in target_repo:
        # Validate target_repo format (owner/repo)
        # "owner/.." would be the folder above the workspace.
        if not re.match(
            r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$", target_repo
        ) or target_repo.endswith("/.."):
            logger.error(f"Invalid target_repo format: {target_repo}")
            return workspace

        # Clone target repository into workspace
        repo_name = target_repo.split("/")[-1]
        repo_path = workspace / repo_name

        if not repo_path.exists():
            try:
                subprocess.run(
                    [
                        GIT_CMD,
                        "clone",
                        f"https://github.com/{target_repo}.git",
                        str(repo_path),
                    ],
                    check=True,
                    timeout=300,  # 5 minute timeout for clone operations
                    # GitHub asks for a login when a repository doesn't exist.
                    # Nobody answers on the server's terminal, so fail at once.
                    env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                )
                logger.info(f"Cloned {target_repo} to {repo_path}")
                return repo_path
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                logger.error(f"Failed to clone {target_repo}: {e}")
                # Fallback to empty workspace
                return workspace

        return repo_path
    # Return empty workspace
    return workspace


# API Endpoints
# -------------


@tasks_api.route("/api/v2/tasks")
@require_auth
@api_doc_simple(
    responses={200: TaskListResponse, 400: ErrorResponse, 500: ErrorResponse},
    tags=["tasks"],
)
def api_tasks_list():
    """List all tasks.

    List tasks with their cached status information.
    Archived tasks are excluded by default; include ?include_archived=true to show them.
    Filter by cached status with ?status=pending|active|completed|failed.
    """
    try:
        archived_str = flask.request.args.get("include_archived", "false")
        include_archived = archived_str.lower() in ("true", "1")

        status_filter = flask.request.args.get("status")
        if status_filter is not None:
            valid_statuses = get_args(TaskStatus)
            if status_filter not in valid_statuses:
                return flask.jsonify(
                    {"error": f"status must be one of: {', '.join(valid_statuses)}"}
                ), 400

        tasks = list_tasks(include_archived=include_archived)

        if status_filter is not None:
            tasks = [t for t in tasks if t.status == status_filter]

        # Return with stored status (no side effects in GET)
        tasks_info = [
            {**asdict(task), "activity": get_task_activity(task)} for task in tasks
        ]
        return flask.jsonify({"tasks": tasks_info})

    except Exception as e:
        logger.error(f"Error listing tasks: {e}")
        return flask.jsonify({"error": f"Error listing tasks: {e}"}), 500


@tasks_api.route("/api/v2/tasks", methods=["POST"])
@require_auth
@api_doc_simple(
    request_body=TaskCreateRequest,
    responses={201: TaskResponse, 400: ErrorResponse, 500: ErrorResponse},
    tags=["tasks"],
)
def api_tasks_create():
    """Create a new task.

    Create a new task with the specified content and configuration.
    A conversation will be automatically created for the task.
    """
    req_json = flask.request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "Request body must be a JSON object"}), 400

    if "content" not in req_json:
        return flask.jsonify({"error": "Missing required field: content"}), 400

    if not isinstance(req_json["content"], str):
        return flask.jsonify({"error": "content must be a string"}), 400

    # Validate target_type if provided
    valid_target_types = get_args(TargetType)
    target_type = req_json.get("target_type", "stdout")
    if target_type not in valid_target_types:
        return flask.jsonify(
            {"error": f"target_type must be one of: {', '.join(valid_target_types)}"}
        ), 400

    # Validate target_repo if provided
    target_repo = req_json.get("target_repo")
    if target_repo is not None and not isinstance(target_repo, str):
        return flask.jsonify({"error": "target_repo must be a string"}), 400

    # Validate metadata if provided
    metadata = req_json.get("metadata", {})
    if not isinstance(metadata, dict):
        return flask.jsonify({"error": "metadata must be an object"}), 400

    try:
        workspace = _parse_workspace(req_json.get("workspace"))
    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400

    try:
        # Generate task ID with a short random suffix to prevent collisions
        # when two tasks are created within the same second.
        task_id = f"task-{datetime.now(tz=timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"

        # Create task
        task = Task(
            id=task_id,
            content=req_json["content"],
            created_at=datetime.now(tz=timezone.utc).isoformat(),
            status="pending",
            target_type=target_type,
            target_repo=target_repo,
            conversation_ids=[],
            metadata=metadata,
        )

        # Create initial conversation
        conversation_id = create_task_conversation(task, workspace)
        task.conversation_ids = [conversation_id]

        # Save task
        save_task(task)

        logger.info(f"Created task {task_id} with conversation {conversation_id}")

        return flask.jsonify(get_task_info(task)), 201

    except Exception as e:
        logger.error(f"Error creating task: {e}")
        return flask.jsonify({"error": f"Error creating task: {e}"}), 500


@tasks_api.route("/api/v2/tasks/<string:task_id>")
@require_auth
@api_doc_simple(
    responses={200: TaskResponse, 404: ErrorResponse, 500: ErrorResponse},
    tags=["tasks"],
)
def api_tasks_get(task_id: str):
    """Get detailed task information.

    Retrieve comprehensive information about a task including git status,
    conversation details, and derived status information.
    """
    if err := _validate_task_id_response(task_id):
        return err
    task = load_task(task_id)
    if not task:
        return flask.jsonify({"error": f"Task not found: {task_id}"}), 404

    try:
        original_status = task.status
        task_info = get_task_info(task)

        # Persist updated status if it changed
        if task.status != original_status:
            save_task(task)
            logger.info(
                f"Updated task {task_id} status from {original_status} to {task.status}"
            )

        return flask.jsonify(task_info)
    except Exception as e:
        logger.error(f"Error getting task {task_id}: {e}")
        return flask.jsonify({"error": f"Error getting task: {e}"}), 500


@tasks_api.route("/api/v2/tasks/<string:task_id>", methods=["PUT"])
@require_auth
@api_doc_simple(
    request_body=TaskUpdateRequest,
    responses={
        200: TaskResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["tasks"],
)
def api_tasks_update(task_id: str):
    """Update task metadata.

    Update task content, target type, target repository, or metadata.
    Only provided fields will be updated.
    """
    if err := _validate_task_id_response(task_id):
        return err
    task = load_task(task_id)
    if not task:
        return flask.jsonify({"error": f"Task not found: {task_id}"}), 404

    req_json = flask.request.get_json(silent=True)
    if req_json is None:
        return flask.jsonify({"error": "No JSON data provided"}), 400
    if not isinstance(req_json, dict):
        return flask.jsonify({"error": "Request body must be a JSON object"}), 400

    # Reject unknown/unsupported fields to prevent silent no-ops
    allowed_fields = {"content", "target_type", "target_repo", "metadata"}
    # Check `status` first (before the generic unknown-fields guard) so callers
    # get an actionable message instead of the generic "unknown field(s): status".
    if "status" in req_json:
        return flask.jsonify(
            {
                "error": "status cannot be set directly; it is derived from conversation and git state. Use the archive endpoint to archive a task."
            }
        ), 400
    unknown_fields = set(req_json) - allowed_fields
    if unknown_fields:
        return flask.jsonify(
            {"error": f"unknown field(s): {', '.join(sorted(unknown_fields))}"}
        ), 400

    # Validate field types before applying
    if "content" in req_json and not isinstance(req_json["content"], str):
        return flask.jsonify({"error": "content must be a string"}), 400

    valid_target_types = get_args(TargetType)
    if "target_type" in req_json and req_json["target_type"] not in valid_target_types:
        return flask.jsonify(
            {"error": f"target_type must be one of: {', '.join(valid_target_types)}"}
        ), 400

    if (
        "target_repo" in req_json
        and req_json["target_repo"] is not None
        and not isinstance(req_json["target_repo"], str)
    ):
        return flask.jsonify({"error": "target_repo must be a string or null"}), 400

    if "metadata" in req_json and not isinstance(req_json["metadata"], dict):
        return flask.jsonify({"error": "metadata must be an object"}), 400

    try:
        # Update allowed fields
        if "content" in req_json:
            task.content = req_json["content"]
        if "target_type" in req_json:
            task.target_type = req_json["target_type"]
        if "target_repo" in req_json:
            task.target_repo = req_json["target_repo"]
        if "metadata" in req_json:
            task.metadata.update(req_json["metadata"])

        save_task(task)

        return flask.jsonify(get_task_info(task))

    except Exception as e:
        logger.error(f"Error updating task {task_id}: {e}")
        return flask.jsonify({"error": f"Error updating task: {e}"}), 500


@tasks_api.route("/api/v2/tasks/<string:task_id>/archive", methods=["POST"])
@require_auth
@api_doc_simple(
    responses={
        200: StatusResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["tasks"],
)
def api_tasks_archive(task_id: str):
    """Archive a task.

    Archive a task to hide it from active view while preserving all data.
    Archived tasks can be restored using the unarchive endpoint.
    """
    if err := _validate_task_id_response(task_id):
        return err
    task = load_task(task_id)
    if not task:
        return flask.jsonify({"error": f"Task not found: {task_id}"}), 404

    try:
        if task.archived:
            return flask.jsonify({"error": "Task is already archived"}), 400

        task.archived = True
        save_task(task)

        logger.info(f"Archived task {task_id}")
        return flask.jsonify({"status": "ok", "message": f"Task {task_id} archived"})

    except Exception as e:
        logger.error(f"Error archiving task {task_id}: {e}")
        return flask.jsonify({"error": f"Error archiving task: {e}"}), 500


@tasks_api.route("/api/v2/tasks/<string:task_id>/unarchive", methods=["POST"])
@require_auth
@api_doc_simple(
    responses={
        200: StatusResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["tasks"],
)
def api_tasks_unarchive(task_id: str):
    """Unarchive a task.

    Restore an archived task to active view, making it visible
    in the standard task listings again.
    """
    if err := _validate_task_id_response(task_id):
        return err
    task = load_task(task_id)
    if not task:
        return flask.jsonify({"error": f"Task not found: {task_id}"}), 404

    try:
        if not task.archived:
            return flask.jsonify({"error": "Task is not archived"}), 400

        task.archived = False
        save_task(task)

        logger.info(f"Unarchived task {task_id}")
        return flask.jsonify({"status": "ok", "message": f"Task {task_id} unarchived"})

    except Exception as e:
        logger.error(f"Error unarchiving task {task_id}: {e}")
        return flask.jsonify({"error": f"Error unarchiving task: {e}"}), 500
