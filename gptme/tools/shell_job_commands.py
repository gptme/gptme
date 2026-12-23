"""Job-control handlers behind the typed ``jobs`` tool.

``job_output``, ``job_wait``, ``job_stop`` and ``jobs_list`` call these; the job
registry and lifecycle live in ``shell_background``.
"""

import re
import subprocess
from collections.abc import Generator

from ..hooks._policy_block import policy_block_message
from ..message import Message
from .shell_background import (
    control_commands_help,
    format_job_output,
    get_background_job,
    list_background_jobs,
    start_background_job,
)


def execute_bg_command(
    command: str, memory_limit: int | None = None
) -> Generator[Message, None, None]:
    """Start a command as a background job."""
    from .shell_validation import format_denylist_denial, is_denylisted

    if not command.strip():
        yield Message("system", "Usage: `bg <command>`\n\nExample: `bg npm run dev`")
        return

    # Check if command is denylisted - blocked even for background jobs
    is_denied, deny_reason, matched_cmd = is_denylisted(command)
    if is_denied:
        yield policy_block_message(
            "denylist-bg",
            format_denylist_denial(
                matched_cmd, deny_reason, label="Background command denied"
            ),
        )
        return

    try:
        job = start_background_job(command, memory_limit=memory_limit)
    except (OSError, RuntimeError) as exc:
        # RuntimeError: the configured sandbox backend is unavailable. Report it
        # like any other spawn failure instead of letting it escape the tool.
        yield Message("system", f"Error: Failed to start background job: {exc}")
        return
    yield Message(
        "system",
        f"Started background job **#{job.id}**: `{command}`\n\n"
        + control_commands_help(job.id),
    )


def execute_jobs_command() -> Generator[Message, None, None]:
    """List all background jobs."""
    jobs = list_background_jobs()
    if not jobs:
        yield Message("system", "No background jobs running.")
        return

    lines = ["**Background Jobs:**\n"]
    for job in jobs:
        status = "🟢 Running" if job.is_running() else "⚫ Finished"
        elapsed = job.elapsed_time()
        if elapsed < 60:
            time_str = f"{elapsed:.1f}s"
        else:
            time_str = f"{elapsed / 60:.1f}m"
        lines.append(
            f"- **#{job.id}** [{status}] ({time_str}): `{job.command[:50]}{'...' if len(job.command) > 50 else ''}`"
        )

    yield Message("system", "\n".join(lines))


def execute_output_command(job_id_str: str) -> Generator[Message, None, None]:
    """Show output from a background job."""
    parts = job_id_str.split()
    incremental = False
    if len(parts) == 2 and parts[1] == "--new":
        incremental = True
    elif len(parts) != 1:
        yield Message("system", "Usage: `job_output(job_id, new=False)`")
        return

    try:
        job_id = int(parts[0])
    except ValueError:
        yield Message(
            "system",
            f"Invalid job ID: `{job_id_str}`. Use `jobs_list()` to list active jobs.",
        )
        return

    job = get_background_job(job_id)
    if not job:
        yield Message(
            "system",
            f"No job with ID #{job_id}. Use `jobs_list()` to list active jobs.",
        )
        return

    from ..config import get_config

    # Sample completion before reading: a live snapshot must remain conservative
    # even if the reader finishes immediately after we captured it.
    complete = not job.is_running() and job.is_output_complete()
    stdout, stderr = job.get_output(
        incremental=incremental,
        line_context=bool(
            get_config().get_env_bool("GPTME_SHELL_REDACT_SECRETS", True)
        ),
    )
    if job.is_running():
        status = "Running"
    elif not job.is_output_complete():
        status = (
            f"Finished (exit code: {job.process.returncode}; output still draining)"
        )
    else:
        status = f"Finished (exit code: {job.process.returncode})"
    elapsed = job.elapsed_time()

    msg = f"**Job #{job_id}** - {status} ({elapsed:.1f}s)\n"
    msg += f"Command: `{job.command}`\n\n"
    if not job.is_running() and job.kill_reason:
        # A guard-killed job's exit code alone (e.g. -15) doesn't say why.
        msg += f"{job.kill_reason}\n\n"
    if not job.is_running() and not job.is_output_complete():
        msg += (
            "The command exited, but a descendant still holds an output pipe. "
            f"Use `job_wait({job_id})` again or `job_output({job_id}, new=True)` to collect "
            "the remaining output.\n\n"
        )

    if stdout or stderr:
        # Incremental get_output already omits only a slice at the eviction
        # boundary; later slices must keep their first new line.
        msg += (
            format_job_output(
                job,
                stdout,
                stderr,
                omit_evicted_prefix=not incremental,
                complete=complete,
            )
            + "\n\n"
        )
    else:
        msg += "No new output.\n" if incremental else "No output yet.\n"

    yield Message("system", msg)


def execute_wait_command(
    job_id_str: str, timeout_str: str | None = None
) -> Generator[Message, None, None]:
    """Wait for a background job to finish, up to an optional timeout."""
    try:
        job_id = int(job_id_str)
    except ValueError:
        yield Message(
            "system",
            f"Invalid job ID: `{job_id_str}`. Use `jobs_list()` to list active jobs.",
        )
        return

    timeout: float | None = None
    if timeout_str is not None:
        match = re.fullmatch(r"(\d+(?:\.\d+)?)([smh]?)", timeout_str.lower())
        if not match:
            yield Message(
                "system",
                "Invalid timeout. Use seconds or a suffix such as `30s`, `2m`, or `1h`.",
            )
            return
        value = float(match.group(1))
        multiplier = {"": 1, "s": 1, "m": 60, "h": 3600}[match.group(2)]
        timeout = value * multiplier

    job = get_background_job(job_id)
    if not job:
        yield Message(
            "system",
            f"No job with ID #{job_id}. Use `jobs_list()` to list active jobs.",
        )
        return

    try:
        job.process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        yield Message(
            "system",
            f"Job #{job_id} is still running after {timeout_str}. "
            f"Use `job_wait({job_id})` to keep waiting or `job_output({job_id}, new=True)` to poll output.",
        )
        return

    if job._reader_thread and job._reader_thread.is_alive():
        job._reader_thread.join(timeout=1.0)
    yield from execute_output_command(str(job_id))


def execute_kill_command(job_id_str: str) -> Generator[Message, None, None]:
    """Terminate a background job."""
    try:
        job_id = int(job_id_str)
    except ValueError:
        yield Message(
            "system",
            f"Invalid job ID: `{job_id_str}`. Use `jobs_list()` to list active jobs.",
        )
        return

    job = get_background_job(job_id)
    if not job:
        yield Message(
            "system",
            f"No job with ID #{job_id}. Use `jobs_list()` to list active jobs.",
        )
        return

    if not job.is_running():
        reason = f" {job.kill_reason}" if job.kill_reason else ""
        yield Message(
            "system",
            f"Job #{job_id} is already finished (exit code: {job.process.returncode}).{reason}",
        )
        return

    job.kill()
    yield Message("system", f"Terminated job #{job_id}: `{job.command}`")
