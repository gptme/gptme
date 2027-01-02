"""
Control background jobs started with the shell tool's ``background=true``.

Jobs are started by the shell tool and controlled here, through typed calls.
The shell tool runs everything as Bash and never parses job controls out of
shell text, so ``kill``, ``jobs``, ``wait`` and ``output`` always mean what Bash
says they mean.

Functions: ``jobs_list()``, ``job_output(job_id, new=False)``,
``job_wait(job_id, timeout=None)`` and ``job_stop(job_id)``.

A job's exit code and output are reported automatically when it finishes: a
notice in an interactive session, a completion prompt/hook in a non-interactive
one. Do not call ``job_wait`` just to wait: use it only to deliberately block
the current turn.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from ..message import Message
from .base import ToolSpec, ToolUse

if TYPE_CHECKING:
    from collections.abc import Iterable


def _joined(messages: Iterable[Message]) -> Message:
    return Message("system", "\n\n".join(m.content for m in messages))


def jobs_list() -> Message:
    """List background jobs."""
    from .shell_background import execute_jobs_command

    return _joined(execute_jobs_command())


def job_output(job_id: int, new: bool = False) -> Message:
    """Show a job's output (``new=True``: only since the last check).

    Args:
        job_id: The managed job ID (not a PID).
        new: Only output produced since the last ``job_output`` call.
    """
    from .shell_background import execute_output_command

    return _joined(execute_output_command(f"{int(job_id)}" + (" --new" if new else "")))


def _timeout_text(timeout: str | float) -> str:
    """Spell a timeout in the wait grammar (``\\d+(\\.\\d+)?`` plus a suffix).

    ``str(1e-05)`` is ``'1e-05'`` and ``f"{5e-07:f}"`` rounds to ``'0.000000'``;
    ``Decimal(repr(x))`` keeps every digit in fixed-point.
    """
    if isinstance(timeout, float):
        return format(Decimal(repr(timeout)), "f")
    return str(timeout)


def job_wait(job_id: int, timeout: str | float | None = None) -> Message:
    """Wait for a job to finish, then show its output.

    Args:
        job_id: The managed job ID (not a PID).
        timeout: Seconds, or a string such as ``"30s"``, ``"2m"`` or ``"1h"``.
            Without one, wait until the job ends.
    """
    from .python import suspend_inprocess_session_cwd
    from .shell_background import execute_wait_command

    timeout_text = None if timeout is None else _timeout_text(timeout)
    # Other conversations on this server need the cell's lock to run Python.
    with suspend_inprocess_session_cwd():
        return _joined(execute_wait_command(str(int(job_id)), timeout_text))


def job_stop(job_id: int) -> Message:
    """Terminate a job.

    Args:
        job_id: The managed job ID (not a PID).
    """
    from .shell_background import execute_kill_command

    return _joined(execute_kill_command(str(int(job_id))))


def examples(tool_format):
    return f"""
> User: stop the training run
> Assistant: The shell reported it as job 1. I'll stop it with the jobs tool, not Bash `kill`:
{ToolUse("ipython", [], "job_stop(1)").to_output(tool_format)}
> System: Terminated job #1: `python train.py`
"""


instructions = """
Control jobs started by the shell tool's `background: true`. IDs are managed job
IDs, not PIDs; Bash `kill`, `jobs` and `wait` do not touch them.
""".strip()

tool = ToolSpec(
    name="jobs",
    desc="Control background jobs started by the shell tool",
    instructions=instructions,
    instructions_format={
        "tool": "Control shell background jobs by managed job ID (not PID).",
    },
    examples=examples,
    functions=[jobs_list, job_output, job_wait, job_stop],
)

__doc__ = tool.get_doc(__doc__)
