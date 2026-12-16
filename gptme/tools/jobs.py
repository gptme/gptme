"""
Control background jobs started with the shell tool's ``background=true``.

Jobs are started by the shell tool and controlled here, through typed calls.
The shell tool runs everything as Bash and never parses job controls out of
shell text, so ``kill``, ``jobs``, ``wait`` and ``output`` always mean what Bash
says they mean.

Functions: ``jobs_list()``, ``job_output(job_id, new=False)``,
``job_wait(job_id, timeout=None)`` and ``job_stop(job_id)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..message import Message
from .base import ToolSpec, ToolUse

if TYPE_CHECKING:
    from collections.abc import Iterable


def _joined(messages: Iterable[Message]) -> Message:
    return Message("system", "\n\n".join(m.content for m in messages))


def jobs_list() -> Message:
    """List this conversation's background jobs and whether each is running."""
    from .shell_background import execute_jobs_command

    return _joined(execute_jobs_command())


def job_output(job_id: int, new: bool = False) -> Message:
    """Show a background job's output; ``new=True`` shows only output since the last check.

    Args:
        job_id: The managed job ID (not a PID).
        new: Only output produced since the last ``job_output`` call.
    """
    from .shell_background import execute_output_command

    return _joined(execute_output_command(f"{int(job_id)}" + (" --new" if new else "")))


def job_wait(job_id: int, timeout: str | float | None = None) -> Message:
    """Block until a background job finishes, then show its output.

    Args:
        job_id: The managed job ID (not a PID).
        timeout: Seconds, or a string such as ``"30s"``, ``"2m"`` or ``"1h"``.
            Without one, wait until the job ends.
    """
    from .shell_background import execute_wait_command

    return _joined(
        execute_wait_command(
            str(int(job_id)), None if timeout is None else str(timeout)
        )
    )


def job_stop(job_id: int) -> Message:
    """Terminate a background job.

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

> User: how is it going?
> Assistant:
{ToolUse("ipython", [], "job_output(1, new=True)").to_output(tool_format)}
> System: **Job #1** - Running (185.2s)
> Command: `python train.py`
>
> ```stdout
> epoch 3/10 loss=0.412
> ```
"""


instructions = """
Start long work with the shell tool's `background: true`; it returns a job ID.
Control it here: `jobs_list()`, `job_output(id, new=False)`,
`job_wait(id, timeout=None)`, `job_stop(id)`. The ID is a managed job ID, not a PID
or a Bash job number. Bash `kill`, `jobs`, `wait` and `output` are plain Bash and do
not touch managed jobs. Exit and output are also reported automatically.
""".strip()

tool = ToolSpec(
    name="jobs",
    desc="Control background jobs started by the shell tool",
    instructions=instructions,
    instructions_format={
        "tool": "Control shell background jobs: jobs_list(), job_output(job_id, new), "
        "job_wait(job_id, timeout), job_stop(job_id). IDs are managed job IDs, not PIDs.",
    },
    examples=examples,
    functions=[jobs_list, job_output, job_wait, job_stop],
)

__doc__ = tool.get_doc(__doc__)
