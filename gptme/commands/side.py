"""Commands that can run while the agent works, beside its turn.

A turn owns the log and ``sys.stdout``. The usual path appends the command to
the log and takes it back, and redirects the output of the whole process; from
a second thread it could take back a message of the agent instead. These
commands only read the log, and return their output as text.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from .base import CommandContext
from .llm import answer_side_question, cmd_context, cmd_tokens
from .meta import _gen_help

if TYPE_CHECKING:
    from ..logmanager import LogManager


def _console_output(
    handler: Callable[[CommandContext], None],
) -> Callable[[CommandContext], str]:
    def run(ctx: CommandContext) -> str:
        from ..util import console  # fmt: skip

        # Rich keeps a buffer per thread, so this takes nothing from the turn.
        with console.capture() as captured:
            handler(ctx)
        return captured.get()

    return run


def _help(ctx: CommandContext) -> str:
    return "\n".join(_gen_help(session=True))


def _feedback(ctx: CommandContext) -> str:
    from ..tools import has_tool  # fmt: skip
    from ..tools.feedback import execute_feedback  # fmt: skip

    if not has_tool("feedback"):
        return "/feedback needs the feedback tool, which is not loaded."
    # Shown and not logged: it could land between a tool call and its result.
    return "\n".join(m.content for m in execute_feedback(ctx.full_args, None, None))


SIDE_COMMANDS: dict[str, Callable[[CommandContext], str]] = {
    "btw": answer_side_question,
    "context": _console_output(cmd_context),
    "cost": _console_output(cmd_tokens),
    "feedback": _feedback,
    "help": _help,
    "tokens": _console_output(cmd_tokens),
}


def run_side_command(text: str, manager: "LogManager") -> str:
    """Run a command of ``SIDE_COMMANDS`` and return its output.

    Never changes the log of ``manager``, and prints nothing.
    """
    name, *rest = text.lstrip("/").split(maxsplit=1)
    full_args = rest[0] if rest else ""
    ctx = CommandContext(args=full_args.split(), full_args=full_args, manager=manager)
    return SIDE_COMMANDS[name](ctx)
