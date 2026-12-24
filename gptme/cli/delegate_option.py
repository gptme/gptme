"""The ``--delegate`` CLI option (kept out of ``main.py``, which is at its size cap)."""

from __future__ import annotations

import logging
import os

import click

from ..util.delegate import (
    DEFAULT_DELEGATE,
    DELEGATE_ENV,
    apply_delegate,
    delegate_tool_allowlist,
    parse_delegate,
    resume_delegation,
    set_delegate,
)

logger = logging.getLogger(__name__)

__all__ = [
    "delegate_option",
    "delegate_tool_allowlist",
    "normalize_delegate_args",
    "resume_delegation",
]


def _value_taking_opts(command: click.Command | None) -> set[str]:
    """Option strings of ``command`` that always consume the next token."""
    opts: set[str] = set()
    for param in command.params if command is not None else ():
        if (
            isinstance(param, click.Option)
            and not param.is_flag
            and not param.count
            and param.nargs >= 1
            and not param._flag_needs_value
        ):
            opts.update(param.opts)
            opts.update(param.secondary_opts)
    return opts


def normalize_delegate_args(
    args: list[str], command: click.Command | None = None
) -> list[str]:
    """Make ``--delegate`` take only an integer cap as its optional value.

    Click gives an optional-value option any next token that does not start
    with ``-``, so ``gptme --delegate "fix the bug"`` would parse the prompt as
    the cap and exit 2. A bare ``--delegate`` followed by anything but digits
    gets its default attached explicitly, leaving the next token a prompt.

    A token that another option consumes is left alone: in ``gptme --system
    --delegate hello`` the literal ``--delegate`` is the system prompt. So is
    everything from a first positional that dispatches to gptme-util or a
    ``gptme-<cmd>`` plugin, which receive their arguments verbatim.
    """
    from .util import is_dispatch_target

    value_opts = _value_taking_opts(command)
    out: list[str] = []
    consumed = False
    seen_positional = False
    for i, arg in enumerate(args):
        if consumed:
            consumed = False
            out.append(arg)
            continue
        if arg == "--":
            return out + args[i:]
        if not arg.startswith("-") and not seen_positional:
            seen_positional = True
            if is_dispatch_target(arg):
                return out + args[i:]
        nxt = args[i + 1] if i + 1 < len(args) else None
        if arg in value_opts:
            consumed = True
        elif arg == "--delegate" and nxt is not None and not nxt.strip().isdigit():
            arg = f"--delegate={DEFAULT_DELEGATE}"
        out.append(arg)
    return out


def _apply(ctx: click.Context, param: click.Parameter, value: str | None):
    if value is None:
        set_delegate(None)
        return None
    try:
        n = parse_delegate(value)
    except ValueError as e:
        # A stray GPTME_DELEGATE in the environment must not break every
        # command (even `--version`); configured_delegate() ignores it too. Drop
        # it so the concurrency limiter does not honour what was reported as ignored.
        if ctx.get_parameter_source(param.name or "delegate") == (
            click.core.ParameterSource.ENVIRONMENT
        ):
            logger.warning(f"Ignoring invalid {DELEGATE_ENV}={value!r}: {e}")
            os.environ.pop(DELEGATE_ENV, None)
            set_delegate(None)
            return None
        raise click.BadParameter(str(e)) from e
    return apply_delegate(n)


delegate_option = click.option(
    "--delegate",
    "delegate",
    default=None,
    is_flag=False,
    flag_value=str(DEFAULT_DELEGATE),
    envvar=DELEGATE_ENV,
    expose_value=False,
    callback=_apply,
    metavar="[N]",
    help=(
        "Delegation mode: steer the model to fan independent work out to "
        f"subagents (at most N at a time, default {DEFAULT_DELEGATE}, lowered to "
        "fit available memory; N must be an integer, so `--delegate 'task'` "
        "is a prompt) and to have a fresh-context reviewer subagent "
        "check the artifacts before `complete`."
    ),
)
