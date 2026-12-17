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
)

logger = logging.getLogger(__name__)

__all__ = [
    "delegate_option",
    "delegate_tool_allowlist",
    "normalize_delegate_args",
]


def normalize_delegate_args(args: list[str]) -> list[str]:
    """Make ``--delegate`` take only an integer cap as its optional value.

    Click gives an optional-value option any next token that does not start
    with ``-``, so ``gptme --delegate "fix the bug"`` would parse the prompt as
    the cap and exit 2. A bare ``--delegate`` followed by anything but digits
    gets its default attached explicitly, leaving the next token a prompt.
    """
    out: list[str] = []
    for i, arg in enumerate(args):
        if arg == "--":
            return out + args[i:]
        nxt = args[i + 1] if i + 1 < len(args) else None
        if arg == "--delegate" and nxt is not None and not nxt.strip().isdigit():
            arg = f"--delegate={DEFAULT_DELEGATE}"
        out.append(arg)
    return out


def _apply(ctx: click.Context, param: click.Parameter, value: str | None):
    if value is None:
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
