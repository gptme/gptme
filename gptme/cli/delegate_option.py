"""The ``--delegate`` CLI option (kept out of ``main.py``, which is at its size cap)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import click

from ..util.delegate import (
    DEFAULT_DELEGATE,
    DELEGATE_ENV,
    apply_delegate,
    delegation_off_message,
    delegation_resume_message,
    parse_delegate,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..message import Message


def delegation_msgs(tool_names: set[str]) -> list[Message]:
    """The delegation resume message, or a tombstone when delegation is off.

    The tombstone is only appended when the log holds a section to turn off.
    """
    msg = delegation_resume_message(tool_names) or delegation_off_message(tool_names)
    return [msg] if msg else []


__all__ = ["delegate_option", "delegation_msgs"]


def _apply(ctx: click.Context, param: click.Parameter, value: str | None):
    if value is None:
        return None
    try:
        n = parse_delegate(value)
    except ValueError as e:
        # A stray GPTME_DELEGATE in the environment must not break every
        # command (even `--version`); configured_delegate() ignores it too.
        if ctx.get_parameter_source(param.name or "delegate") == (
            click.core.ParameterSource.ENVIRONMENT
        ):
            logger.warning(f"Ignoring invalid {DELEGATE_ENV}={value!r}: {e}")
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
        "fit available memory) and to have a fresh-context reviewer subagent "
        "check the artifacts before `complete`."
    ),
)
