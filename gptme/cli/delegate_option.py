"""The ``--delegate`` CLI option (kept out of ``main.py``, which is at its size cap)."""

from __future__ import annotations

import logging
import os

import click

from ..util.delegate import (
    DELEGATE_ENV,
    apply_delegate,
    check_delegation,
    parse_delegate,
    set_delegate,
)

logger = logging.getLogger(__name__)

__all__ = ["check_delegation", "delegate_option"]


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
    envvar=DELEGATE_ENV,
    expose_value=False,
    callback=_apply,
    metavar="N",
    help=(
        "Delegation mode: steer the model to fan independent work out to "
        "subagents (at most N at a time, 1-16, lowered to fit available "
        "memory) and to have a fresh-context reviewer subagent check the "
        "artifacts before `complete`. Applies to new conversations."
    ),
)
