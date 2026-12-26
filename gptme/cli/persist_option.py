"""The ``--persist`` CLI option (kept out of ``main.py``, which is at its size cap)."""

from __future__ import annotations

import os

import click
from click.core import ParameterSource

from ..util.persist import PERSIST_ENV, parse_duration


def _apply_persist(ctx: click.Context, param: click.Parameter, value: str | None):
    if value is None:
        return None
    try:
        parse_duration(value)
    except ValueError as e:
        # envvar=GPTME_PERSIST runs this callback for every command. An ambient
        # unparseable value must not abort --version / util dispatch; match
        # configured_budget() and treat it as unset. --persist on the command
        # line still rejects a bad duration.
        source = (
            ctx.get_parameter_source(param.name)
            if ctx is not None and param is not None
            else None
        )
        if source is ParameterSource.ENVIRONMENT:
            # Completion parses options too, but must not print command warnings.
            if ctx is not None and not ctx.resilient_parsing:
                click.echo(
                    f"Warning: ignoring invalid {PERSIST_ENV}={value!r} ({e})",
                    err=True,
                )
            return None
        raise click.BadParameter(str(e)) from e
    os.environ[PERSIST_ENV] = value
    return value


persist_option = click.option(
    "--persist",
    "persist",
    default=None,
    envvar=PERSIST_ENV,
    expose_value=False,
    callback=_apply_persist,
    metavar="DURATION",
    help=(
        "Persistence budget for non-interactive runs, e.g. 2h or 90m. While budget "
        "remains, `complete` is answered with a pushback to re-check the work "
        "instead of ending the session."
    ),
)
