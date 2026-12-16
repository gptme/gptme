"""The ``--persist`` CLI option (kept out of ``main.py``, which is at its size cap)."""

from __future__ import annotations

import os

import click

from ..util.persist import PERSIST_ENV, parse_duration


def _apply_persist(ctx: click.Context, param: click.Parameter, value: str | None):
    if value is None:
        return None
    try:
        parse_duration(value)
    except ValueError as e:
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
