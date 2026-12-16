"""The ``--persist`` CLI option (kept out of ``main.py``, which is at its size cap)."""

from __future__ import annotations

import os

import click

from ..util import clock
from ..util.persist import PERSIST_ENV, parse_duration


def _apply_persist(ctx: click.Context, param: click.Parameter, value: str | None):
    if value is None:
        return None
    try:
        budget = parse_duration(value)
    except ValueError as e:
        raise click.BadParameter(str(e)) from e
    os.environ[PERSIST_ENV] = value
    # Reuse the time-awareness deadline reminders (70% / 90% of the budget),
    # unless a runner already supplied its own session deadline.
    from ..hooks.time_awareness import DEADLINE_ENV_VARS

    start_env, deadline_env, _ = DEADLINE_ENV_VARS
    if start_env not in os.environ and deadline_env not in os.environ:
        start = clock.now()
        os.environ[start_env] = start.isoformat()
        os.environ[deadline_env] = (start + budget).isoformat()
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
        "instead of ending the session; deadline reminders are shown at 70%% and 90%%."
    ),
)
