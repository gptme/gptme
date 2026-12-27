"""``gptme-util guard``: the click face of :mod:`gptme.guards`.

The installed ``gptme-util`` script handles ``guard check`` before click is
imported (see :mod:`gptme.cli.util_entry`). This keeps it in ``--help`` and
working for other ways of invoking the CLI.
"""

import sys

import click

from ..guards.adapters import main as guard_main


@click.group()
def guard():
    """Pre-execution command guards."""


@guard.command("check", context_settings={"ignore_unknown_options": True})
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def check(args: tuple[str, ...]):
    """Answer a harness PreToolUse hook (JSON on stdin); see --format claude|codex|agy.

    With --rewrite, Claude Code gets a corrected command for a masked check.
    With --only RULE[,RULE], just those rules run.

    Arguments go to the same parser as the fast path in ``util_entry``, which
    fails open with exit 1 on a bad ``--format``: click's own usage errors exit 2,
    and harnesses read 2 as "block this tool call".
    """
    sys.exit(guard_main(list(args)))
