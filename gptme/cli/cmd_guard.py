"""``gptme-util guard``: the click face of :mod:`gptme.guards`.

The installed ``gptme-util`` script handles ``guard check`` before click is
imported (see :mod:`gptme.cli.util_entry`). This keeps it in ``--help`` and
working for other ways of invoking the CLI.
"""

import sys

import click

from ..guards.adapters import FORMATS
from ..guards.adapters import main as guard_main


@click.group()
def guard():
    """Pre-execution command guards."""


@guard.command("check")
@click.option("--format", "fmt", type=click.Choice(FORMATS), required=True)
def check(fmt: str):
    """Answer a harness PreToolUse hook (JSON on stdin)."""
    sys.exit(guard_main(["--format", fmt]))
