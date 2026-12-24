"""The ``--allow-hosts`` CLI option (kept out of ``main.py``, which is at its size cap)."""

from __future__ import annotations

import os

import click
from click.core import ParameterSource

ALLOW_HOSTS_ENV = "GPTME_ALLOW_HOSTS"


def _empty_env_is_empty_allowlist(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Let an empty ``GPTME_ALLOW_HOSTS`` block every host, like ``--allow-hosts ""``.

    click reads an empty environment variable as "not set" and hands over ``None``,
    which the command treats as "unrestricted". Only when click itself reports that
    the value fell through to the default do we look at the variable again; a flag,
    a non-empty variable or a default map entry is returned as click resolved it.
    """
    if (
        value is None
        and param.name is not None
        and ctx.get_parameter_source(param.name) is ParameterSource.DEFAULT
        and os.environ.get(ALLOW_HOSTS_ENV) == ""
    ):
        return ""
    return value


allow_hosts_option = click.option(
    "--allow-hosts",
    "allow_hosts",
    default=None,
    envvar=ALLOW_HOSTS_ENV,
    callback=_empty_env_is_empty_allowlist,
    help="Comma-separated hostnames the agent may access via web tools (e.g. 'github.com,*.googleapis.com'). Default: unrestricted. An empty value blocks every host. Wildcard subdomains supported.",
)
