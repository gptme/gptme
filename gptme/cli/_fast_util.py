"""Lightweight console-script dispatcher for ``gptme-util``.

Latency-critical hook commands (``gptme-util hooks run`` and
``gptme-util memory match``) run on every Claude Code prompt and tool call.
Dispatching them before importing ``click`` and ``gptme.cli.util`` avoids
~60-80 ms of Click/CLI construction overhead per invocation.

Every other command, ``--help``, ``-v/--verbose``, and any unrecognized option
falls through to ``gptme.cli.util:main`` unchanged.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _try_hooks_run(argv: list[str]) -> bool:
    """Fast path for ``gptme-util hooks run [--workspace PATH]``."""
    workspace: Path | None = None
    i = 0
    n = len(argv)
    while i < n:
        arg = argv[i]
        if arg in ("-h", "--help"):
            return False
        if arg == "--workspace":
            if i + 1 >= n:
                return False
            workspace = Path(argv[i + 1])
            i += 2
            continue
        if arg.startswith("--workspace="):
            workspace = Path(arg.split("=", 1)[1])
            i += 1
            continue
        return False

    if workspace is None:
        env_ws = os.environ.get("GPTME_WORKSPACE")
        if env_ws:
            workspace = Path(env_ws)

    # Match Click's file_okay=False check when a file path is passed explicitly.
    if workspace is not None and workspace.exists() and not workspace.is_dir():
        return False

    from ._hooks_run import run_hook

    run_hook(workspace)
    return True


class _FastUtilEntryPoint:
    """Console-script entry point for ``gptme-util``.

    When invoked directly as a CLI (``main()``), dispatches ``hooks run`` and
    ``memory match`` without importing ``click`` or ``gptme.cli.util``.
    When inspected or invoked through Click's ``CliRunner`` (which calls
    ``.main(...)`` and accesses Click attributes for shell completion),
    lazily delegates to ``gptme.cli.util:main``.
    """

    def _click_main(self):
        from .util import main as click_main

        return click_main

    def __call__(self, *args, **kwargs):
        if args or kwargs or "_GPTME_UTIL_COMPLETE" in os.environ:
            return self._click_main()(*args, **kwargs)

        if _parent_prog := os.environ.get("GPTME_PARENT_PROG"):
            sys.argv[0] = _parent_prog

        argv = sys.argv[1:]
        if len(argv) >= 2:
            if argv[0] == "hooks" and argv[1] == "run":
                if _try_hooks_run(argv[2:]):
                    return None
            elif argv[0] == "memory" and argv[1] == "match":
                from ._memory_match_cli import try_run_memory_match

                if try_run_memory_match(argv[2:]):
                    return None

        return self._click_main()()

    def main(self, *args, **kwargs):
        return self._click_main().main(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._click_main(), name)


main = _FastUtilEntryPoint()
