"""``gptme-util`` entry point.

Some subcommands run once per tool call or prompt in external harnesses, so
they are dispatched before importing click and the rest of the CLI:

- ``guard check`` (command guards)
- ``hooks run`` and ``memory match`` (Claude Code ``PreToolUse`` /
  ``UserPromptSubmit`` hooks)

``--help``, ``-v/--verbose`` and any unrecognized option fall through to the
click group in :mod:`gptme.cli.util`, which this object also stands in for
(shell completion and tests treat the entry point as a click command).
"""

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


class _UtilEntry:
    def __call__(self, *args, **kwargs):
        argv = sys.argv[1:]
        if not args and not kwargs and "_GPTME_UTIL_COMPLETE" not in os.environ:
            if argv[:2] == ["guard", "check"] and "--help" not in argv[2:]:
                from ..guards.adapters import main as guard_main

                sys.exit(guard_main(argv[2:]))

            if argv[:2] == ["hooks", "run"] and _try_hooks_run(argv[2:]):
                return None

            if argv[:2] == ["memory", "match"]:
                from ._memory_match_cli import try_run_memory_match

                if try_run_memory_match(argv[2:]):
                    return None

        from .util import main as util_main

        return util_main(*args, **kwargs)

    def __getattr__(self, name: str):
        from .util import main as util_main

        return getattr(util_main, name)


main = _UtilEntry()
