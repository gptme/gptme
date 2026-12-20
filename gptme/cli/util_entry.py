"""``gptme-util`` entry point.

``guard check`` runs once per tool call in external harnesses, so it is
dispatched before importing click and the rest of the CLI. Anything else is the
click group in :mod:`gptme.cli.util`, which this object also stands in for
(shell completion and tests treat the entry point as a click command).
"""

import sys


class _UtilEntry:
    def __call__(self, *args, **kwargs):
        if (
            sys.argv[1:3] == ["guard", "check"]
            and not args
            and not kwargs
            and "--help" not in sys.argv[3:]
        ):
            from ..guards.adapters import main as guard_main

            sys.exit(guard_main(sys.argv[3:]))

        from .util import main as util_main

        return util_main(*args, **kwargs)

    def __getattr__(self, name: str):
        from .util import main as util_main

        return getattr(util_main, name)


main = _UtilEntry()
