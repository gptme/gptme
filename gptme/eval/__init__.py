"""Eval harness package.

`main`, `execute`, `suites` and `tests` are re-exported lazily (PEP 562):
importing the heavy modules behind them (click CLI, llm, tools, config, httpx)
is only needed by callers that use them, not by e.g.
`gptme-eval-trends --help` or `gptme-eval-tbench --help`.
"""

import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .main import main
    from .run import execute
    from .suites import suites, tests

__all__ = ["main", "execute", "suites", "tests"]

_LAZY = {
    "main": ".main",
    "execute": ".run",
    "suites": ".suites",
    "tests": ".suites",
}


class _EvalPackage(ModuleType):
    """Keep `gptme.eval.main` / `gptme.eval.suites` bound to the re-exported
    objects (Click command, suite dict) rather than the same-named submodules.

    The import system binds a submodule as an attribute of its package after
    loading it, which would shadow the lazy re-export. The eager version of this
    package avoided that by re-binding the names after its own imports.
    """

    def __setattr__(self, name: str, value: object) -> None:
        if name in ("main", "suites") and isinstance(value, ModuleType):
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(target, __name__), name)
    globals()[name] = value  # cache
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


sys.modules[__name__].__class__ = _EvalPackage

# Lazy imports for leaderboard (avoid import overhead for normal eval runs)
# Usage: from gptme.eval.leaderboard import generate_leaderboard
