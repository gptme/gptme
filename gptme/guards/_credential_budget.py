"""A per-top-level-call reading budget for the credential-output guard.

``without_sudo_assignments`` reads each shell-expanded ``VAR=value`` operand
after ``sudo`` as an alternative command, so one sudo with K such operands
needs K+1 readings of the same source. Each reading also descends into the
nested shells in that source, so a crafted command like

    sh -c '<inner>'; sudo $D/a=1 ... true

multiplies the readings at every nesting level (gptme/gptme#6592). Sharing one
budget across every recursive call in a top-level invocation bounds the work;
exhausting it refuses (fail closed) instead of stalling the pre-execution guard.
Benign commands need a handful of readings.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, ParamSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

P = ParamSpec("P")

# A depth-8 chain of nested shells needs ``2 * 8 + 1`` readings when every
# level also carries a sudo assignment, and a sibling list of N nested shells
# next to one sudo assignment needs ``2 * N + 2``. The cap sits well above the
# legitimate shapes (a 1000-sibling list) and far below the crafted shape the
# budget exists to refuse (~30_000 readings, gptme/gptme#6592).
MAX_READINGS = 2048
_BUDGET: ContextVar[list[int] | None] = ContextVar(
    "credential_output_reading_budget", default=None
)


def budgeted_reading(
    refusal: str,
) -> Callable[[Callable[P, str | None]], Callable[P, str | None]]:
    """Bound one top-level invocation's readings; refuse when they run out."""

    def decorate(fn: Callable[P, str | None]) -> Callable[P, str | None]:
        @wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> str | None:
            with reading_budget() as budget:
                if budget[0] <= 0:
                    return refusal
                budget[0] -= 1
                return fn(*args, **kwargs)

        return wrapper

    return decorate


@contextmanager
def reading_budget() -> Iterator[list[int]]:
    """Yield the invocation's reading budget, creating it at the outermost call."""
    budget = _BUDGET.get()
    if budget is not None:
        yield budget
        return
    budget = [MAX_READINGS]
    _BUDGET.set(budget)
    try:
        yield budget
    finally:
        _BUDGET.set(None)
