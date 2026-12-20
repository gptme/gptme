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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

MAX_READINGS = 512
_BUDGET: ContextVar[list[int] | None] = ContextVar(
    "credential_output_reading_budget", default=None
)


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
