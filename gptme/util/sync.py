"""Threading helpers."""

from __future__ import annotations

import functools
import threading
from typing import TYPE_CHECKING, ParamSpec, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

_P = ParamSpec("_P")
_R = TypeVar("_R")


def serialized(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run ``fn`` under its own lock, so concurrent calls execute one at a time."""
    lock = threading.RLock()

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with lock:
            return fn(*args, **kwargs)

    return wrapper
