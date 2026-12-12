"""Serialization for global MCP discovery, independent of dynamic load/unload."""

from collections.abc import Callable
from functools import wraps
from threading import Lock
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


def serialize_global_discovery(function: Callable[P, T]) -> Callable[P, T]:
    """Let overlapping global discoveries reuse the first caller's clients.

    Injected registries are session-scoped and need not wait for global discovery.
    The decorated function must accept a keyword-only ``clients`` argument.
    """
    lock = Lock()

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        if kwargs.get("clients") is not None:
            return function(*args, **kwargs)
        with lock:
            return function(*args, **kwargs)

    return wrapped
