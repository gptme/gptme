"""Thread-local request deadlines for in-process subagents."""

import threading
import time
from typing import Any

_deadline = threading.local()


def set_subagent_request_deadline(deadline: float | None) -> None:
    """Set an absolute wall-clock deadline for the current thread."""
    _deadline.value = deadline


def remaining_subagent_timeout() -> float | None:
    """Return remaining time, raising before a request after deadline expiry."""
    deadline = getattr(_deadline, "value", None)
    if deadline is None:
        return None
    remaining = deadline - time.time()
    if remaining <= 0:
        raise TimeoutError("Subagent deadline expired before LLM request")
    return remaining


def subagent_request_timeout(configured_timeout: Any) -> float | None:
    """Cap a provider request by both its configured timeout and the deadline.

    ``None`` means no subagent deadline is active, so callers retain their
    normal SDK timeout behavior.
    """
    remaining = remaining_subagent_timeout()
    if remaining is None:
        return None
    if hasattr(configured_timeout, "read"):
        configured_timeout = configured_timeout.read
    return (
        min(remaining, configured_timeout)
        if configured_timeout is not None
        else remaining
    )
