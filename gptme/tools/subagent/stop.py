"""Stop the sub-agents of a turn that the user interrupts."""

import logging
import threading
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING

from ...message import Message
from .types import Subagent, _subagents, _subagents_lock

if TYPE_CHECKING:
    from ...logmanager import LogManager

logger = logging.getLogger(__name__)

STOPPED_BY_USER = "Stopped by the user"


def last_prompt_at(messages: Iterable[Message]) -> float:
    """When the user sent the last message that started a turn."""
    for msg in reversed(list(messages)):
        metadata = msg.metadata or {}
        # Neither starts a turn: a hook wrote the one, the other joined midway.
        if msg.role == "user" and not (
            metadata.get("harness_nudge")
            or metadata.get("steer")
            or "compaction_checkpoint_view" in metadata
        ):
            return msg.timestamp.timestamp()
    return 0.0


def stop_turn_subagents(
    manager: "LogManager", since: float, *, wait: bool = True
) -> None:
    """Cancel the sub-agents started since ``since``, when the turn began.

    Those from an earlier turn were left in the background and keep running.
    With ``wait``, returns once their processes are gone (at most a few seconds).
    """
    from .api import _cancel_run  # api imports the hooks that load with the tool

    def cancel(sa: Subagent) -> None:
        try:
            _cancel_run(sa, reason=STOPPED_BY_USER)
        except Exception:
            logger.exception("Failed to stop sub-agent '%s'", sa.agent_id)

    with _subagents_lock:
        runs = [
            sa
            for sa in _subagents
            if sa.parent_logdir == manager.logdir
            and sa.parent_branch in (None, manager.current_branch)
            and sa.started_at >= since
        ]
    threads = [
        threading.Thread(target=cancel, args=(sa,), daemon=True)
        for sa in runs
        if sa.is_running()
    ]
    for thread in threads:
        thread.start()
    if wait:
        deadline = time.monotonic() + 10
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
