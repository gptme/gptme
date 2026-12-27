"""Stop the sub-agents of a turn that the user interrupts."""

import logging
import threading
import time
from collections.abc import Callable, Iterable
from itertools import chain
from typing import TYPE_CHECKING

from ...message import Message
from .types import Subagent, _shadowed_subagents, _subagents, _subagents_lock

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
    with _subagents_lock:
        runs = [
            sa
            for sa in _subagents
            if sa.parent_logdir == manager.logdir
            and sa.parent_branch in (None, manager.current_branch)
            and sa.started_at >= since
        ]
    _cancel_all(runs, STOPPED_BY_USER, wait=wait)


def stop_subagents_of(parent: Subagent, reason: str) -> None:
    """Cancel this conversation's sub-agents. Call after stopping its tool.

    Include children from earlier attempts: a continuation reuses the logdir
    and may wait for a child that its first attempt left running.
    Its own chat loop would stop those only after its tool has ended. A Python
    cell that waits for one can't end before that one's cell does: both need the
    lock on the process's working directory.
    """
    with _subagents_lock:
        if not _owns(parent):
            return  # A continuation now owns this conversation and its children.
        # Snapshot the whole tree before cancellation. Finished intermediate
        # runs may have left children running; _cancel_all skips those runs,
        # so relying on their cancellation to recurse would strand the leaves.
        # A finished intermediate run may sit in the shadowed registry.
        pending = [parent.logdir]
        visited = set(pending)
        runs = []
        while pending:
            logdir = pending.pop()
            for sa in chain(reversed(_subagents), reversed(_shadowed_subagents)):
                if sa.parent_logdir == logdir and sa.logdir not in visited:
                    visited.add(sa.logdir)
                    pending.append(sa.logdir)
                    runs.append(sa)
    _cancel_all(runs, reason, wait=True, still_wanted=lambda: _owns_locked(parent))


def _owns(parent: Subagent) -> bool:
    """Whether ``parent`` is the newest run of its conversation. Hold the lock."""
    current = next(
        (sa for sa in reversed(_subagents) if sa.logdir == parent.logdir), None
    )
    return current is parent


def _owns_locked(parent: Subagent) -> bool:
    with _subagents_lock:
        return _owns(parent)


def _cancel_all(
    runs: list[Subagent],
    reason: str,
    *,
    wait: bool,
    still_wanted: Callable[[], bool] | None = None,
) -> None:
    """Cancel ``runs``, each in its own thread.

    ``still_wanted`` is asked again just before each cancel: a continuation can
    take over the conversation after the runs were collected, and then they are
    its children. A continuation that publishes after that check is ordered
    after this Stop; the Stop already applied to the run, as it would have had
    the continuation come a moment later.
    """
    from .api import _cancel_run  # api imports the hooks that load with the tool

    def cancel(sa: Subagent) -> None:
        if still_wanted is not None and not still_wanted():
            return
        try:
            _cancel_run(sa, reason=reason)
        except Exception:
            logger.exception("Failed to stop sub-agent '%s'", sa.agent_id)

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
