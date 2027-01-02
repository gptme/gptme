"""What happens between two steps of a turn: compaction, and whether to go on."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .tools import ToolUse

if TYPE_CHECKING:
    from .logmanager import LogManager


class StepFollowUp:
    """Compacts after a step if needed, and tells whether the turn goes on.

    Compaction changes what the log ends with, so the last reply alone can't
    tell whether work is left. Used by the CLI and the TUI.
    """

    def __init__(self) -> None:
        # Set when a compaction checkpoint request is injected: records whether
        # the interrupted task still owed a model response, so the turn that
        # completes the checkpoint can resume it instead of stopping.
        self._checkpoint_followup = False
        self._pending_continuation = False
        self._compacted = False
        self._checkpoint_requested = False

    @property
    def compacting(self) -> bool:
        """Whether the last step was followed by compaction or a request for it."""
        return self._compacted or self._checkpoint_requested

    def before_step(self, manager: LogManager) -> None:
        # Restore a saved checkpoint's follow-up before its response can
        # replace the request with a compacted view (including restarts
        # between the checkpoint's tool calls).
        from .tools.autocompact.hook import _pending_checkpoint_turn

        pending = _pending_checkpoint_turn(
            manager.log.messages, manager.current_view or ""
        )
        if pending is not None and pending[1] is None:
            self._checkpoint_followup = bool(
                (manager.log.messages[pending[0]].metadata or {}).get(
                    "compaction_checkpoint_needs_continuation"
                )
            )

    def after_step(self, manager: LogManager) -> None:
        """Compact if needed. The reply and its tool results are in the log."""
        from .chat import _has_pending_tooluse, _run_post_tool_compaction

        self._pending_continuation = _has_pending_tooluse(manager.log)
        self._compacted = _run_post_tool_compaction(manager)
        self._checkpoint_requested = bool(
            manager.log.messages
            and manager.log.messages[-1].role == "user"
            and "compaction_checkpoint_view"
            in (manager.log.messages[-1].metadata or {})
        )

    def goes_on(self, manager: LogManager) -> bool:
        """Whether there is another step to take. Ask once per step."""
        if self._compacted and self._checkpoint_followup:
            # The checkpoint turn just completed: the resumed view ends with
            # the checkpoint summary instead of the pre-compaction task
            # state, so the content-based checks cannot see the pending
            # work. Resume the task the original turn still owed a response
            # to, then fall back to the normal continuation decision.
            self._checkpoint_followup = False
            return True
        if self._compacted:
            # The resumed view ends with the summary resume instead of the
            # assistant's tool call, so the content-based check would wrongly
            # end the turn: keep the pre-compaction continuation decision.
            return self._pending_continuation
        if self._checkpoint_requested:
            # Autocompaction injected a user request for a normal checkpoint
            # turn. Re-enter step() immediately even when the completed task
            # response had no tool call (especially important for -n runs,
            # whose outer loop exits when the prompt queue is empty).
            self._checkpoint_followup = bool(
                (manager.log.messages[-1].metadata or {}).get(
                    "compaction_checkpoint_needs_continuation"
                )
            )
            return True
        last_content = next(
            (m.content for m in reversed(manager.log) if m.role == "assistant"), ""
        )
        # A native call to a tool that isn't runnable still gets an error
        # result (execute_msg), which the model needs to see.
        return any(
            tooluse.is_runnable or tooluse.call_id
            for tooluse in ToolUse.iter_from_content(last_content)
        )
