"""Stop tools that are already running when the user interrupts a conversation.

Server tools run on worker threads, which no signal reaches. Like the TUI's
Ctrl+C, a stop raises KeyboardInterrupt in the worker: the shell tool then kills
its command and ipython stops the cell. Processes the tool started through
``subprocess`` are killed too (not on Windows), which unblocks a tool waiting
for one.

A tool blocked in a C call without a timeout only stops once that call returns.
"""

import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..message import Message
from ..util.interrupt import (
    clear_pending,
    kill_processes,
    raise_in_thread,
    start_tracking,
    stop_tracking,
)
from .session_models import SessionManager


class ToolStopped(Exception):
    """The user stopped a tool before it returned a result."""

    def __init__(self) -> None:
        super().__init__("Stopped by the user before it finished.")


@dataclass(eq=False)
class _RunningTool:
    conversation_id: str
    thread_id: int
    processes: set[int]
    stopped: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    active: bool = True

    def stop(self) -> None:
        with self.lock:
            if not self.active or self.stopped:
                return
            self.stopped = True
            raise_in_thread(self.thread_id, KeyboardInterrupt)
        if os.name == "nt":  # kill_processes needs POSIX process groups
            return
        # Waits between SIGTERM and SIGKILL, and callers hold conversation_lock.
        threading.Thread(
            target=kill_processes, args=(set(self.processes),), daemon=True
        ).start()

    def leave(self) -> None:
        """End the window in which a stop raises into this (worker) thread.

        A raise can land while we wait for the lock or before the pending one
        is cleared; retry until the flag is down and nothing is pending.
        """
        while True:
            try:
                with self.lock:
                    self.active = False
                    clear_pending(self.thread_id)
                break
            except KeyboardInterrupt:
                continue


_running: set[_RunningTool] = set()
_running_lock = threading.Lock()


def stop_running_tools(conversation_id: str) -> None:
    """Stop every tool of a conversation that is running or about to run."""
    for session in SessionManager.get_sessions_for_conversation(conversation_id):
        with session.step_lock:
            session._stopped_tools.update(session._executing_tools)
    with _running_lock:
        tools = [t for t in _running if t.conversation_id == conversation_id]
    for tool in tools:
        tool.stop()


def run_stoppable(
    conversation_id: str,
    messages: Iterable[Message],
    stopped: set[str],
    tool_id: str,
) -> tuple[list[Message], bool]:
    """Collect a tool's messages, letting ``stop_running_tools`` end it early.

    Returns the messages and whether the tool was stopped. Raises ToolStopped
    if a stopped tool left no message. ``stopped`` is the session's live set of
    stopped tool IDs: a stop that came before the registration is found there.
    """
    outputs: list[Message] = []
    processes = start_tracking()
    tool = _RunningTool(conversation_id, threading.get_ident(), processes)
    try:
        try:
            with _running_lock:
                _running.add(tool)
            if tool_id in stopped:
                raise ToolStopped
            for message in messages:
                outputs.append(message)  # noqa: PERF402 - keep partial output
        finally:
            tool.leave()
    except KeyboardInterrupt:
        if not tool.stopped:
            raise
    finally:
        # Again, because the one raise can land just before the call above.
        tool.leave()
        with _running_lock:
            _running.discard(tool)
        stop_tracking(processes)
    if tool.stopped and not outputs:
        raise ToolStopped
    return outputs, tool.stopped
