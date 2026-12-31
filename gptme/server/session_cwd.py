"""Scalar cwd handoff between independent server workers, never shell sharing."""

from __future__ import annotations

import threading
from contextvars import copy_context
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

from ..util.workspace import _shell_var, start_workspace_context
from .session_models import ConversationSession, SessionManager


@dataclass
class CwdState:
    workspace: Path
    cwd: Path
    revision: int = 0


# Access under conversation_lock. Scope includes branch and configured workspace.
_states: dict[tuple[str, str], CwdState] = {}
_states_lock = threading.Lock()


def start_cwd(
    conversation: str, branch: str, workspace: Path, *, bind: bool = True
) -> tuple[CwdState, int, Path]:
    """Snapshot cwd and start a fresh execution context at that directory."""
    with SessionManager.conversation_lock(conversation), _states_lock:
        key = (conversation, branch)
        state = _states.get(key)
        if state is None or state.workspace != workspace:
            state = _states[key] = CwdState(workspace, workspace)
        if not state.cwd.is_dir():
            state.cwd = workspace
            state.revision += 1
        revision, cwd = state.revision, state.cwd
    if bind:
        start_workspace_context(workspace, cwd)
    return state, revision, cwd


def published_cwd(conversation: str, branch: str) -> tuple[Path, Path] | None:
    """The workspace and directory the next call on this branch starts in.

    Only looks: unlike ``start_cwd`` it neither creates nor resets the state.
    """
    with SessionManager.conversation_lock(conversation), _states_lock:
        state = _states.get((conversation, branch))
        if state is None:
            return None
        cwd = state.cwd if state.cwd.is_dir() else state.workspace
        return state.workspace, cwd


def publish_cwd(
    conversation: str,
    branch: str,
    session: ConversationSession,
    epoch: int,
    snapshot: tuple[CwdState, int, Path],
    tool_id: str,
) -> tuple[CwdState, int, Path]:
    """Publish only a completed foreground change while its owner is current.

    Promotion detaches the foreground shell; do not adopt its running prefix
    or any later background cd. A no-shell/file-only worker publishes nothing.
    """
    shell = _shell_var.get()
    if shell is None:
        # Promotion's local replacement seed is a live prefix, not a completed
        # foreground cd. Chained calls must not inherit/publish that prefix.
        start_workspace_context(snapshot[0].workspace, snapshot[2])
        return snapshot
    if not shell._cwd:
        return snapshot
    cwd = shell.get_cwd()
    state, revision, initial = snapshot
    if cwd == initial.resolve() or not cwd.is_dir():
        return snapshot
    with SessionManager.conversation_lock(conversation), session.step_lock:
        current = SessionManager.get_session(session.id) is session
        with _states_lock:
            return _publish_current(
                conversation, branch, session, epoch, snapshot, tool_id, cwd, current
            )


def _publish_current(
    conversation: str,
    branch: str,
    session: ConversationSession,
    epoch: int,
    snapshot: tuple[CwdState, int, Path],
    tool_id: str,
    cwd: Path,
    current: bool,
) -> tuple[CwdState, int, Path]:
    state, revision, _ = snapshot
    if (
        current
        and session.step_seq == epoch
        and not session.interrupted
        and tool_id not in session._revoked_tools
        and _states.get((conversation, branch)) is state
        and state.revision == revision
    ):
        state.cwd = cwd
        state.revision += 1
        return state, state.revision, cwd
    return snapshot


def run_command_at_cwd(
    conversation: str, branch: str, workspace: Path, run: Callable[[], None]
) -> None:
    """Run a slash command where the model's next call would start.

    As in the terminal, a ``cd`` in it also holds for what comes next. It runs in
    a copied context: request threads are reused for other conversations. The
    caller has reserved the conversation, so no step runs meanwhile.
    """
    from ..tools.shell import independent_shell_context  # fmt: skip

    def _run() -> None:
        state, revision, initial = start_cwd(conversation, branch, workspace)
        with independent_shell_context():
            try:
                run()
            finally:
                shell = _shell_var.get()
                if shell is not None and shell._cwd:
                    cwd = shell.get_cwd()
                    if cwd != initial.resolve() and cwd.is_dir():
                        with _states_lock:
                            if state.revision == revision:
                                state.cwd = cwd
                                state.revision += 1

    copy_context().run(_run)


def clear_cwd(conversation: str) -> None:
    """Forget runtime cwd when the last conversation owner leaves."""
    with _states_lock:
        for key in list(_states):
            if key[0] == conversation:
                del _states[key]
