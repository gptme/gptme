"""Scalar cwd handoff between independent server workers, never shell sharing."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from ..util.workspace import _remote_cwd, _shell_var, start_workspace_context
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
    remote_cwd = _remote_cwd.get()
    if shell is None and remote_cwd is None:
        # Promotion's local replacement seed is a live prefix, not a completed
        # foreground cd. Chained calls must not inherit/publish that prefix.
        start_workspace_context(snapshot[0].workspace, snapshot[2])
        return snapshot
    if remote_cwd is not None:
        from pathlib import Path

        cwd = Path(remote_cwd)
    elif shell is not None and shell._cwd:
        cwd = shell.get_cwd()
    else:
        return snapshot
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


def clear_cwd(conversation: str) -> None:
    """Forget runtime cwd when the last conversation owner leaves."""
    with _states_lock:
        for key in list(_states):
            if key[0] == conversation:
                del _states[key]
