"""Context-local working directory resolution, without importing tool implementations.

The initial workspace enables server isolation; the persistent shell's live cwd
wins after ``cd``. A promoted command leaves a seed while its replacement shell
is created lazily. With no session workspace, CLI callers use the real OS cwd.
This is path resolution, not a virtual filesystem or a security sandbox: raw
relative I/O still uses the process cwd.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING

from .file_history import HISTORY_DIR

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..tools.shell import ShellSession


_shell_var: ContextVar[ShellSession | None] = ContextVar("shell", default=None)
_remote_cwd: ContextVar[str | None] = ContextVar("remote_cwd", default=None)
_workspace_cwd: ContextVar[str | None] = ContextVar("workspace_cwd", default=None)
# Explicit lookup scope takes precedence without changing the shell's cwd/seed.
_workspace_override: ContextVar[str | None] = ContextVar(
    "workspace_override", default=None
)
# One-shot seed, distinct from the initial workspace / server skip-chdir flag.
_promoted_next_cwd: ContextVar[str | None] = ContextVar(
    "promoted_next_cwd", default=None
)
_promoted_next_state: ContextVar[str | None] = ContextVar(
    "promoted_next_state", default=None
)
# Filesystem root a sandbox may bind read-write. Pinned once per session context
# to the *initial* workspace: it must never follow the shell's ``cd``, or
# ``cd /home`` turns into ``--bind /home /home`` and exposes host credentials.
_sandbox_root: ContextVar[str | None] = ContextVar("sandbox_root", default=None)


def set_workspace_cwd(cwd: str) -> None:
    """Bind a conversation to its initial workspace before using its tools.

    A child conversation may inherit its parent's context. Replace that copied
    sandbox root with the child's workspace here; shell restarts/promotions use
    ``pin_sandbox_root`` instead and cannot widen an existing root.
    """
    _workspace_cwd.set(cwd)
    _remote_cwd.set(None)
    _sandbox_root.set(str(Path(cwd).resolve()))


def start_workspace_context(workspace: Path, cwd: Path) -> None:
    """Start an independent server worker at cwd with a fixed workspace root.

    Never inherit a live shell from the dispatching worker. The scalar cwd is
    the only state passed between requests; sandbox/config roots stay fixed.
    """
    set_workspace_cwd(str(workspace))
    _workspace_cwd.set(str(cwd))
    _workspace_override.set(None)
    _shell_var.set(None)
    _remote_cwd.set(None)
    _promoted_next_cwd.set(None)
    _promoted_next_state.set(None)


def pin_sandbox_root(path: Path | str) -> None:
    """Pin the sandbox root for this session context; later calls are ignored.

    Set-once so a shell restart or promotion (which re-creates the shell at the
    live cwd) cannot widen the sandbox to whatever directory the agent cd'd into.
    """
    if _sandbox_root.get() is None:
        _sandbox_root.set(str(Path(path).resolve()))


def get_sandbox_root() -> Path:
    """The directory a sandbox may bind read-write.

    The session's initial workspace, never the shell's live cwd. Falls back to
    the initial workspace var, then the process cwd for CLI sessions.
    """
    if root := _sandbox_root.get():
        return Path(root)
    workspace = _workspace_cwd.get()
    return Path(workspace).resolve() if workspace else Path.cwd().resolve()


def set_remote_cwd(cwd: str) -> None:
    """Adopt a completed remote shell's cwd without widening its workspace root."""
    pin_sandbox_root(get_sandbox_root())
    _remote_cwd.set(cwd)


def get_workspace_cwd() -> str | None:
    """Return the session cwd, following its shell; None means CLI fallback."""
    if override := _workspace_override.get():
        return override
    if remote := _remote_cwd.get():
        return remote
    workspace = _workspace_cwd.get()
    shell = _shell_var.get()
    if workspace is not None:
        if shell is not None and shell._cwd:
            return shell._cwd
        return _promoted_next_cwd.get() or workspace
    return workspace


def get_session_workspace() -> Path | None:
    """The fixed initial workspace of a server or subagent session.

    ``None`` outside such a session (plain CLI use), where callers fall back to
    ``dirs.get_workspace()``. Unlike :func:`get_workspace_cwd` it never follows
    the shell's ``cd``.
    """
    if _workspace_cwd.get() is None:
        return None
    return get_sandbox_root()


def current_workspace() -> Path:
    """The directory relative paths resolve against in the current context."""
    workspace = get_workspace_cwd()
    return Path(workspace).resolve() if workspace else Path.cwd().resolve()


@contextmanager
def workspace_scope(workspace: Path | str | None) -> Iterator[None]:
    """Anchor :func:`current_workspace` at *workspace* for the block.

    For code that runs before the session sets its workspace, such as system
    prompt assembly. ``None`` leaves the current resolution unchanged.
    """
    if workspace is None:
        yield
        return
    token = _workspace_override.set(str(Path(workspace).resolve()))
    try:
        yield
    finally:
        _workspace_override.reset(token)


def resolve_in_workspace(path: Path) -> Path:
    """Expand and resolve a path, anchoring relative paths at the session cwd."""
    path = path.expanduser()
    if not path.is_absolute():
        path = current_workspace() / path
    return path.resolve()


# Files directly in a conversation directory that act for the user: the settings,
# tool allowlist included, and prompts that run as the user's own, so that a
# queued ``/tools load shell`` loads the tool.
_USER_OWNED_FILES = frozenset({"config.toml", "prompt-queue.jsonl"})
# A folder there that does the same: ``/undo`` and "Take back" write the files
# that its records name (see :mod:`gptme.util.file_history`).
_USER_OWNED_DIRS = frozenset({HISTORY_DIR})


def _plain_name(path: Path) -> str:
    # CONFIG.TOML is the same file on case-insensitive filesystems. Windows also
    # drops dots and spaces at the end, and reads ``x::$DATA`` as ``x``.
    return path.name.partition(":")[0].rstrip(" .").casefold()


def check_not_conversation_config(path: Path, logdir: Path | None = None) -> None:
    """Raise ValueError if ``path`` is a conversation's own config or prompt queue,
    or belongs to its record of earlier file versions.

    They decide what the session may do, so the user owns them: file tools must
    not write them. Only what is directly in a conversation directory counts, so
    a project's ``config.toml`` under ``<logdir>/workspace/`` stays writable.

    ``path`` must already be resolved (see :func:`resolve_in_workspace`).
    ``logdir`` is a conversation directory to protect besides the current one and
    those in the logs directory.
    """
    owned = [p for p in (path, *path.parents) if _plain_name(p) in _USER_OWNED_DIRS]
    if _plain_name(path) in _USER_OWNED_FILES:
        owned.append(path)
    if not owned:
        return

    from ..dirs import get_logs_dir
    from ..logmanager import LogManager

    log = LogManager.get_current_log()
    logs_dir = get_logs_dir(create=False)
    logdirs = [logdir] if logdir is not None else []
    if log is not None:
        logdirs.append(log.logdir)
    if any(
        _same_path(p.parent.parent, logs_dir)
        or any(_same_path(p.parent, d) for d in logdirs)
        for p in owned
    ):
        raise ValueError(
            f"Refusing to modify conversation config {path}: "
            "its settings can only be changed by the user"
        )


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return a.resolve() == b.resolve()
