"""Memory root resolution: an ordered list of layers, nearest first.

Order (see gptme/gptme#3734, "layers, not a third store"):

1. ``explicit`` — ``GPTME_MEMORY_DIRS`` (colon-separated); when set it replaces
   every other layer.
2. ``project`` — ``<workspace>/memory/`` when it exists.
3. ``cc`` — Claude Code's ``~/.claude/projects/<hash>/memory/``. Present
   so CC-native memories are never invisible (omitted only when
   ``CLAUDE_CONFIG_DIR`` is set but rejected); written only when it is the only
   writable layer. The hash is that of the git repository's root, so all its
   subfolders share it. Omitted in a chat's own folder (``@log``): no new chat
   would ever read it.
4. ``agent`` — ``$GPTME_AGENT_WORKSPACE/memory/`` when set: an agent's brain
   while it works in another repository. Set in the environment or under
   ``[env]`` in the user's own config; the latter doesn't reach a workspace that
   is itself an agent's.
5. ``user`` — ``<config dir>/memory/``, shared across every workspace.

Roots that resolve to the same directory are collapsed onto the first scope
that named them (for an agent working in its own brain, ``project`` and ``cc``
are one directory).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

from ..dirs import (
    _claude_code_project_root,
    _claude_project_dirname,
    claude_config_dir_rejected,
    get_cc_memory_dir,
    get_config_dir,
    get_logs_dir,
    get_workspace,
)

ENV_DIRS = "GPTME_MEMORY_DIRS"
ENV_AGENT_WORKSPACE = "GPTME_AGENT_WORKSPACE"
SCOPES = ("explicit", "project", "cc", "agent", "user")


class MemoryLookupError(KeyError):
    """A missing root or entry. Unlike ``KeyError``, ``str()`` adds no quotes."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


@dataclass(frozen=True)
class MemoryRoot:
    scope: str
    path: Path

    @property
    def exists(self) -> bool:
        return self.path.is_dir()


def is_chat_folder(workspace: Path) -> bool:
    """Whether ``workspace`` is in a chat's own folder, ``<logs>/<id>/workspace``.

    That is where a chat works for which no folder was chosen (``@log``). A
    chosen folder is only linked from there, so it doesn't count.
    """
    try:
        inside = workspace.resolve().relative_to(get_logs_dir(create=False).resolve())
    except (ValueError, OSError, RuntimeError):
        # elsewhere, or the logs can't be located (RuntimeError: symlink loop)
        return False
    return inside.parts[1:2] == ("workspace",)


def _configured_agent_workspace(workspace: Path) -> str:
    """``GPTME_AGENT_WORKSPACE`` from the user's config, or "".

    A project's config doesn't count: a cloned repository must not pull a folder
    from elsewhere into the prompt. Another agent's workspace is skipped, so the
    memories of one agent stay out of the other's. The nearest agent workspace
    decides whose a folder is.
    """
    from ..config import get_config, get_project_config
    from ..config.env_table import env_table_get
    from ..config.user import InvalidConfigError

    value = env_table_get(get_config().user.env, ENV_AGENT_WORKSPACE)
    if not isinstance(value, str) or not value.strip():
        return ""
    configured = (workspace / Path(value.strip()).expanduser()).resolve()
    for folder in (workspace, *workspace.parents):
        if folder == configured:
            break
        try:
            project = get_project_config(folder, quiet=True)
        except InvalidConfigError:
            return ""  # can't tell whose workspace it is
        if project is not None and project.agent is not None:
            return ""
    return value.strip()


def resolve_roots(
    workspace: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    config_dir: Path | None = None,
) -> list[MemoryRoot]:
    use_config = env is None
    env = os.environ if env is None else env
    ws = (workspace or get_workspace()).resolve()
    # Resolve configured paths against the workspace before availability checks
    # and deduplication; server process cwd may belong to another conversation.
    explicit = env.get(ENV_DIRS, "").strip()
    if explicit:
        return _dedupe(
            MemoryRoot("explicit", (ws / Path(p).expanduser()).resolve())
            for p in explicit.split(os.pathsep)
            if p.strip()
        )

    candidates: list[MemoryRoot] = []
    project = ws / "memory"
    # A checked-in ``memory/`` symlink must not pull a directory from outside
    # the workspace (e.g. the user's own memory) into the prompt.
    if project.is_dir() and project.resolve().is_relative_to(ws):
        candidates.append(MemoryRoot("project", project))
    # A rejected CLAUDE_CONFIG_DIR means the user pointed away from ~/.claude;
    # reading that profile's memory anyway would cross profiles.
    if not claude_config_dir_rejected(env.get("CLAUDE_CONFIG_DIR")):
        cc = get_cc_memory_dir(ws, env=env)
        project_root = _claude_code_project_root(ws)
        # Still offered if other chats share it, as with ``autoMemoryDirectory``.
        own = cc.parent.name == _claude_project_dirname(str(project_root))
        # A repo around the logs (``~`` in git) is the project root of every chat.
        chat = is_chat_folder(ws) or is_chat_folder(project_root)
        if not (own and chat):
            candidates.append(MemoryRoot("cc", cc))
    agent_ws = env.get(ENV_AGENT_WORKSPACE, "").strip()
    # Set but empty turns it off for one run.
    if use_config and ENV_AGENT_WORKSPACE not in env:
        agent_ws = _configured_agent_workspace(ws)
    if agent_ws:
        agent = (ws / Path(agent_ws).expanduser() / "memory").resolve()
        if agent.is_dir():
            candidates.append(MemoryRoot("agent", agent))
    candidates.append(MemoryRoot("user", (config_dir or get_config_dir()) / "memory"))
    return _dedupe(candidates)


def default_write_root(roots: list[MemoryRoot]) -> MemoryRoot:
    """The scope ``save`` targets when none is given: explicit or project, else cc."""
    for scope in ("explicit", "project", "cc"):
        for r in roots:
            if r.scope == scope:
                return r
    # No explicit/project/cc root (a rejected CLAUDE_CONFIG_DIR or a chat's own
    # folder drops cc): fail rather than silently saving workspace-specific memory
    # to a user-wide root.
    available = ", ".join(r.scope for r in roots) or "none"
    raise MemoryLookupError(
        f"no default memory root: pass a scope (available: {available}), work in a "
        f"project folder, set GPTME_MEMORY_DIRS, or fix CLAUDE_CONFIG_DIR"
    )


def _dedupe(roots) -> list[MemoryRoot]:
    out: list[MemoryRoot] = []
    seen: set[Path] = set()
    for r in roots:
        key = r.path.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out
