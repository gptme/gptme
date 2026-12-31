"""
Inject AGENTS.md/CLAUDE.md/GEMINI.md files when the working directory changes.

When the user `cd`s to a new directory during a session, this hook checks if there
are any agent instruction files (AGENTS.md, CLAUDE.md, GEMINI.md) that haven't been
loaded yet. If found, their contents are injected as system messages.

This extends the tree-walking AGENTS.md loading from prompt_workspace() (which runs
at startup) to also work mid-session when the CWD changes.

The set of already-loaded files is shared with prompt_workspace() via the
_loaded_agent_files_var ContextVar defined in prompts.py, which seeds it at startup.

Subscribes to the centralized CWD_CHANGED hook type instead of independently
tracking pre/post CWD values.

In server mode (Flask), ContextVars don't propagate across HTTP request contexts, so
_loaded_agent_files_var starts as None on each request. To avoid re-injecting
already-loaded files, _get_loaded_files() falls back to scanning the conversation log
for startup provenance and <agent-instructions> system messages.

Agent-identity guard: instruction files inside a *different gptme agent workspace*
(a directory whose ``gptme.toml`` declares an ``[agent]`` name other than the
current session's agent) are never injected. In a multi-agent setup each agent's
workspace ``AGENTS.md`` typically defines that agent's identity, git identity and
operational rules, so loading it because of a ``cd`` would silently hand the
session another agent's persona. A short visible notice is emitted instead, once
per foreign workspace. Instruction files elsewhere (other projects, subdirectories
of the current workspace) still load as before, and each load is announced with a
short visible message naming the file.

See: https://github.com/gptme/gptme/issues/1513
See: https://github.com/gptme/gptme/issues/1521
See: https://github.com/gptme/gptme/issues/1958
"""

import hashlib
import logging
import os
import re
from collections.abc import Generator, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..config import get_config
from ..hooks import HookType, StopPropagation, register_hook
from ..logmanager import Log
from ..message import Message
from ..prompts import _loaded_agent_files_var, find_agent_files_in_tree
from ..prompts.workspace import (
    CheckoutTrust,
    _agent_name_of,
    _checkout_for_workspace,
    _nearest_agent_root,
    _recorded_checkout_trust,
    _trusted_checkout,
    read_agent_file,
    warn_if_large_instruction_file,
)
from ..util.context_dedup import _content_hash

# Prefix used to store content hashes (vs file paths) in _loaded_agent_files_var.
# Prevents path-identical-content re-injection when cwd changes to a git worktree.
_HASH_PREFIX = "ch:"

# Prefix used to record foreign agent workspaces already reported in
# _loaded_agent_files_var, so the "not loaded" notice is emitted only once.
_FOREIGN_PREFIX = "foreign-agent:"

_FOREIGN_TAG = "agent-workspace-skipped"

logger = logging.getLogger(__name__)


@dataclass
class _Injected:
    """Entries this hook added to ``files``, with the last message at that time."""

    files: set[str]
    entries: dict[str, Message | None] = field(default_factory=dict)


_injected_var: ContextVar[_Injected | None] = ContextVar(
    "agents_md_injected", default=None
)


def _last_message(log: Log) -> Message | None:
    return log.messages[-1] if log.messages else None


def _mark_injected(files: set[str], log: Log | None, *entries: str) -> None:
    """Add entries whose message is about to be appended to the log."""
    files.update(entries)
    if log is None:
        return
    injected = _injected_var.get()
    if injected is None or injected.files is not files:
        injected = _Injected(files)
        _injected_var.set(injected)
    injected.entries.update(dict.fromkeys(entries, _last_message(log)))


def _forget_dropped(files: set[str], log: Log) -> None:
    """Forget injected entries that compaction or ``/undo`` removed from the log.

    An entry added at the current end of the log is kept: its message is not in
    this copy of the log yet. Entries from startup are never forgotten.
    """
    injected = _injected_var.get()
    if injected is None or injected.files is not files:
        return
    # By identity: after /undo, the same request gives an equal message again.
    last = _last_message(log)
    settled = {entry for entry, at in injected.entries.items() if at is not last}
    if not settled:
        return
    for entry in settled - _derive_loaded_files_from_log(log):
        files.discard(entry)
        del injected.entries[entry]


def _derive_loaded_files_from_log(log: Log) -> set[str]:
    """Scan the conversation log for already-injected agent instruction files.

    Used in server mode where ContextVars don't propagate across HTTP request
    contexts, causing _loaded_agent_files_var to start as None each request.
    Uses the active startup prompt's recorded sources and parses
    <agent-instructions source="..."> tags for later injections.

    Also records content hashes (prefixed with ``ch:``) so that worktree copies
    with the same content but a different path are not re-injected.
    """
    loaded: set[str] = set()
    for msg in _current_prompt_messages(log):
        if msg.metadata:
            sources = msg.metadata.get("startup_agent_instructions", {})
            loaded.update(sources)
            loaded.update(f"{_HASH_PREFIX}{digest}" for digest in sources.values())

    for msg in log.messages:
        if msg.role == "system":
            # Extract source paths from opening tags (works even if closing tag missing).
            for path_match in re.finditer(
                r'<agent-instructions source="([^"]+)">', msg.content
            ):
                path_str = path_match.group(1)
                try:
                    resolved = str(Path(path_str).expanduser().resolve())
                    loaded.add(resolved)
                except (OSError, ValueError):
                    loaded.add(path_str)
            # Extract content hashes from complete blocks so worktree copies with
            # identical content are also skipped.
            for block_match in re.finditer(
                r'<agent-instructions source="[^"]*">(.*?)</agent-instructions>',
                msg.content,
                re.DOTALL,
            ):
                # Hash the file text only: injection hashes the raw content, so
                # the heading it prepends must not enter the digest.
                body = re.sub(
                    r"\A\s*# Agent Instructions \([^\n]*\)\n\n",
                    "",
                    block_match.group(1),
                )
                loaded.add(f"{_HASH_PREFIX}{_content_hash(body)}")
            # Foreign agent workspaces already reported (notice emitted once).
            # Keyed by a hash of the resolved root, since the displayed path is
            # sanitized and may not round-trip.
            for skip_match in re.finditer(
                rf'<{_FOREIGN_TAG} id="([0-9a-f]+)"', msg.content
            ):
                loaded.add(f"{_FOREIGN_PREFIX}{skip_match.group(1)}")
    return loaded


def _foreign_root_id(root: Path) -> str:
    """Stable id for a foreign agent workspace root (dedup key for its notice).

    Hashed from the raw resolved path. ``_content_hash`` is the wrong tool
    here: it is for instruction text and collapses whitespace first, so two
    directories that differ only in whitespace (legal on POSIX) would share
    a notice id and the second workspace would never be announced.
    """
    return hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:32]


def _get_loaded_files(log: Log | None = None) -> set[str]:
    """Get (or lazily initialize) the loaded agent files set for this context.

    Normally populated by prompt_workspace() at session start. In server mode,
    the ContextVar starts as None on each request (ContextVars don't propagate
    across Flask request contexts). When the ContextVar is empty and a log is
    provided, falls back to scanning the log for already-injected files to avoid
    re-injection after CWD changes.

    Files that this hook injected and that have left the log since, for example
    through compaction, are no longer counted as loaded.
    """
    files = _loaded_agent_files_var.get()
    if files is None:
        files = _derive_loaded_files_from_log(log) if log is not None else set()
        _loaded_agent_files_var.set(files)
    elif log is not None:
        _forget_dropped(files, log)
    return files


def _format_display_path(agent_file: Path) -> str:
    """Format an agent file path for transcript display."""
    try:
        relative = agent_file.resolve().relative_to(Path.home())
        return f"~/{relative}"
    except ValueError:
        return str(agent_file.resolve())


def _current_prompt_messages(log: Log) -> list[Message]:
    """System messages of the prompt generation the provider currently sees.

    Replacement prompts carry a ``prompt_generation`` marker and supersede the
    startup prompt and earlier generations (see ``_active_prompt_generation``),
    which stay on disk. Without a marker, the leading system block is the
    startup prompt.
    """
    latest = next(
        (
            msg.metadata["prompt_generation"]
            for msg in reversed(log.messages)
            if msg.metadata and "prompt_generation" in msg.metadata
        ),
        None,
    )
    if latest is not None:
        return [
            msg
            for msg in log.messages
            if msg.role == "system"
            and msg.metadata
            and msg.metadata.get("prompt_generation") == latest
        ]
    prefix: list[Message] = []
    for msg in log.messages:
        if msg.role != "system":
            break
        prefix.append(msg)
    return prefix


def _prompt_file_roots(log: Log | None) -> set[Path]:
    """Agent roots whose instructions the current prompt generation loaded.

    Configuration alone is not evidence of loading: exclusions and selective
    context can omit a configured file. Read the prompt messages in the log
    instead, which also survives fresh server request contexts. Later tool
    output and superseded prompt generations must not grant an identity
    exemption.

    The roots are recorded when the prompt is built (``startup_agent_roots``,
    see ``prompt_workspace``) and used as recorded: re-deriving them from
    file paths now would let symlinks or directories changed since then
    redirect the exemption to another workspace.
    """
    roots: set[Path] = set()
    if log is None:
        return roots
    for msg in _current_prompt_messages(log):
        recorded = msg.metadata.get("startup_agent_roots", []) if msg.metadata else []
        roots.update(Path(root) for root in recorded)
    return roots


def _session_identity(
    workspace: Path | None, log: Log | None = None
) -> tuple[str | None, set[Path], set[Path]]:
    """Return the session's agent name, own workspace roots and adopted roots.

    The agent name comes from the chat config's agent workspace when available,
    falling back to the session workspace's ``gptme.toml``. Own roots are the
    session workspace and the agent path (resolved); an agent workspace at or
    above one of them is part of the session's own context, never foreign.

    Adopted roots are, for a session without an identity of its own (not even
    an enclosing agent workspace's), the agent workspaces whose instructions
    were loaded at startup. Only those exact
    workspaces are adopted: an enclosing agent workspace's instructions were
    not loaded, so it stays foreign.
    """
    roots: set[Path] = set()
    name: str | None = None
    try:
        chat = get_config().chat
        if chat is not None and chat.agent is not None:
            roots.add(chat.agent.resolve())
            agent_config = chat.agent_config
            if agent_config and agent_config.name:
                name = agent_config.name
    except Exception as e:  # config problems shouldn't break the hook
        logger.debug(f"Could not determine session agent from chat config: {e}")
    if workspace is not None:
        ws = workspace.resolve()
        roots.add(ws)
        if name is None:
            name = _agent_name_of(ws)
    # A session without an identity of its own may adopt the agent
    # workspaces whose instructions it already loaded at startup. A session
    # that *does* have an identity keeps it: entering another agent's
    # workspace must not hand over the identity. That includes a session
    # started inside an agent workspace (e.g. bob/projects/x), which carries
    # the enclosing workspace's identity loaded by the startup tree walk.
    inside_agent = workspace is not None and (
        _nearest_agent_root(workspace.resolve()) is not None
    )
    adopted = _prompt_file_roots(log) if name is None and not inside_agent else set()
    return name, roots, adopted


def _find_foreign_agent_root(
    agent_file: Path,
    session_name: str | None,
    own_roots: set[Path],
    adopted_roots: set[Path] | None = None,
) -> tuple[Path, str] | None:
    """Find the foreign agent workspace that ``agent_file`` belongs to, if any.

    Walks up from the file's directory (stopping at home or the filesystem root)
    to the nearest directory whose gptme.toml declares an ``[agent]`` name. That
    workspace is *foreign* when it is not one of the session's own roots (or an
    ancestor of one) and its agent name differs from the session's. A session
    without an agent name treats every other agent workspace as foreign, except
    the exact ``adopted_roots`` whose instructions it already loaded at startup.

    Both the path the file was discovered at and its symlink-resolved target
    are checked, so a symlinked ``AGENTS.md`` is foreign if either location is.
    """
    locations = [Path(os.path.abspath(agent_file)).parent]
    resolved_parent = agent_file.resolve().parent
    if resolved_parent != locations[0]:
        locations.append(resolved_parent)
    for start in locations:
        found = _walk_to_agent_root(start, session_name, own_roots, adopted_roots)
        if found is not None:
            return found
    return None


def _walk_to_agent_root(
    start: Path,
    session_name: str | None,
    own_roots: set[Path],
    adopted_roots: set[Path] | None = None,
) -> tuple[Path, str] | None:
    """Walk up from ``start`` to the nearest agent root; return it if foreign."""
    found = _nearest_agent_root(start)
    if found is None:
        return None
    resolved, name = found
    if any(root.is_relative_to(resolved) for root in own_roots):
        return None
    if adopted_roots and resolved in adopted_roots:
        return None
    if session_name is not None and name == session_name:
        return None
    return resolved, name


def _sanitize_for_notice(text: str, max_len: int = 64) -> str:
    """Make foreign-controlled text safe to quote in a system message.

    The agent name and paths come from the foreign workspace, so they must not
    be able to smuggle instructions or markup into the session's context:
    collapse whitespace/control characters, drop quote and angle-bracket
    characters, and truncate.
    """
    cleaned = "".join(
        " " if (ch.isspace() or not ch.isprintable()) else ch
        for ch in text
        if ch not in "<>\"'`"
    )
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    return cleaned or "?"


def _format_foreign_notice(
    root: Path, name: str, files: list[Path], session_name: str | None
) -> Message:
    """Build the visible notice for instructions skipped in a foreign workspace."""
    # Everything below except fixed text comes from the foreign workspace.
    name = _sanitize_for_notice(name)
    display_root = _sanitize_for_notice(_format_display_path(root), max_len=512)
    display_files = ", ".join(
        _sanitize_for_notice(_format_display_path(f), max_len=512) for f in files
    )
    if session_name:
        session_name = _sanitize_for_notice(session_name)
        reason = (
            "it defines a different agent identity than this session's "
            f"'{session_name}'"
        )
    else:
        reason = "it defines a different agent identity"
    return Message(
        "system",
        f'<{_FOREIGN_TAG} id="{_foreign_root_id(root)}" path="{display_root}" '
        f'agent="{name}">\n'
        f"Entered {display_root}, which is agent workspace '{name}'; "
        f"its instructions were not loaded ({reason}). "
        f"Skipped: {display_files}. "
        "Do not adopt that agent's identity; read the files explicitly only "
        "if the task requires it.\n"
        f"</{_FOREIGN_TAG}>",
    )


def _partition_foreign(
    agent_files: list[Path], workspace: Path | None, log: Log | None = None
) -> tuple[list[Path], dict[Path, tuple[str, list[Path]]], str | None]:
    """Split candidates into allowed files and files in foreign agent workspaces."""
    session_name, own_roots, adopted_roots = _session_identity(workspace, log)
    allowed: list[Path] = []
    foreign: dict[Path, tuple[str, list[Path]]] = {}
    for agent_file in agent_files:
        found = _find_foreign_agent_root(
            agent_file, session_name, own_roots, adopted_roots
        )
        if found is None:
            allowed.append(agent_file)
        else:
            root, name = found
            foreign.setdefault(root, (name, []))[1].append(agent_file)
    return allowed, foreign, session_name


def _session_checkout(log: Log | None, workspace: Path | None) -> CheckoutTrust | None:
    if log is None:
        return _trusted_checkout(workspace) if workspace is not None else None
    return _checkout_for_workspace(
        _recorded_checkout_trust(log.messages) or {}, workspace
    )


def inject_agent_instruction_files(
    log: Log | None,
    agent_files: Iterable[Path],
    *,
    workspace: Path | None = None,
    max_files: int | None = None,
    max_bytes: int | None = None,
    skip_tag: str = "agent-instructions-skipped",
    checkout: CheckoutTrust | None | Literal[False] = False,
) -> Generator[Message, None, None]:
    """Inject discovered agent instruction files with shared dedup semantics.

    Files inside a different gptme agent workspace are never injected; a short
    visible notice is emitted instead (once per foreign workspace). Each
    injected file is followed by a short visible message naming it, since the
    injected content itself is display-hidden.

    Args:
        log: Conversation log used for server-mode dedup fallback.
        agent_files: Candidate AGENTS/CLAUDE/GEMINI files to inject.
        workspace: Session workspace, used to determine the session's own
            agent identity and roots.
        max_files: Optional per-call cap on injected files.
        max_bytes: Optional per-call cap on combined injected content size.
        skip_tag: XML-ish tag used for skip-note system messages.
        checkout: Boundary used during discovery, if already computed.
    """
    loaded = _get_loaded_files(log)
    if checkout is False:
        checkout = _session_checkout(log, workspace)
    seen_candidates: set[str] = set()
    injected = 0
    bytes_injected = 0

    candidates = [f for f in agent_files if str(f.resolve()) not in loaded]
    if not candidates:
        return

    allowed, foreign, session_name = _partition_foreign(candidates, workspace, log)
    for root, (name, files) in foreign.items():
        logger.info(
            "Not loading instructions from agent workspace '%s' (%s): %s",
            name,
            root,
            ", ".join(str(f) for f in files),
        )
        key = f"{_FOREIGN_PREFIX}{_foreign_root_id(root)}"
        if key in loaded:
            continue
        _mark_injected(loaded, log, key)
        yield _format_foreign_notice(root, name, files, session_name)

    for agent_file in allowed:
        resolved = str(agent_file.resolve())
        if resolved in loaded or resolved in seen_candidates:
            continue
        seen_candidates.add(resolved)

        try:
            content = read_agent_file(agent_file, checkout=checkout, warn_large=False)
        except (OSError, UnicodeError) as e:
            logger.warning(f"Could not read agent file {agent_file}: {e}")
            continue

        # Skip if identical content was already injected from a different path
        # (e.g. switching cwd to a git worktree that shares the same AGENTS.md).
        content_key = f"{_HASH_PREFIX}{_content_hash(content)}"
        if content_key in loaded:
            logger.debug(f"Skipping {agent_file}: identical content already injected")
            _mark_injected(loaded, log, resolved)
            continue

        display_path = _format_display_path(agent_file)
        content_bytes = len(content.encode("utf-8"))

        if max_files is not None and injected >= max_files:
            logger.info(
                "Skipping %s: reached per-event injection cap (%d)",
                display_path,
                max_files,
            )
            yield Message(
                "system",
                f'<{skip_tag} source="{display_path}">\n'
                f"Skipped: reached per-event injection cap of {max_files} files.\n"
                f"</{skip_tag}>",
            )
            continue

        if max_bytes is not None and bytes_injected + content_bytes > max_bytes:
            logger.info(
                "Skipping %s: would exceed per-event budget (%d bytes)",
                display_path,
                max_bytes,
            )
            yield Message(
                "system",
                f'<{skip_tag} source="{display_path}">\n'
                f"Skipped: would exceed per-event budget of {max_bytes} bytes.\n"
                f"</{skip_tag}>",
            )
            continue

        _mark_injected(loaded, log, resolved, content_key)
        injected += 1
        bytes_injected += content_bytes

        # Warn only for files that actually enter the context, and once: skipped
        # files are not marked loaded and are re-read on every later event.
        try:
            warn_if_large_instruction_file(agent_file, agent_file.stat().st_size)
        except OSError:
            pass

        logger.info(f"Injecting agent instructions from {display_path}")
        yield Message(
            "system",
            f'<agent-instructions source="{display_path}">\n'
            f"# Agent Instructions ({display_path})\n\n"
            f"{content}\n"
            f"</agent-instructions>",
            # Content was captured by read_agent_file; attaching the mutable
            # pathname would let provider preparation reopen a replacement.
            # Display-only hide: the instructions still reach the LLM, but this
            # injected context message shouldn't clutter the conversation view
            # (it's transient/not persisted, so it otherwise only appeared live
            # via the message_added stream event and vanished on reload).
            hide=True,
        )
        # The instructions are hidden from the conversation view, so announce
        # the load visibly: the user should see which file entered the context,
        # not only the model.
        yield Message(
            "system",
            f"Loaded agent instructions from {display_path} ({content_bytes} bytes).",
        )


def on_cwd_changed(
    log: Log,
    workspace: Path | None,
    old_cwd: str,
    new_cwd: str,
    tool_use: Any,
) -> Generator[Message | StopPropagation, None, None]:
    """Check for new AGENTS.md files after CWD changes.

    Args:
        log: The conversation log
        workspace: Workspace directory path
        old_cwd: Previous working directory
        new_cwd: New working directory
        tool_use: The tool that caused the change
    """
    try:
        checkout = _session_checkout(log, workspace)
        new_files = find_agent_files_in_tree(
            Path(new_cwd),
            exclude=_get_loaded_files(log),
            checkout=checkout,
        )
        if not new_files:
            return
        yield from inject_agent_instruction_files(
            log, new_files, workspace=workspace, checkout=checkout
        )

    except Exception as e:
        logger.exception(f"Error in agents_md on CWD change: {e}")


def register() -> None:
    """Register the AGENTS.md injection hook."""
    register_hook(
        "agents_md_inject.on_cwd_change",
        HookType.CWD_CHANGED,
        on_cwd_changed,
        priority=0,
    )
    logger.debug("Registered AGENTS.md injection hook")
