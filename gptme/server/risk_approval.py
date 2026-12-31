"""Risk-classified auto-approval for server tool calls.

The server asks for approval before a tool context runs, so ``TOOL_CONFIRM``
hooks such as the shell allowlist never get a say there. This module is that
say: it names the calls that need no prompt, and everything it does not
recognise keeps asking.

Classes:

- ``read-only``: ``read`` of files in the workspace, other tools declaring
  ``ToolSpec.read_only``, and shell commands that pass the CLI allowlist and only name
  paths in the workspace.
- ``workspace-write``: ``save``/``append``/``patch`` of an ordinary file in the
  workspace.

Anything that runs code (``pytest``, ``npm run build``, ``python``), reaches the
network or is not listed above prompts. A call the guardrails would block is
never auto-approved, whatever ``GPTME_GUARDRAILS`` is set to.

``GPTME_TOOL_AUTO_APPROVE`` (process environment, or ``[env]``
``TOOL_AUTO_APPROVE`` in the *user* config) selects ``off``, ``read-only``
(default) or ``workspace-write``. Project and chat config are ignored: they are
repository content or writable by the agent, and must not loosen approval.

This reduces prompts; it is not a sandbox.
"""

from __future__ import annotations

import logging
import os
import shlex
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from ..config import get_config
from ..config.project import get_project_config
from ..hooks.guardrails import _is_secret_path, _tool_block_reason
from ..prompts import AGENT_FILES
from ..tools import get_tool
from ..tools.base import ToolUse, get_path
from ..tools.save import preview_pending_save
from ..util.workspace import check_not_conversation_config

logger = logging.getLogger(__name__)

SETTING = "TOOL_AUTO_APPROVE"
MODE_OFF = "off"
MODE_READ_ONLY = "read-only"
MODE_WORKSPACE_WRITE = "workspace-write"
MODES = (MODE_OFF, MODE_READ_ONLY, MODE_WORKSPACE_WRITE)

RISK_READ_ONLY = "read-only"
RISK_WORKSPACE_WRITE = "workspace-write"
# The user said "don't ask again" for this in the project, or it is a git read.
RISK_PROJECT = "project"

_WRITE_TOOLS = ("save", "append", "patch")
# Files that configure gptme or instruct later sessions. Hidden files and
# directories (.git/hooks, .env, .pre-commit-config.yaml) are refused as well.
_PROTECTED_NAMES = frozenset(
    {
        "gptme.toml",
        "gptme.local.toml",
        "memory.md",
        *(Path(name).name.lower() for name in AGENT_FILES),
    }
)
# Markdown below these directories reaches later sessions as memory, skills or lessons.
_INSTRUCTION_DIRS = frozenset({"lessons", "memory", "skills"})
_INSTRUCTION_SUFFIXES = (".md", ".mdc")
# Options that follow symlinks out of the workspace, or take the list of paths
# to open from a file.
_UNCONFINED_LONG_OPTIONS = (
    "--follow",
    "--dereference",
    "-follow",
    "--files",
    "-files0-from",
)
# The same as short flags, per binary; "R" and "L" count for every command.
_UNCONFINED_SHORT_FLAGS = {"tree": "l", "ag": "f", "file": "f"}
# Callers hold the conversation lock, so checking a glob has to stay cheap.
_MAX_GLOB_MATCHES = 1000


@dataclass(frozen=True)
class RiskAssessment:
    """Why a call may run without a prompt."""

    risk_class: str
    reason: str


def approval_fields(
    turn_auto: bool, policy_auto: bool, risk: RiskAssessment | None
) -> dict[str, Any]:
    """``ToolExecution`` approval fields: the turn grant, then the session
    policy, then the risk class decide whether a call runs without a prompt."""
    # Subprocess subagents also use assess_tool_risk without server extras.
    from .approval_policy import SOURCE_RISK_CLASS, SOURCE_SESSION_POLICY, SOURCE_TURN

    return {
        "auto_confirm": turn_auto or policy_auto or risk is not None,
        "approval_source": SOURCE_TURN
        if turn_auto
        else SOURCE_SESSION_POLICY
        if policy_auto
        else SOURCE_RISK_CLASS
        if risk
        else None,
        "risk_class": risk.risk_class if risk else None,
        "approval_reason": risk.reason if risk else None,
    }


def auto_approve_mode() -> str:
    value = os.environ.get(f"GPTME_{SETTING}") or get_config().user.env.get(SETTING)
    if not value:
        return MODE_READ_ONLY
    if value not in MODES:
        logger.warning("Unknown %s value %r; not auto-approving", SETTING, value)
        return MODE_OFF
    return value


def assess_tool_risk(
    tool_use: ToolUse, workspace: Path, cwd: Path | None = None
) -> RiskAssessment | None:
    """Return why ``tool_use`` needs no prompt, or None to ask the user.

    ``cwd`` is the directory the call will run in, when an earlier command may
    have moved the shell away from ``workspace``.
    """
    try:
        mode = auto_approve_mode()
        if mode == MODE_OFF:
            return None
        root = workspace.resolve()
        cwd = (cwd or root).resolve()
        # A workspace holding the home directory is no boundary at all.
        if Path.home().resolve().is_relative_to(root) or not cwd.is_relative_to(root):
            return None
        tool = get_tool(tool_use.tool)
        if tool is None or tool.is_mcp:
            return None
        if _tool_block_reason(tool_use, None, cwd) is not None:
            return None

        # ``read`` declares read_only too, but it opens any path it is given.
        if tool.name == "read":
            return _assess_read(tool_use, root, cwd)
        if tool.read_only:
            return RiskAssessment(RISK_READ_ONLY, f"{tool.name} cannot modify state")
        if tool.name == "shell":
            risk = _assess_shell(tool_use, root, cwd)
        elif tool.name in _WRITE_TOOLS and mode == MODE_WORKSPACE_WRITE:
            risk = _assess_write(tool_use, root, cwd)
        else:
            risk = None
        if risk is not None:
            return risk
        from ..hooks.project_permissions import assess

        reason = assess(tool_use, root, cwd).reason
        return RiskAssessment(RISK_PROJECT, reason) if reason else None
    except Exception:
        logger.warning("Could not assess tool risk; asking", exc_info=True)
        return None


def _resolve_in_root(path: Path, root: Path, cwd: Path) -> Path | None:
    path = path.expanduser()
    resolved = (path if path.is_absolute() else cwd / path).resolve()
    return resolved if resolved.is_relative_to(root) else None


def _may_hold_credentials(path: Path, root: Path) -> bool:
    parts = [part.lower() for part in path.relative_to(root).parts]
    if ".git" in parts or any(part.startswith(".env") for part in parts):
        return True
    # The rest of the secret-name census lives in the guardrails hook, but
    # anchored at "~". A workspace-relative path maps onto it through each
    # tail of the path spelled as if it started at "~": a file or directory
    # the census lists (netrc, pypirc, .ssh, *.pem, id_rsa, …) refuses
    # auto-approval wherever it appears in the workspace, while ordinary
    # project files (src/main.py, .github/workflows/ci.yml) still approve.
    # The synthetic "~" spelling is exempted at the user's home, mirroring
    # the guardrails scanner's own container semantics: with HOME=/root the
    # broad "/root/" system prefix would otherwise flag every synthetic
    # spelling, while the workspace never contains the synthetic path, so
    # exempting it there would not help.
    return any(
        _is_secret_path("~/" + "/".join(parts[i:]), Path.home())
        for i in range(len(parts))
    )


def pending_save_diff(
    tool_use: ToolUse, workspace: Path | None, cwd: Path
) -> str | None:
    """What a ``save`` waiting for approval changes, for clients to show.

    The diff holds lines of the file that is there now, so showing it is a read
    that nobody approved. Hence the rule for a ``read`` that needs no approval:
    a file in the workspace that can't hold credentials, and a workspace that
    holds the home directory is no boundary at all.
    """
    if tool_use.tool != "save" or workspace is None:
        return None
    try:
        root = workspace.resolve()
        if Path.home().resolve().is_relative_to(root):
            return None
        path = get_path(tool_use.content, tool_use.args, tool_use.kwargs)
        resolved = _resolve_in_root(path, root, cwd)
        if resolved is None or _may_hold_credentials(resolved, root):
            return None
        check_not_conversation_config(resolved)
        return preview_pending_save(tool_use, resolved)
    except (OSError, RuntimeError, TypeError, ValueError):
        # TypeError: a native call can carry a path that is no string.
        return None


def _assess_read(tool_use: ToolUse, root: Path, cwd: Path) -> RiskAssessment | None:
    from ..tools.read import _configured_read_root, _get_read_paths

    paths = _get_read_paths(tool_use.content, tool_use.args, tool_use.kwargs)
    # GPTME_READ_ROOT, not the cwd, anchors relative reads when it is set.
    read_root, error = _configured_read_root()
    if not paths or error:
        return None
    for path in paths:
        resolved = _resolve_in_root(path, root, read_root or cwd)
        if resolved is None or _may_hold_credentials(resolved, root):
            return None
    return RiskAssessment(RISK_READ_ONLY, "reads files in the workspace")


_SEPARATORS = ("|", "||", "|&", "&&", "&", ";")


def _shell_tokens(cmd: str, posix: bool) -> list[str]:
    lexer = shlex.shlex(cmd, posix=posix, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def _separators(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token in _SEPARATORS]


def _assess_shell(tool_use: ToolUse, root: Path, cwd: Path) -> RiskAssessment | None:
    from ..tools.shell import get_shell_command
    from ..tools.shell_validation import shell_allowlist_hook

    if os.name == "nt":
        return None
    cmd = get_shell_command(tool_use.content, tool_use.args, tool_use.kwargs)
    # The CLI policy decides what is read-only; the checks below only narrow it.
    if shell_allowlist_hook(tool_use, cmd, cwd) is None:
        return None

    # shlex splits on a carriage return, which bash keeps in a file name, and
    # it does not know comments here: a quote in one would swallow the lines
    # after it, which bash still runs. So every line must lex on its own.
    if "\r" in cmd:
        return None
    try:
        for line in cmd.split("\n"):
            _shell_tokens(line, posix=True)
    except ValueError:
        return None
    tokens = _shell_tokens(cmd, posix=True)
    # Escapes and quotes can turn a separator into a file name (``cat \|``
    # opens the file ``|``) that shlex reports as a bare ``|``. Count the
    # separators with quoting kept apart; if they disagree, ask.
    if "\\" in cmd or _separators(tokens) != _separators(
        _shell_tokens(cmd, posix=False)
    ):
        return None
    # ``ls -R`` lists links without following them; ``grep -R`` follows them.
    recursive = "" if tokens[:1] == ["ls"] and not _separators(tokens) else "R"
    unconfined = f"L{recursive}" + "".join(
        flags for name, flags in _UNCONFINED_SHORT_FLAGS.items() if name in tokens
    )
    for token in tokens:
        if token in _SEPARATORS:
            continue
        # Expansions and input redirections hide which path is opened, and
        # ``cd`` changes what every later relative path means. Bracket globs
        # cannot be checked: Path.glob reads ``[^a]`` and ``[[:alpha:]]``
        # differently from bash.
        if token == "cd" or any(char in token for char in "$~{<["):
            return None
        # Whether ``--`` ended the options can't be told without knowing every
        # command's syntax (``grep -e -- -R``: it is the value of ``-e``). So a
        # dash always has to pass as an option here and as a file name below.
        if token.startswith("-"):
            # An attached path (-f/etc/x) or an option reaching further.
            if "/" in token or ".." in token:
                return None
            if token.startswith(_UNCONFINED_LONG_OPTIONS):
                return None
            if not token.startswith("--") and set(token) & set(unconfined):
                return None
            # --file=patterns or -fpatterns opens the value. Which short option
            # takes one is unknown here, so check every tail of the token.
            if token.startswith("--"):
                values = [token.partition("=")[2]] if "=" in token else []
            else:
                values = [token[i:] for i in range(1, len(token))]
            for value in filter(None, values):
                resolved = _resolve_in_root(Path(value), root, cwd)
                if resolved is None or _may_hold_credentials(resolved, root):
                    return None
        # A glob can match a symlink that leads elsewhere.
        names = [token]
        if any(char in token for char in "*?"):
            # Absolute and recursive globs are not worth expanding to check.
            if token.startswith("/") or "**" in token:
                return None
            # bash before 5.2 (no globskipdots) lets ``.*`` and ``.?`` match
            # ``..``, which pathlib never yields, so the parent directory
            # would be read without being checked.
            if any(
                part.startswith(".") and any(char in part for char in "*?")
                for part in token.split("/")
            ):
                return None
            matches = list(islice(cwd.glob(token), _MAX_GLOB_MATCHES + 1))
            if len(matches) > _MAX_GLOB_MATCHES:
                return None
            # A file named ``-R`` would reach the command as an option.
            if any(match.name.startswith("-") for match in matches):
                return None
            names += [str(match) for match in matches]
        for name in names:
            resolved = _resolve_in_root(Path(name), root, cwd)
            if resolved is None or _may_hold_credentials(resolved, root):
                return None
    return RiskAssessment(RISK_READ_ONLY, "allowlisted command within the workspace")


def _instructs_later_sessions(parts: tuple[str, ...], root: Path) -> bool:
    """Whether the file at ``parts`` below ``root`` is loaded as memory, skill or lesson."""
    if not parts[-1].lower().endswith(_INSTRUCTION_SUFFIXES):
        return False
    # At any depth: a later session can have a subdirectory as its workspace.
    if _INSTRUCTION_DIRS & {part.lower() for part in parts[:-1]}:
        return True
    project = get_project_config(root, quiet=True)
    user_lessons = get_config().user.lessons
    configured = [
        *(project.lessons.dirs if project else []),
        *(user_lessons.dirs if user_lessons else []),
    ]
    path = root.joinpath(*parts)
    return any(
        path.is_relative_to(base)
        for name in configured
        for base in (
            Path(os.path.normpath(root / Path(name).expanduser())),
            (root / Path(name).expanduser()).resolve(),
        )
    )


def _assess_write(tool_use: ToolUse, root: Path, cwd: Path) -> RiskAssessment | None:
    # Resolve the target exactly as the tools do.
    content = tool_use.content
    if tool_use.kwargs:
        key = "patch" if tool_use.tool == "patch" else "content"
        content = tool_use.kwargs.get(key, content)
    path = get_path(content, tool_use.args, tool_use.kwargs)
    target = _resolve_in_root(path, root, cwd)
    if target is None or target == root:
        return None
    # Check the spelling that was asked for as well: a symlink named AGENTS.md
    # resolves to an ordinary file, but later sessions load it as AGENTS.md.
    requested = Path(os.path.normpath(cwd / path.expanduser())).relative_to(root)
    for parts in (target.relative_to(root).parts, requested.parts):
        if any(part.startswith(".") for part in parts):
            return None
        if parts[-1].lower() in _PROTECTED_NAMES:
            return None
        if _instructs_later_sessions(parts, root):
            return None
    # A hard link can share its content with a file outside the workspace.
    if target.exists() and (not target.is_file() or target.stat().st_nlink > 1):
        return None
    return RiskAssessment(RISK_WORKSPACE_WRITE, "edits a file in the workspace")
