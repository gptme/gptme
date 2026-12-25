"""CLI commands for Claude Code hook installation and execution.

Provides `gptme-util hooks` subcommands for integrating gptme's lesson system
with Claude Code via hooks.

Subcommands:
- ``install``: Register gptme lesson hooks in a Claude Code settings.json
- ``run``: Execute lesson matching for a CC hook event (called by CC itself)
- ``status``: Show current hook installation state
- ``uninstall``: Remove gptme hooks from a Claude Code settings.json
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import click

from ..dirs import _claude_config_dir, claude_config_dir_rejected

# The hook-run helpers live in ``_hooks_run`` so ``gptme-util hooks run`` can
# dispatch without importing click; re-exported here for callers and tests.
from ._hooks_run import (  # noqa: F401
    _extract_pretooluse_text,
    _load_lesson_dirs,
    _memory_candidates,
    _user_lesson_dirs,
)

logger = logging.getLogger(__name__)


def _resolve_global_settings_path() -> Path | None:
    """Return the global Claude settings.json path, or None if CLAUDE_CONFIG_DIR is rejected."""
    if claude_config_dir_rejected(os.environ.get("CLAUDE_CONFIG_DIR")):
        return None
    return _claude_config_dir() / "settings.json"


def _resolve_hooks_settings_path(workspace: Path, global_install: bool) -> Path:
    """Resolve the target settings.json path, refusing --global when CLAUDE_CONFIG_DIR is rejected."""
    if not global_install:
        return workspace / ".claude" / "settings.json"
    resolved = _resolve_global_settings_path()
    if resolved is None:
        click.echo(
            "❌ Refusing --global because CLAUDE_CONFIG_DIR is invalid.",
            err=True,
        )
        sys.exit(1)
    return resolved


# Hook command that CC will invoke
_HOOK_COMMAND = "gptme-util hooks run"

# CC hook event types we register
_USERPROMPTSUBMIT = "UserPromptSubmit"
_PRETOOLUSE = "PreToolUse"

# Tools to match in PreToolUse (same as the existing hook)
# All tools: lessons must also see edits, writes, subagent dispatches and
# messages to other agents (gptme/gptme#4868). The per-session throttle bounds
# how often PreToolUse matching actually runs.
_PRETOOLUSE_MATCHER = "*"

# Timeout for hook execution (seconds)
_HOOK_TIMEOUT = 10

# Per-session dedup state (in tmpdir, cleared when system reboots)
_STATE_DIR = Path(tempfile.gettempdir()) / "gptme-lesson-hooks"


@click.group()
def hooks() -> None:
    """Integrate gptme lessons with Claude Code via hooks."""


@hooks.command("install")
@click.option(
    "--workspace",
    default=".",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Workspace directory (must contain gptme.toml). "
    "Defaults to current directory.",
)
@click.option(
    "--global",
    "global_install",
    is_flag=True,
    default=False,
    help="Install into ~/.claude/settings.json instead of workspace settings.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite existing gptme hook entries if already present.",
)
def install(workspace: Path, global_install: bool, force: bool) -> None:
    """Register gptme lesson injection hooks in a Claude Code settings.json.

    By default installs into WORKSPACE/.claude/settings.json.
    Use --global to install into ~/.claude/settings.json instead.

    After installation, Claude Code will automatically inject relevant gptme
    lessons and keyworded memories as additionalContext when the prompt or tool
    inputs match their keywords. This is the only hook you need for both: no
    separate ``memory match`` hook is required.
    """
    workspace = workspace.resolve()

    if not global_install and not (workspace / "gptme.toml").exists():
        if not force:
            click.echo(
                f"⚠  No gptme.toml found in {workspace}. "
                "This workspace may not have a lessons directory.\n"
                "Continue anyway? (pass --force to skip this check)\n"
                "Hint: run from a directory containing gptme.toml, "
                "or use --global for the user-level settings.",
                err=True,
            )
            sys.exit(1)

    settings_path = _resolve_hooks_settings_path(workspace, global_install)

    settings_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing settings
    if settings_path.exists():
        try:
            settings: dict = _load_settings(settings_path)
        except ValueError as e:
            click.echo(f"❌ {e}", err=True)
            sys.exit(1)
    else:
        settings = {}

    hooks_cfg: dict = settings.setdefault("hooks", {})

    # Check if already installed (both hooks must be present to skip)
    prompt_installed = _is_hook_installed(hooks_cfg, _USERPROMPTSUBMIT)
    pretooluse_installed = _is_hook_installed(hooks_cfg, _PRETOOLUSE)
    if prompt_installed and pretooluse_installed and not force:
        click.echo(
            f"ℹ  gptme lesson hooks already present in {settings_path}.\n"
            "   Use --force to overwrite."
        )
        return

    # Build hook entries
    prompt_entry = {
        "hooks": [
            {
                "type": "command",
                "command": _HOOK_COMMAND,
                "timeout": _HOOK_TIMEOUT,
            }
        ]
    }
    pretooluse_entry = {
        "matcher": _PRETOOLUSE_MATCHER,
        "hooks": [
            {
                "type": "command",
                "command": _HOOK_COMMAND,
                "timeout": _HOOK_TIMEOUT,
            }
        ],
    }

    # Inject or replace
    _upsert_hook_entry(hooks_cfg, _USERPROMPTSUBMIT, prompt_entry, force)
    _upsert_hook_entry(hooks_cfg, _PRETOOLUSE, pretooluse_entry, force)

    settings_path.write_text(json.dumps(settings, indent=2) + "\n")

    click.echo(f"✅ gptme lesson hooks installed into {settings_path}")
    click.echo()
    click.echo("Hooks registered:")
    click.echo(f"  • UserPromptSubmit → {_HOOK_COMMAND}")
    click.echo(f"  • PreToolUse (matcher: {_PRETOOLUSE_MATCHER}) → {_HOOK_COMMAND}")
    click.echo()
    click.echo(
        "Lessons will be injected as additionalContext when your prompt or tool\n"
        "inputs match lesson keywords from your gptme workspace."
    )


@hooks.command("uninstall")
@click.option(
    "--workspace",
    default=".",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Workspace directory. Defaults to current directory.",
)
@click.option(
    "--global",
    "global_install",
    is_flag=True,
    default=False,
    help="Remove from ~/.claude/settings.json.",
)
def uninstall(workspace: Path, global_install: bool) -> None:
    """Remove gptme lesson injection hooks from a Claude Code settings.json."""
    workspace = workspace.resolve()

    settings_path = _resolve_hooks_settings_path(workspace, global_install)

    if not settings_path.exists():
        click.echo(f"ℹ  No settings file found at {settings_path}.")
        return

    try:
        settings: dict = _load_settings(settings_path)
    except ValueError as e:
        click.echo(f"❌ {e}", err=True)
        sys.exit(1)

    hooks_cfg = settings.get("hooks", {})
    changed = False

    for event in (_USERPROMPTSUBMIT, _PRETOOLUSE):
        entries = hooks_cfg.get(event, [])
        new_entries = _without_gptme_hooks(entries)
        if new_entries != entries:
            hooks_cfg[event] = new_entries
            changed = True

    if not changed:
        click.echo(f"ℹ  No gptme hooks found in {settings_path}.")
        return

    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    click.echo(f"✅ gptme lesson hooks removed from {settings_path}")


@hooks.command("status")
@click.option(
    "--workspace",
    default=".",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Workspace directory. Defaults to current directory.",
)
def status(workspace: Path) -> None:
    """Show gptme hook installation status for a workspace."""
    workspace = workspace.resolve()

    paths_to_check: list[tuple[str, Path]] = [
        ("workspace", workspace / ".claude" / "settings.json"),
    ]
    global_path = _resolve_global_settings_path()
    if global_path is not None:
        paths_to_check.append(("global", global_path))
    else:
        click.echo("[global] disabled (CLAUDE_CONFIG_DIR is invalid)")
        click.echo()

    for scope, settings_path in paths_to_check:
        click.echo(f"[{scope}] {settings_path}")
        hooks_cfg: dict = {}
        if not settings_path.exists():
            click.echo("  ⚪ settings.json not found")
        else:
            try:
                hooks_cfg = _load_settings(settings_path).get("hooks", {})
            except ValueError as e:
                click.echo(f"  ❌ settings.json unusable: {e}")

        for event in (_USERPROMPTSUBMIT, _PRETOOLUSE):
            installed = _is_hook_installed(hooks_cfg, event)
            mark = "✅" if installed else "⚪"
            click.echo(f"  {mark} {event}")
        click.echo()


@hooks.command("run")
@click.option(
    "--workspace",
    default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="Workspace directory (must contain gptme.toml). "
    "Overrides auto-detection from cwd. "
    "Useful for testing or when running outside the workspace.",
    envvar="GPTME_WORKSPACE",
)
def run(workspace: Path | None = None) -> None:
    """Execute gptme lesson matching for a Claude Code hook event.

    Reads the CC hook event JSON from stdin and prints an additionalContext
    response. This is the command registered in settings.json by 'hooks install'.

    Event types handled:
    - UserPromptSubmit: matches against the user's prompt text
    - PreToolUse: matches against tool name, inputs, and recent transcript

    Output JSON format:
    {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit",
                            "additionalContext": "..."}, "continue": true}

    Lessons are matched using gptme's keyword/pattern system and workspace's
    gptme.toml [lessons] dirs. Keyworded memories (``gptme-util memory save
    --keyword``) are matched in the same pass, so this one hook covers both;
    set GPTME_LESSONS_INCLUDE_MEMORIES=false to leave them out. Already-injected
    lessons are tracked per session to avoid duplicates.
    """
    from ._hooks_run import run_hook

    run_hook(
        workspace,
        state_dir=_STATE_DIR,
        user_lesson_dirs_fn=_user_lesson_dirs,
        memory_candidates_fn=_memory_candidates,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_settings(path: Path) -> dict:
    """Load a Claude Code settings.json, checking the parts gptme edits.

    Raises ValueError (with a user-presentable message) if the file is not
    UTF-8 JSON, is not an object, or the UserPromptSubmit/PreToolUse hook
    entries do not have the shape Claude Code writes.
    """
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"Failed to read {path}: {e}") from e
    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain a JSON object")
    hooks_cfg = settings.get("hooks", {})
    if not isinstance(hooks_cfg, dict):
        raise ValueError(f"{path}: 'hooks' must be an object")
    for event in (_USERPROMPTSUBMIT, _PRETOOLUSE):
        entries = hooks_cfg.get(event, [])
        if not isinstance(entries, list) or not all(
            isinstance(e, dict)
            and isinstance(e.get("hooks", []), list)
            and all(
                isinstance(h, dict) and isinstance(h.get("command", ""), str)
                for h in e.get("hooks", [])
            )
            for e in entries
        ):
            raise ValueError(
                f"{path}: hooks.{event} must be a list of "
                '{"hooks": [{...}]} entries'
            )
    return settings


def _is_gptme_entry(entry: dict) -> bool:
    """Return True if this hook entry was installed by gptme."""
    for h in entry.get("hooks", []):
        cmd = h.get("command", "")
        if _HOOK_COMMAND in cmd:
            return True
    return False


def _without_gptme_hooks(entries: list[dict]) -> list[dict]:
    """Remove owned commands, retaining unrelated hooks and entry metadata."""
    result = []
    for entry in entries:
        if not _is_gptme_entry(entry):
            result.append(entry)
            continue
        remaining = [
            hook
            for hook in entry.get("hooks", [])
            if _HOOK_COMMAND not in hook.get("command", "")
        ]
        if remaining:
            result.append({**entry, "hooks": remaining})
    return result


def _is_hook_installed(hooks_cfg: dict, event: str) -> bool:
    """Return True if a gptme hook entry already exists for this event."""
    return any(_is_gptme_entry(e) for e in hooks_cfg.get(event, []))


def _upsert_hook_entry(
    hooks_cfg: dict, event: str, new_entry: dict, force: bool
) -> None:
    """Insert or replace a gptme hook entry for the given event."""
    entries: list[dict] = hooks_cfg.setdefault(event, [])
    if force:
        # Replace owned commands without deleting their unrelated siblings.
        entries[:] = _without_gptme_hooks(entries)
    elif _is_hook_installed(hooks_cfg, event):
        # Already present for this event — skip to avoid duplicate entries
        return
    entries.append(new_entry)
