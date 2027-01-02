"""CLI commands for Claude Code and Codex hook installation and execution.

Provides `gptme-util hooks` subcommands for integrating gptme's lesson system
with Claude Code and Codex via hooks. Codex sends the same event JSON and reads
the same answer, so both run the same command.

Subcommands:
- ``install``: Register gptme lesson hooks in a Claude Code settings.json, or
  in Codex's hooks.json with ``--codex``
- ``run``: Execute lesson matching for a CC hook event (called by CC itself)
- ``status``: Show current hook installation state
- ``uninstall``: Remove gptme hooks from the same files
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

import click

from ..dirs import _claude_config_dir, claude_config_dir_rejected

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

# Maximum lessons to inject per event
_MAX_USERPROMPTSUBMIT = 5
_MAX_PRETOOLUSE = 3

# Minimum seconds between PreToolUse lesson matches (throttle)
_PRETOOLUSE_COOLDOWN = 15

_CODEX_APPROVAL_HINT = (
    "Next: start codex, enter /hooks, and approve the two hooks.\n"
    "Codex does not run a hook you have not approved."
)


@click.group()
def hooks() -> None:
    """Integrate gptme lessons with Claude Code and Codex via hooks."""


def _codex_hooks_path() -> Path:
    """The user's Codex hooks file, in ``$CODEX_HOME`` or ``~/.codex``."""
    codex_home = os.environ.get("CODEX_HOME")
    return (Path(codex_home) if codex_home else Path.home() / ".codex") / "hooks.json"


def _hooks_file(workspace: Path, global_install: bool, codex: bool) -> Path:
    """The file that ``install`` and ``uninstall`` edit."""
    if codex:
        if global_install:
            raise click.UsageError(
                "--global is for Claude Code and --codex for Codex: run one at a time."
            )
        return _codex_hooks_path()
    return _resolve_hooks_settings_path(workspace, global_install)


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
    "--codex",
    is_flag=True,
    default=False,
    help="Install for Codex instead, into ~/.codex/hooks.json ($CODEX_HOME). "
    "This applies to all your Codex sessions.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite existing gptme hook entries if already present.",
)
def install(workspace: Path, global_install: bool, codex: bool, force: bool) -> None:
    """Register gptme lesson injection hooks for Claude Code or Codex.

    By default installs into WORKSPACE/.claude/settings.json.
    Use --global to install into ~/.claude/settings.json instead,
    or --codex to install into ~/.codex/hooks.json.

    After installation, the agent will automatically inject relevant gptme
    lessons and keyworded memories as additionalContext when the prompt or tool
    inputs match their keywords. This is the only hook you need for both: no
    separate ``memory match`` hook is required.
    """
    workspace = workspace.resolve()

    user_level = global_install or codex
    if not user_level and not (workspace / "gptme.toml").exists():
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

    settings_path = _hooks_file(workspace, global_install, codex)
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
        if codex:
            click.echo(_CODEX_APPROVAL_HINT)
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

    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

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
    if codex:
        click.echo()
        click.echo(_CODEX_APPROVAL_HINT)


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
@click.option(
    "--codex",
    is_flag=True,
    default=False,
    help="Remove from ~/.codex/hooks.json ($CODEX_HOME).",
)
def uninstall(workspace: Path, global_install: bool, codex: bool) -> None:
    """Remove gptme lesson injection hooks for Claude Code or Codex."""
    settings_path = _hooks_file(workspace.resolve(), global_install, codex)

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
            changed = True
            if new_entries:
                hooks_cfg[event] = new_entries
            else:
                del hooks_cfg[event]

    if not changed:
        click.echo(f"ℹ  No gptme hooks found in {settings_path}.")
        return

    if not hooks_cfg:
        settings.pop("hooks", None)

    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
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
    paths_to_check.append(("codex", _codex_hooks_path()))

    for scope, settings_path in paths_to_check:
        click.echo(f"[{scope}] {settings_path}")
        hooks_cfg: dict = {}
        if not settings_path.exists():
            click.echo(f"  ⚪ {settings_path.name} not found")
        else:
            try:
                hooks_cfg = _load_settings(settings_path).get("hooks", {})
            except ValueError as e:
                click.echo(f"  ❌ {settings_path.name} unusable: {e}")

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
    # Suppress diagnostic output since this command must output only JSON.
    # Only relevant if message rendering is loaded at all; importing
    # gptme.message just to set this cost hooks a large share of their runtime.
    if "gptme.message" in sys.modules:
        from ..message import set_output_format

        set_output_format("json")

    try:
        raw = sys.stdin.read()
        if not raw.strip():
            # No input — return empty (CC may call hooks with empty stdin)
            _output_empty()
            return
        hook_input = json.loads(raw)
    except (json.JSONDecodeError, OSError) as e:
        logger.debug("Failed to parse hook input: %s", e)
        _output_empty()
        return

    if not isinstance(hook_input, dict):
        # Valid JSON but not an object (e.g. a list or scalar) — CC always
        # sends an object, so anything else is malformed. Pass through.
        logger.debug("Hook input is not a JSON object: %s", type(hook_input).__name__)
        _output_empty()
        return

    event_type = hook_input.get("hook_event_name", _USERPROMPTSUBMIT)
    # When CC omits session_id, generate a unique fallback so each anonymous
    # invocation gets its own isolated dedup state rather than sharing "unknown".
    session_id = hook_input.get("session_id") or f"anon-{uuid.uuid4().hex[:12]}"

    # Determine text to match against
    if event_type == _USERPROMPTSUBMIT:
        match_text = hook_input.get("prompt", "")
        max_lessons = _MAX_USERPROMPTSUBMIT
    elif event_type == _PRETOOLUSE:
        # Throttle: avoid matching too frequently during a session
        if _is_throttled(session_id):
            _output_empty()
            return
        match_text = _extract_pretooluse_text(hook_input)
        max_lessons = _MAX_PRETOOLUSE
    else:
        # Unknown event type — pass through
        _output_empty()
        return

    if not isinstance(match_text, str) or not match_text.strip():
        # A malformed event may carry a non-string "prompt" — treat as no match.
        _output_empty()
        return

    # Find workspace root (where gptme.toml lives)
    if workspace is not None and not workspace.exists():
        # GPTME_WORKSPACE or --workspace pointed to a stale/deleted path;
        # fall through to auto-detection so the hook always outputs valid JSON.
        logger.debug(
            "Workspace path %s does not exist; falling back to auto-detection",
            workspace,
        )
        workspace = None
    if workspace is None:
        workspace = _find_workspace()
    # Workspace lessons first (they win deduplication), then the user's own
    # lesson dirs from gptme's config, as gptme chat does. Without the latter, a
    # globally installed hook did nothing in sessions outside an agent workspace.
    lesson_dirs = _load_lesson_dirs(workspace) if workspace is not None else []
    for user_dir in _user_lesson_dirs():
        if user_dir not in lesson_dirs:
            lesson_dirs.append(user_dir)
    # Keyworded memories are triggered rules too (gptme#3734). Matching them here
    # makes ``hooks install`` the one hook to install: lessons and memories both
    # fire on the prompt and on the agent's own pending tool call (gptme#4868).
    memory_candidates = _memory_candidates(workspace)
    if not lesson_dirs and not memory_candidates:
        logger.debug(
            "No gptme.toml, user lesson dirs or keyworded memories found; "
            "skipping lesson injection"
        )
        _output_empty()
        return

    # Load lessons
    try:
        from ..lessons.index import LessonIndex, active_matches
        from ..lessons.matcher import LessonMatcher, MatchContext

        index = LessonIndex(lesson_dirs=lesson_dirs) if lesson_dirs else None
        candidates = [*(index.lessons if index is not None else []), *memory_candidates]
        matcher = LessonMatcher()
        ctx = MatchContext(message=match_text)
        results = matcher.match(candidates, ctx)
    except Exception as e:
        logger.debug("Lesson matching error: %s", e)
        _output_empty()
        return

    if not results:
        _output_empty()
        return

    # Filter out already-injected lessons
    already_injected = _load_injected(session_id)
    new_results = [r for r in results if str(r.lesson.path) not in already_injected]

    if not new_results:
        _output_empty()
        return

    # Drop inactive manifest stubs before truncation so they take no slot.
    if index is not None:
        new_results = active_matches(index, new_results)
    if not new_results:
        _output_empty()
        return

    # Take top N
    new_results = new_results[:max_lessons]

    # Build context text
    parts = []
    for r in new_results:
        header = f"## {r.lesson.title}"
        body = r.lesson.body.strip()
        parts.append(f"{header}\n*Source: {r.lesson.path}*\n\n{body}")

    context = "\n\n---\n\n".join(parts)

    # Update state
    new_injected = already_injected | {str(r.lesson.path) for r in new_results}
    _save_injected(session_id, new_injected)

    # Update throttle timestamp for PreToolUse
    if event_type == _PRETOOLUSE:
        _update_throttle(session_id)

    output = {
        "hookSpecificOutput": {
            "hookEventName": event_type,
            "additionalContext": context,
        },
        "continue": True,
    }
    print(json.dumps(output))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_settings(path: Path) -> dict:
    """Load a Claude Code settings.json or Codex hooks.json, checking the parts gptme edits.

    Raises ValueError (with a user-presentable message) if the file is not
    UTF-8 JSON, is not an object, or the UserPromptSubmit/PreToolUse hook
    entries do not have the shape both programs use.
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


def _output_empty() -> None:
    """Print a no-op response for CC hooks."""
    print(json.dumps({"continue": True}))


def _find_workspace() -> Path | None:
    """Walk up from cwd looking for gptme.toml."""
    cwd = Path.cwd()
    for p in [cwd, *cwd.parents]:
        if (p / "gptme.toml").exists():
            return p
    return None


def _load_lesson_dirs(workspace: Path) -> list[Path]:
    """Read [lessons] dirs from gptme.toml."""
    toml_path = workspace / "gptme.toml"
    if not toml_path.exists():
        return [workspace / "lessons"]
    try:
        if sys.version_info >= (3, 11):
            import tomllib
        else:
            import tomli as tomllib
        # Read through the shared config reader so a legacy-encoded or BOM-prefixed
        # gptme.toml parses here exactly as it does in doctor and `context files`.
        # A strict decode here would raise UnicodeDecodeError and silently fall
        # back to workspace/lessons, ignoring the configured dirs.
        from ..config.user import _read_config_text

        cfg = tomllib.loads(_read_config_text(toml_path))
        raw_dirs = cfg.get("lessons", {}).get("dirs", ["lessons"])
        return [workspace / d for d in raw_dirs if isinstance(d, str)]
    except Exception:
        return [workspace / "lessons"]


def _memory_candidates(workspace: Path | None) -> list:
    """Keyworded living memories as lesson candidates, as ``gptme chat`` includes them.

    Opt out with ``GPTME_LESSONS_INCLUDE_MEMORIES=false``, like lesson
    auto-inclusion. A hook must never fail, so any error yields no candidates.
    """
    if os.environ.get("GPTME_LESSONS_INCLUDE_MEMORIES", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return []
    try:
        from ..memory import MemoryStore
        from ..memory.match import memory_lessons

        # None lets the shared resolver find the Git root even when the hook
        # runs from a subdirectory of a repository without gptme.toml.
        return memory_lessons(MemoryStore.from_workspace(workspace))
    except Exception as e:
        logger.debug("Skipping memory lessons: %s", e)
        return []


def _user_lesson_dirs() -> list[Path]:
    """The user's lesson dirs: gptme's config dir and ``[lessons] dirs`` in user config.

    ``[lessons] dirs`` is resolved like gptme's user config: config.runtime.toml
    defaults, then config.toml, then config.local.toml, a later list replacing an
    earlier one. Read directly with tomllib: importing gptme.config would pull in
    the tool and plugin stack, which this per-call hook avoids. Malformed files
    and values are skipped; a hook must never fail on user config.
    """
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".config"
    )
    config_dir = Path(base) / "gptme"
    dirs: list[Path] = []
    if (config_dir / "lessons").is_dir():
        dirs.append(config_dir / "lessons")
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    raw_dirs: list = []
    for name in ("config.runtime.toml", "config.toml", "config.local.toml"):
        try:
            with open(config_dir / name, "rb") as f:
                cfg = tomllib.loads(f.read().decode("utf-8-sig"))
        except Exception:
            continue
        lessons = cfg.get("lessons")
        if isinstance(lessons, dict) and isinstance(lessons.get("dirs"), list):
            raw_dirs = lessons["dirs"]
    for raw in raw_dirs:
        if isinstance(raw, str):
            path = Path(os.path.expanduser(raw))
            if path.is_dir() and path not in dirs:
                dirs.append(path)
    return dirs


# Session state (per-session injected lessons set)


def _session_state_file(session_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    return _STATE_DIR / f"{safe}.json"


def _load_injected(session_id: str) -> set[str]:
    sf = _session_state_file(session_id)
    try:
        return set(json.loads(sf.read_text(encoding="utf-8")).get("injected", []))
    except Exception:
        return set()


def _save_injected(session_id: str, injected: set[str]) -> None:
    sf = _session_state_file(session_id)
    try:
        sf.write_text(json.dumps({"injected": sorted(injected)}), encoding="utf-8")
    except Exception:
        pass


# Throttle helpers


def _throttle_file(session_id: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    _STATE_DIR.mkdir(parents=True, exist_ok=True)
    return _STATE_DIR / f"{safe}.throttle"


def _is_throttled(session_id: str) -> bool:
    import time

    tf = _throttle_file(session_id)
    try:
        last = float(tf.read_text(encoding="utf-8"))
        return (time.time() - last) < _PRETOOLUSE_COOLDOWN
    except Exception:
        return False


def _update_throttle(session_id: str) -> None:
    import time

    tf = _throttle_file(session_id)
    try:
        tf.write_text(str(time.time()), encoding="utf-8")
    except Exception:
        pass


def _extract_pretooluse_text(hook_input: dict) -> str:
    """Extract text to match from a PreToolUse event."""
    parts: list[str] = []

    tool_name = hook_input.get("tool_name", "")
    if isinstance(tool_name, str) and tool_name:
        parts.append(tool_name)

    tool_input = hook_input.get("tool_input", {})
    if isinstance(tool_input, dict):
        from .cmd_memory import _string_values

        parts.extend(_string_values(tool_input))

    # Recent transcript (assistant + tool output) for context-aware matching
    transcript = hook_input.get("transcript", [])
    recent_text: list[str] = []
    if not isinstance(transcript, list):
        transcript = []
    for entry in transcript[-6:]:  # Last 6 entries
        if not isinstance(entry, dict):
            continue
        role = entry.get("role", "")
        content = entry.get("content", "")
        if role in ("assistant", "tool") and isinstance(content, str):
            recent_text.append(content[:500])  # Truncate long outputs
        elif role in ("assistant", "tool") and isinstance(content, list):
            recent_text.extend(
                str(block.get("text", ""))[:500]
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )

    parts.extend(recent_text)
    return "\n".join(parts)
