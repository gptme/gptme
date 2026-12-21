"""Click-free fast execution path for ``gptme-util hooks run``.

Keeping this module independent of ``click`` and ``gptme.cli.util`` allows
``gptme-util hooks run`` (invoked on every Claude Code prompt and tool call)
to skip ~60 ms of Click/CLI construction overhead.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..lessons.index import LessonIndex

logger = logging.getLogger(__name__)

_USERPROMPTSUBMIT = "UserPromptSubmit"
_PRETOOLUSE = "PreToolUse"

# Maximum lessons to inject per event
_MAX_USERPROMPTSUBMIT = 5
_MAX_PRETOOLUSE = 3

# Minimum seconds between PreToolUse lesson matches (throttle)
_PRETOOLUSE_COOLDOWN = 15


def _default_state_dir() -> Path:
    import tempfile

    return Path(tempfile.gettempdir()) / "gptme-lesson-hooks"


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
        # Accept a BOM, and fall back to the shared config reader for a
        # legacy-encoded file so it parses here exactly as in doctor and
        # `context files`. The fallback imports gptme.config, so only a
        # non-UTF-8 file pays for it.
        raw = toml_path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            from ..config.user import _read_config_text

            text = _read_config_text(toml_path)
        cfg = tomllib.loads(text)
        raw_dirs = cfg.get("lessons", {}).get("dirs", ["lessons"])
        return [workspace / d for d in raw_dirs if isinstance(d, str)]
    except Exception:
        return [workspace / "lessons"]


def _memory_candidates(workspace: Path | None) -> list:
    """Keyworded living memories as lesson candidates, as ``gptme chat`` includes them."""
    if os.environ.get("GPTME_LESSONS_INCLUDE_MEMORIES", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return []
    try:
        from ..memory.match import memory_lessons
        from ..memory.store import MemoryStore

        return memory_lessons(MemoryStore.from_workspace(workspace), lazy_body=True)
    except Exception as e:
        logger.debug("Skipping memory lessons: %s", e)
        return []


def _user_lesson_dirs() -> list[Path]:
    """The user's lesson dirs: gptme's config dir and ``[lessons] dirs`` in user config."""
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


def _session_state_file(session_id: str, state_dir: Path) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / f"{safe}.json"


def _load_injected(session_id: str, state_dir: Path) -> set[str]:
    sf = _session_state_file(session_id, state_dir)
    try:
        return set(json.loads(sf.read_text()).get("injected", []))
    except Exception:
        return set()


def _save_injected(session_id: str, injected: set[str], state_dir: Path) -> None:
    sf = _session_state_file(session_id, state_dir)
    try:
        sf.write_text(json.dumps({"injected": sorted(injected)}))
    except Exception:
        pass


def _throttle_file(session_id: str, state_dir: Path) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", session_id)
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / f"{safe}.throttle"


def _is_throttled(session_id: str, state_dir: Path) -> bool:
    import time

    tf = _throttle_file(session_id, state_dir)
    try:
        last = float(tf.read_text())
        return (time.time() - last) < _PRETOOLUSE_COOLDOWN
    except Exception:
        return False


def _update_throttle(session_id: str, state_dir: Path) -> None:
    import time

    tf = _throttle_file(session_id, state_dir)
    try:
        tf.write_text(str(time.time()))
    except Exception:
        pass


def _extract_string_values(root: object) -> list[str]:
    """Collect strings from nested dict/list trees without importing cmd_memory."""
    values: list[str] = []
    pending: list[object] = [root]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, dict):
            pending.extend(reversed(value.values()))
        elif isinstance(value, list):
            pending.extend(reversed(value))
    return values


def _extract_pretooluse_text(hook_input: dict) -> str:
    """Extract text to match from a PreToolUse event."""
    parts: list[str] = []

    tool_name = hook_input.get("tool_name", "")
    if isinstance(tool_name, str) and tool_name:
        parts.append(tool_name)

    tool_input = hook_input.get("tool_input", {})
    if isinstance(tool_input, dict):
        parts.extend(_extract_string_values(tool_input))

    transcript = hook_input.get("transcript", [])
    recent_text: list[str] = []
    if not isinstance(transcript, list):
        transcript = []
    for entry in transcript[-6:]:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role", "")
        content = entry.get("content", "")
        if role in ("assistant", "tool") and isinstance(content, str):
            recent_text.append(content[:500])
        elif role in ("assistant", "tool") and isinstance(content, list):
            recent_text.extend(
                str(block.get("text", ""))[:500]
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )

    parts.extend(recent_text)
    return "\n".join(parts)


def _active_non_memory(
    index: LessonIndex, matches: list, memory_paths: set[Path]
) -> list:
    """Like ``active_matches`` but leaves memory stubs alone (not in the index).

    Memories are identified by origin, not by category: a skill or lesson under
    a ``memory/`` directory also has category "memory".
    """
    kept = []
    for match in matches:
        lesson = match.lesson
        if lesson.path not in memory_paths:
            if lesson.is_stub:
                match.lesson = lesson = index.materialize_lesson(lesson)
            if lesson.metadata.status != "active":
                continue
        kept.append(match)
    return kept


def run_hook(
    workspace: Path | None = None,
    *,
    state_dir: Path | None = None,
    user_lesson_dirs_fn: Callable[[], list[Path]] | None = None,
    memory_candidates_fn: Callable[[Path | None], list] | None = None,
) -> None:
    """Execute gptme lesson & memory matching for a Claude Code hook event."""
    effective_state_dir = _default_state_dir() if state_dir is None else state_dir
    get_user_dirs = (
        _user_lesson_dirs if user_lesson_dirs_fn is None else user_lesson_dirs_fn
    )
    get_mem_candidates = (
        _memory_candidates if memory_candidates_fn is None else memory_candidates_fn
    )

    if "gptme.message" in sys.modules:
        from ..message import set_output_format

        set_output_format("json")

    try:
        raw = sys.stdin.read()
        if not raw.strip():
            _output_empty()
            return
        hook_input = json.loads(raw)
    except (json.JSONDecodeError, OSError) as e:
        logger.debug("Failed to parse hook input: %s", e)
        _output_empty()
        return

    if not isinstance(hook_input, dict):
        logger.debug("Hook input is not a JSON object: %s", type(hook_input).__name__)
        _output_empty()
        return

    event_type = hook_input.get("hook_event_name", _USERPROMPTSUBMIT)
    session_id = hook_input.get("session_id")
    if not session_id:
        import uuid

        session_id = f"anon-{uuid.uuid4().hex[:12]}"

    if event_type == _USERPROMPTSUBMIT:
        match_text = hook_input.get("prompt", "")
        max_lessons = _MAX_USERPROMPTSUBMIT
    elif event_type == _PRETOOLUSE:
        if _is_throttled(session_id, effective_state_dir):
            _output_empty()
            return
        match_text = _extract_pretooluse_text(hook_input)
        max_lessons = _MAX_PRETOOLUSE
    else:
        _output_empty()
        return

    if not isinstance(match_text, str) or not match_text.strip():
        _output_empty()
        return

    if workspace is not None and not workspace.exists():
        logger.debug(
            "Workspace path %s does not exist; falling back to auto-detection",
            workspace,
        )
        workspace = None
    if workspace is None:
        workspace = _find_workspace()

    lesson_dirs = _load_lesson_dirs(workspace) if workspace is not None else []
    for user_dir in get_user_dirs():
        if user_dir not in lesson_dirs:
            lesson_dirs.append(user_dir)

    memory_candidates = get_mem_candidates(workspace)
    if not lesson_dirs and not memory_candidates:
        logger.debug(
            "No gptme.toml, user lesson dirs or keyworded memories found; "
            "skipping lesson injection"
        )
        _output_empty()
        return

    try:
        from ..lessons.index import LessonIndex
        from ..lessons.matcher import LessonMatcher, MatchContext

        index = (
            LessonIndex(lesson_dirs=lesson_dirs, metadata_only=True)
            if lesson_dirs
            else None
        )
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

    already_injected = _load_injected(session_id, effective_state_dir)
    new_results = [r for r in results if str(r.lesson.path) not in already_injected]

    if not new_results:
        _output_empty()
        return

    # Drop inactive manifest stubs before truncation so they take no slot
    # (#6037). Memory stubs are read from their own file below and carry no
    # skill status, so only lesson/skill stubs go through the index.
    memory_paths = {c.path for c in memory_candidates}
    if index is not None:
        new_results = _active_non_memory(index, new_results, memory_paths)
    if not new_results:
        _output_empty()
        return

    new_results = new_results[:max_lessons]
    for result in new_results:
        if result.lesson.is_stub:
            if result.lesson.path in memory_paths:
                from ..memory.schema import read_entry_body

                try:
                    body = read_entry_body(result.lesson.path)
                except (OSError, UnicodeDecodeError):
                    body = ""
                result.lesson.body = body.strip() or result.lesson.description
                result.lesson.is_stub = False
            elif index is not None:
                result.lesson = index.materialize_lesson(result.lesson)

    parts = []
    for r in new_results:
        header = f"## {r.lesson.title}"
        body = r.lesson.body.strip()
        parts.append(f"{header}\n*Source: {r.lesson.path}*\n\n{body}")

    context = "\n\n---\n\n".join(parts)

    new_injected = already_injected | {str(r.lesson.path) for r in new_results}
    _save_injected(session_id, new_injected, effective_state_dir)

    if event_type == _PRETOOLUSE:
        _update_throttle(session_id, effective_state_dir)

    output = {
        "hookSpecificOutput": {
            "hookEventName": event_type,
            "additionalContext": context,
        },
        "continue": True,
    }
    print(json.dumps(output))
