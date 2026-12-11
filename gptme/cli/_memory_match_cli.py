"""Click-free fast execution path for ``gptme-util memory match``.

Used by ``gptme.cli._fast_util`` so per-prompt/per-tool-call memory matching
skips importing ``click`` and ``gptme.cli.util`` (~60-75 ms saved per call).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_UNSAFE_CONTROLS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _clean_multiline(value: str) -> str:
    return _UNSAFE_CONTROLS_RE.sub("", value)


def _string_values(root: object) -> list[str]:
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


def _read_match_prompt(
    prompt: str | None, pre_tool: bool
) -> tuple[str, str, str | None, bool] | None:
    """Return ``(text, event, session_id, raw_stdin)``, or ``None`` if usage error."""
    event = "PreToolUse" if pre_tool else "UserPromptSubmit"
    if prompt != "-":
        if prompt is not None:
            return prompt, event, None, False
        if not sys.stdin.isatty():
            return sys.stdin.read(), event, None, False
        return None
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw, event, None, True
    if not isinstance(payload, dict):
        return "", event, None, True
    session = payload.get("session_id")
    session_id = session if isinstance(session, str) and session else None
    event = payload.get("hook_event_name", event)
    if event == "PreToolUse":
        tool_input = payload.get("tool_input")
        if not isinstance(tool_input, dict):
            return "", event, session_id, False
        return "\n".join(_string_values(tool_input)), event, session_id, False
    if event == "UserPromptSubmit":
        value = payload.get("prompt")
        return (value if isinstance(value, str) else ""), event, session_id, False
    return "", event, session_id, False


def try_run_memory_match(argv: list[str]) -> bool:
    """Run ``gptme-util memory match`` directly without Click.

    Returns ``True`` if handled, or ``False`` to fall back to Click (for
    ``--help``, unrecognized options, or usage errors so Click renders its
    standard diagnostics).
    """
    query: str | None = None
    prompt: str | None = None
    pre_tool = False
    limit = 5
    format_ = "text"
    body_chars = 1200
    dedup_session = False
    session_id: str | None = None
    with_lessons = False
    lesson_dirs: list[Path] = []

    i = 0
    n = len(argv)
    end_opts = False
    while i < n:
        arg = argv[i]
        if not end_opts and arg == "--":
            end_opts = True
            i += 1
            continue
        if not end_opts and arg.startswith("-") and arg != "-":
            opt, has_eq, eq_val = arg.partition("=")
            if opt in ("-h", "--help"):
                return False
            if opt == "--pre-tool" and not has_eq:
                pre_tool = True
                i += 1
                continue
            if opt == "--dedup-session" and not has_eq:
                dedup_session = True
                i += 1
                continue
            if opt == "--lessons" and not has_eq:
                with_lessons = True
                i += 1
                continue
            if opt in (
                "--prompt",
                "-k",
                "--limit",
                "--format",
                "--body-chars",
                "--session-id",
                "--lesson-dir",
            ):
                if has_eq:
                    val = eq_val
                    i += 1
                else:
                    if i + 1 >= n:
                        return False
                    val = argv[i + 1]
                    i += 2
                if opt == "--prompt":
                    prompt = val
                elif opt in ("-k", "--limit"):
                    try:
                        limit = int(val)
                    except ValueError:
                        return False
                    if limit < 1:
                        return False
                elif opt == "--format":
                    if val not in ("text", "json", "hook-json"):
                        return False
                    format_ = val
                elif opt == "--body-chars":
                    try:
                        body_chars = int(val)
                    except ValueError:
                        return False
                    if body_chars < 1:
                        return False
                elif opt == "--session-id":
                    session_id = val
                elif opt == "--lesson-dir":
                    lesson_dirs.append(Path(val))
                continue
            return False
        if query is not None:
            return False
        query = arg
        i += 1

    if query is not None and prompt is not None:
        return False
    source = prompt if prompt is not None else query

    # Validate non-stdin lesson_dir errors before reading stdin so we can fall
    # back to Click cleanly without consuming stdin.
    if source != "-":
        for lesson_dir in lesson_dirs:
            if not lesson_dir.expanduser().is_dir():
                return False
        if dedup_session and not session_id:
            return False

    parsed = _read_match_prompt(source, pre_tool)
    if parsed is None:
        return False
    text, event, payload_session, raw_stdin = parsed
    session_key = session_id or payload_session
    if dedup_session and not session_key:
        if source != "-" or (raw_stdin and format_ != "hook-json"):
            sys.stderr.write(
                "Error: --dedup-session requires --session-id "
                "(or a hook payload with session_id via --prompt -)\n"
            )
            sys.exit(2)
        sys.stderr.write(
            "Warning: --dedup-session has no effect without --session-id "
            "or a hook payload session_id\n"
        )

    for lesson_dir in lesson_dirs:
        if not lesson_dir.expanduser().is_dir():
            sys.stderr.write(
                f"Warning: --lesson-dir {str(lesson_dir)!r} is not an existing directory\n"
            )

    from ..memory.match import (
        filter_unseen,
        lesson_candidates,
        match_memories,
        render_matches,
    )
    from ..memory.store import MemoryStore

    lessons = (
        lesson_candidates(lesson_dirs, include_default=with_lessons, lazy_body=True)
        if text.strip() and (with_lessons or lesson_dirs)
        else None
    )
    store = MemoryStore.from_workspace()
    if dedup_session and session_key:
        hits = filter_unseen(
            match_memories(store, text, limit=None, lessons=lessons),
            session_key,
            limit=limit,
        )
    else:
        hits = match_memories(store, text, limit=limit, lessons=lessons)

    if format_ == "json":
        print(
            json.dumps({"hits": [hit.to_dict() for hit in hits]}, indent=2, default=str)
        )
        return True

    rendered = _clean_multiline(render_matches(hits, body_chars=body_chars))
    if format_ == "hook-json":
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": event,
                        "additionalContext": rendered,
                    }
                }
            )
        )
    elif rendered:
        print(rendered)
    return True
