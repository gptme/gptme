"""gptme-util memory — cross-harness memory store CLI.

Entries are Claude Code compatible markdown files (``name``, ``description``,
``metadata.type`` frontmatter) read from an ordered list of roots and written
to one scope. Any harness can wrap these commands: Claude Code through hooks,
Codex through an AGENTS.md snippet, gptme through the ``memory`` tool.

See gptme/gptme#3734 for the design.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Literal

import click

from ..memory.schema import (
    DISGUISED_NAME_RE,
    DISGUISED_TEXT_RE,
    STATUSES,
    printable,
)

# C0/C1 controls. ``keep_newlines`` still drops ESC/CSI/CR (CR overwrites the
# current terminal line) but preserves \t and \n so markdown stays readable.
_ALL_CONTROLS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_UNSAFE_CONTROLS_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _strip(value: str, *, keep_newlines: bool = False) -> str:
    """Strip terminal controls from untrusted memory text."""
    pattern = _UNSAFE_CONTROLS_RE if keep_newlines else _ALL_CONTROLS_RE
    return pattern.sub("", value)


def _clean(value: str, *, keep_newlines: bool = False) -> str:
    """Make untrusted memory text safe to print.

    A single-line value is a name or a path: characters that could disguise it
    are shown as escapes. Multi-line text is file content and stays as it is.
    """
    text = _strip(value, keep_newlines=keep_newlines)
    return text if keep_newlines else printable(text, DISGUISED_NAME_RE)


def _clean_text(text: str, *, keep_newlines: bool = False) -> str:
    """Prose for the terminal, such as a description or an error message."""
    return printable(_strip(text, keep_newlines=keep_newlines), DISGUISED_TEXT_RE)


def _error(e: Exception) -> str:
    """An error message, which can quote a path or YAML from a memory file."""
    return _clean_text(str(e), keep_newlines=True)


def _as_str_list(value: object) -> list[str]:
    """Normalize a legacy tags/keywords field to a list of strings.

    Hand-edited records may store a scalar string (``"tags": "git"``).
    Iterating that directly would yield individual characters, silently
    corrupting the migrated entry's keyword recall, so wrap it instead.
    """
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple, set)):
        return [v for v in value if isinstance(v, str)]
    return []


def _store():
    from ..memory import MemoryStore  # fmt: skip

    return MemoryStore.from_workspace()


def _validate_scope(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    if value is None:
        return None
    scopes = [root.scope for root in _store().roots]
    if value not in scopes:
        raise click.BadParameter(
            f"{value!r} is not one of {', '.join(repr(scope) for scope in scopes)}",
            ctx=ctx,
            param=param,
        )
    return value


@click.group("memory")
def memory():
    """Cross-harness memory store: CC-compatible entries, layered roots."""


@memory.command("roots")
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def memory_roots(as_json: bool):
    """Show the resolved memory roots, nearest layer first."""
    store = _store()
    if as_json:
        click.echo(
            json.dumps(
                [
                    {"scope": r.scope, "path": str(r.path), "exists": r.exists}
                    for r in store.roots
                ],
                indent=2,
            )
        )
        return
    for r in store.roots:
        marker = "" if r.exists else "  (missing)"
        click.echo(f"{r.scope:8s} {r.path}{marker}")


@memory.command("list")
@click.option("--type", "type_", help="Only entries of this type.")
@click.option(
    "--scope",
    callback=_validate_scope,
    help="Only entries from this root (project, cc, agent, user, explicit).",
)
@click.option(
    "--status",
    type=click.Choice(STATUSES),
    help="Only entries with this status (living, superseded, historical).",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def memory_list(
    type_: str | None, scope: str | None, status: str | None, as_json: bool
):
    """List entries across all roots (nearest root wins on name collision)."""
    store = _store()
    entries = store.entries(type=type_, status=status, scope=scope)
    if as_json:
        click.echo(json.dumps([e.to_dict() for e in entries], indent=2, default=str))
    else:
        for e in entries:
            note = "" if e.is_living else f" ({e.status})"
            if e.superseded_by:
                note = f" (superseded by {_clean(e.superseded_by)})"
            click.echo(
                f"{_clean(e.type):10s} {_clean(e.name)}{note}  — {_clean_text(e.description)}"
            )
        if not entries:
            click.echo("No memories found.", err=True)
    if store.errors:
        click.echo(
            f"({len(store.errors)} file(s) skipped: not memory entries)", err=True
        )


@memory.command("search")
@click.argument("pattern")
@click.option("--type", "type_", help="Only entries of this type.")
@click.option(
    "--scope",
    callback=_validate_scope,
    help="Only entries from this root (project, cc, agent, user, explicit).",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def memory_search(pattern: str, type_: str | None, scope: str | None, as_json: bool):
    """Search entries by text pattern (name, description, or body).

    PATTERN is matched case-insensitively as a substring against each
    entry's name, description, and body.  Only living entries are searched;
    use ``list --status superseded`` for archived entries.

    Example:

    \\b
        gptme-util memory search "review"
        gptme-util memory search "deploy" --type project --json
    """
    store = _store()
    entries = store.entries(type=type_, scope=scope)
    # Living entries only (mirrors recall behaviour)
    entries = [e for e in entries if e.status not in ("superseded", "historical")]

    pat = re.compile(re.escape(pattern), re.IGNORECASE)
    matched = [
        e
        for e in entries
        if pat.search(e.name)
        or pat.search(e.description)
        or (e.body and pat.search(e.body))
    ]

    if as_json:
        click.echo(json.dumps([e.to_dict() for e in matched], indent=2, default=str))
    else:
        for e in matched:
            click.echo(
                f"{_clean(e.type):10s} {_clean(e.name)}  — {_clean_text(e.description)}"
            )
        if not matched:
            click.echo("No matching memories.", err=True)
    if store.errors:
        click.echo(
            f"({len(store.errors)} file(s) skipped: not memory entries)", err=True
        )


@memory.command("show")
@click.argument("name")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Output as JSON (frontmatter fields + body).",
)
def memory_show(name: str, as_json: bool):
    """Print one entry by name."""
    entry = _store().get(name)
    if entry is None:
        click.echo(f"Error: no memory entry named {name!r}", err=True)
        sys.exit(1)
    if as_json:
        click.echo(
            json.dumps({**entry.to_dict(), "body": entry.body}, indent=2, default=str)
        )
    else:
        click.echo(_clean(entry.to_markdown(), keep_newlines=True), nl=False)


@memory.command("save")
@click.argument("name")
@click.argument("description")
@click.option(
    "--type",
    "type_",
    default=None,
    help="Entry type (preserve existing; new entries default to general).",
)
@click.option(
    "--scope", help="Root to write to (default: project when present, else cc)."
)
@click.option("--title", help="Index link text (defaults to the name).")
@click.option(
    "--metadata", help="JSON object merged into entry metadata (e.g. provenance)."
)
@click.option(
    "--keyword",
    "keywords",
    multiple=True,
    help="Trigger phrase (repeatable); replaces keywords when supplied, otherwise preserves them.",
)
@click.option(
    "--body-file",
    type=click.Path(exists=True, dir_okay=False),
    help="Read the body from this file instead of stdin.",
)
@click.option("--json", "as_json", is_flag=True, help="Print the saved entry as JSON.")
def memory_save(
    name: str,
    description: str,
    type_: str | None,
    scope: str | None,
    title: str | None,
    metadata: str | None,
    keywords: tuple[str, ...],
    body_file: str | None,
    as_json: bool,
):
    """Save an entry. The body is read from --body-file or from stdin when piped.

    Updating an entry without supplying a body keeps its existing body.

    Example:

    \b
        gptme-util memory save prefer-short-answers \\
          "User prefers short, direct answers." --type feedback < body.md
    """
    parsed_metadata = None
    if metadata is not None:
        try:
            parsed_metadata = json.loads(metadata)
        except ValueError as exc:
            raise click.BadParameter(
                "must be a JSON object", param_hint="--metadata"
            ) from exc
        if not isinstance(parsed_metadata, dict):
            raise click.BadParameter("must be a JSON object", param_hint="--metadata")
        if "type" in parsed_metadata:
            raise click.BadParameter(
                "type is reserved; use --type", param_hint="--metadata"
            )
    # None means "no body supplied": an update keeps the existing one.
    from ..memory.schema import MemoryParseError, parse_entry  # fmt: skip

    store = _store()
    try:
        body = None
        if body_file:
            with open(body_file, encoding="utf-8") as f:
                body = f.read()
        elif not sys.stdin.isatty():
            body = sys.stdin.read()
            if not body.strip():
                body = None
        path = store.save(
            name,
            description,
            body,
            type=type_,
            scope=scope,
            title=title,
            metadata=parsed_metadata,
            keywords=list(keywords) if keywords else None,
        )
    except (KeyError, OSError, ValueError, MemoryParseError) as e:
        click.echo(f"Error: {_error(e)}", err=True)
        sys.exit(1)
    if as_json:
        entry = parse_entry(path, scope=store.root(scope).scope)
        click.echo(json.dumps(entry.to_dict(), indent=2, default=str))
    else:
        click.echo(f"Saved memory to {path}")


def _read_recall_prompt(prompt: str | None) -> str:
    return _read_recall_payload(prompt)[0]


def _read_recall_payload(prompt: str | None) -> tuple[str, str | None, bool]:
    """Return ``(text, session_id, raw_stdin)``.

    Only a JSON hook payload carries a session. ``raw_stdin`` is true when
    ``--prompt -`` read stdin that is not a JSON hook payload.
    """
    if prompt == "-":
        raw = sys.stdin.read()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return raw, None, True
        if isinstance(payload, dict):
            value = payload.get("prompt")
            session = payload.get("session_id")
            return (
                value if isinstance(value, str) else "",
                session if isinstance(session, str) and session else None,
                False,
            )
        return "", None, True
    if prompt is not None:
        return prompt, None, False
    if not sys.stdin.isatty():
        return sys.stdin.read(), None, False
    raise click.UsageError("provide QUERY or --prompt - to read stdin")


def _string_values(root: object) -> list[str]:
    """Collect strings from nested dict/list trees without recursion.

    PreToolUse ``tool_input`` can be arbitrarily nested. A recursive walk
    raises ``RecursionError`` near Python's default limit (~1000); this
    iterative stack stays bounded by heap instead.
    """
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
) -> tuple[str, str, str | None, bool]:
    """Accept plain text or the relevant fields of a Claude Code hook payload.

    Returns ``(text, event, session_id, raw_stdin)``; ``session_id`` comes from
    the hook envelope and is only used for opt-in dedup, never for matching.
    ``raw_stdin`` is true when stdin was read but is not a JSON hook payload.
    """
    event = "PreToolUse" if pre_tool else "UserPromptSubmit"
    if prompt != "-":
        return _read_recall_prompt(prompt), event, None, False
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

        # All string values under tool_input describe the pending action,
        # including nested keys that reuse envelope names (cwd, session_id,
        # transcript_path). Outer envelope fields never participate because
        # traversal starts at tool_input, not the payload root.
        return "\n".join(_string_values(tool_input)), event, session_id, False
    if event == "UserPromptSubmit":
        value = payload.get("prompt")
        return (value if isinstance(value, str) else ""), event, session_id, False
    return "", event, session_id, False


@memory.command("match")
@click.argument("query", required=False)
@click.option("--prompt", help="Text, or '-' for a hook payload/plain text on stdin.")
@click.option(
    "--pre-tool", is_flag=True, help="Use PreToolUse output for plain text input."
)
@click.option("-k", "--limit", type=click.IntRange(min=1), default=5, show_default=True)
@click.option(
    "--format",
    "format_",
    type=click.Choice(["text", "json", "hook-json"]),
    default="text",
    show_default=True,
)
@click.option(
    "--body-chars", type=click.IntRange(min=1), default=1200, show_default=True
)
@click.option(
    "--dedup-session",
    is_flag=True,
    help="Deliver each entry once per session (session_id from the hook payload, "
    "or --session-id). Recommended for PreToolUse hooks.",
)
@click.option(
    "--session-id", help="Session key for --dedup-session without a hook payload."
)
@click.option(
    "--lessons",
    "with_lessons",
    is_flag=True,
    help="Also match lessons from gptme's lesson dirs (user, workspace, config).",
)
@click.option(
    "--lesson-dir",
    "lesson_dirs",
    multiple=True,
    # Checked in memory_match: Click's own check exits 2 even for a hook.
    type=click.Path(path_type=Path),
    help="Also match lessons under this directory (repeatable).",
)
def memory_match(
    query: str | None,
    prompt: str | None,
    pre_tool: bool,
    limit: int,
    format_: str,
    body_chars: int,
    dedup_session: bool,
    session_id: str | None,
    with_lessons: bool,
    lesson_dirs: tuple[Path, ...],
) -> None:
    """Inject living memories whose keywords match this turn's prompt or tool call.

    Use this instead of recall when a specific phrase should surface a rule
    before you act. Names and body similarity never trigger. The CLI stores no
    session dedup unless ``--dedup-session`` is given; wrappers may still
    apply their own injection budget. Hook input supports UserPromptSubmit and
    PreToolUse.

    ``--lessons`` / ``--lesson-dir`` add lessons to the candidates, so a rule
    kept as a lesson reaches harnesses that only run this command. Lessons
    trigger on their ``keywords`` and ``patterns`` only.
    """
    from ..memory.match import (
        filter_unseen,
        lesson_candidates,
        match_memories,
        render_matches,
    )

    if query is not None and prompt is not None:
        raise click.UsageError("use either QUERY or --prompt, not both")
    source = prompt if prompt is not None else query
    text, event, payload_session, raw_stdin = _read_match_prompt(source, pre_tool)
    session_key = session_id or payload_session
    if dedup_session and not session_key:
        # A positional "-" reads the hook payload from stdin too, and exit 2
        # would block a Claude Code PreToolUse hook.
        # Explicit hook output stays fail-open even on empty/malformed input;
        # ordinary raw stdin still gets the same error as --prompt TEXT.
        if source != "-" or (raw_stdin and format_ != "hook-json"):
            raise click.UsageError(
                "--dedup-session requires --session-id "
                "(or a hook payload with session_id via --prompt -)"
            )
        click.echo(
            "Warning: --dedup-session has no effect without --session-id "
            "or a hook payload session_id",
            err=True,
        )
    valid_lesson_dirs = []
    for lesson_dir in lesson_dirs:
        if os.path.isdir(lesson_dir.expanduser()):
            valid_lesson_dirs.append(lesson_dir)
            continue
        message = f"--lesson-dir {str(lesson_dir)!r} is not an existing directory"
        # Same rule as above: a typo fails by hand, but never blocks a hook.
        if source != "-":
            raise click.UsageError(message)
        click.echo(f"Warning: {message}", err=True)
    lessons = (
        lesson_candidates(valid_lesson_dirs, include_default=with_lessons)
        if text.strip() and (with_lessons or lesson_dirs)
        else None
    )
    if dedup_session and session_key:
        # Filter the full match set before the -k cap so already-delivered
        # entries never crowd out unseen ones.
        hits = filter_unseen(
            match_memories(_store(), text, limit=None, lessons=lessons),
            session_key,
            limit=limit,
        )
    else:
        hits = match_memories(_store(), text, limit=limit, lessons=lessons)
    if format_ == "json":
        click.echo(
            json.dumps({"hits": [hit.to_dict() for hit in hits]}, indent=2, default=str)
        )
        return
    rendered = _clean(render_matches(hits, body_chars=body_chars), keep_newlines=True)
    if format_ == "hook-json":
        click.echo(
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
        click.echo(rendered)


@memory.command("recall")
@click.argument("query", required=False)
@click.option(
    "--prompt",
    help="Prompt text, or '-' to read a Claude Code hook payload/plain text from stdin.",
)
@click.option(
    "-k",
    "--limit",
    type=click.IntRange(min=1),
    default=3,
    show_default=True,
    help="Maximum number of entries to return.",
)
@click.option(
    "--backend",
    type=click.Choice(["auto", "tfidf", "overlap"]),
    default="auto",
    show_default=True,
    help="Retrieval backend; auto falls back to token overlap.",
)
@click.option(
    "--format",
    "format_",
    type=click.Choice(["text", "json", "hook-json"]),
    default="text",
    show_default=True,
    help="Output format. hook-json is a Claude Code UserPromptSubmit response.",
)
@click.option(
    "--body-chars",
    type=click.IntRange(min=1),
    default=1200,
    show_default=True,
    help="Maximum characters of description and body to inject per text result.",
)
@click.option(
    "--dedup-session",
    is_flag=True,
    help="Deliver each entry once per session (session_id from the hook payload, "
    "or --session-id). Shares delivery state with `memory match`.",
)
@click.option(
    "--session-id", help="Session key for --dedup-session without a hook payload."
)
def memory_recall(
    query: str | None,
    prompt: str | None,
    limit: int,
    backend: Literal["auto", "tfidf", "overlap"],
    format_: str,
    body_chars: int,
    dedup_session: bool,
    session_id: str | None,
):
    """Recall relevant entries from every layered memory root.

    A UserPromptSubmit hook fires on every turn, so without ``--dedup-session``
    the same entries are re-injected whenever the prompt still matches them.
    """
    from ..memory import RecallBackendUnavailable, recall, render_recall
    from ..memory.match import filter_unseen

    if query is not None and prompt is not None:
        raise click.UsageError("use either QUERY or --prompt, not both")
    source = prompt if prompt is not None else query
    # A typed QUERY is a question. --prompt and "-" are what hooks use, for
    # every prompt of a session.
    asked = query is not None and query != "-"
    prompt_text, payload_session, raw_stdin = _read_recall_payload(source)
    session_key = session_id or payload_session
    if dedup_session and not session_key:
        # Never fail a hook: --format hook-json is always fail-open (exit 2
        # from UserPromptSubmit blocks the user's prompt), as is a JSON hook
        # payload without session_id in any format. Only a hand-typed call
        # outside hook-json is a usage error.
        if format_ != "hook-json" and (source != "-" or raw_stdin):
            raise click.UsageError(
                "--dedup-session requires --session-id "
                "(or a hook payload with session_id via --prompt -)"
            )
        click.echo(
            "Warning: --dedup-session has no effect without a hook payload session_id",
            err=True,
        )
    store = _store()
    dedup = dedup_session and bool(session_key)
    # Rank every living entry before filtering, so already-delivered entries
    # never crowd unseen ones out of the -k cap.
    pool = max(limit, len(store.entries(status="living"))) if dedup else limit
    try:
        result = recall(
            store,
            prompt_text,
            limit=pool,
            backend=backend,
            single_term=asked,
        )
    except (RecallBackendUnavailable, ValueError) as e:
        raise click.ClickException(_error(e)) from e
    if dedup and session_key:
        result = replace(
            result, hits=filter_unseen(result.hits, session_key, limit=limit)
        )

    if format_ == "json":
        click.echo(json.dumps(result.to_dict(), indent=2, default=str))
        return

    rendered = _clean(render_recall(result, body_chars=body_chars), keep_newlines=True)
    if format_ == "hook-json":
        click.echo(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "UserPromptSubmit",
                        "additionalContext": rendered,
                    }
                }
            )
        )
        return
    if rendered:
        click.echo(rendered)
    elif asked:
        click.echo("No matching memories.", err=True)


@memory.command("supersede")
@click.argument("old_name")
@click.argument("new_name")
@click.option("--scope", help="Root containing both entries (default: write root).")
def memory_supersede(old_name: str, new_name: str, scope: str | None):
    """Mark OLD_NAME superseded by NEW_NAME and link both entries."""
    from ..memory.schema import MemoryParseError  # fmt: skip

    try:
        old, new = _store().supersede(old_name, new_name, scope=scope)
    except (KeyError, OSError, ValueError, MemoryParseError) as e:
        raise click.ClickException(_error(e)) from e
    click.echo(f"Superseded {_clean(old.name)} -> {_clean(new.name)}")


@memory.command("delete")
@click.argument("name")
@click.option("--scope", help="Root containing the entry (default: search all).")
@click.option("-y", "--yes", is_flag=True, help="Delete without asking.")
def memory_delete(name: str, scope: str | None, yes: bool):
    """Forget an entry: delete its file and its line in the index.

    Use ``supersede`` instead when a new entry replaces it and the old one
    should stay readable.
    """
    from ..memory.schema import MemoryParseError  # fmt: skip

    store = _store()
    try:
        entry = store.find_exact(name, scope=scope)
        click.echo(f"{_clean(entry.name)}  — {_clean(entry.description)}")
        # A file name from a repository is untrusted text too.
        path = _clean(str(entry.path))
        if not yes:
            click.confirm(f"Delete {path}?", abort=True)
        store.delete(entry)
    except KeyError as e:
        raise click.ClickException(str(e.args[0])) from e
    except (OSError, ValueError, MemoryParseError) as e:
        raise click.ClickException(_clean(str(e))) from e
    click.echo(f"Deleted {path}")


@memory.command("audit")
@click.option("--scope", help="Root to audit (default: write root).")
@click.option("--quiet", is_flag=True, help="Print nothing when the audit passes.")
def memory_audit(scope: str | None, quiet: bool):
    """Check strict YAML parsing and supersession links."""
    try:
        issues = _store().audit(scope=scope)
    except KeyError as e:
        raise click.ClickException(_error(e)) from e
    for issue in issues:
        detail = _clean_text(issue.detail, keep_newlines=True)
        click.echo(f"{issue.code}: {_clean(issue.entry)}: {detail}")
    if issues:
        raise click.exceptions.Exit(1)
    if not quiet:
        click.echo("Memory audit passed")


@memory.command("migrate-knowledge-jsonl")
@click.argument(
    "jsonl_path",
    required=False,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--scope", help="Root to write migrated entries to (default: write root)."
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be migrated without writing anything.",
)
@click.option(
    "--skip-existing/--no-skip-existing",
    default=True,
    show_default=True,
    help="Skip source identities already migrated into the destination root.",
)
def memory_migrate_knowledge_jsonl(
    jsonl_path: str | None,
    scope: str | None,
    dry_run: bool,
    skip_existing: bool,
):
    """Migrate a knowledge JSONL store to memory markdown entries.

    JSONL_PATH defaults to ``~/.local/share/gptme/knowledge/entries.jsonl``.

    Each knowledge entry becomes a ``general`` memory entry: the name is
    slugified from the primary text, the body records both fields under
    type-aware section headings (entry_type is preserved in provenance),
    and existing tags and keywords are preserved as memory keywords.

    Names are allocated within the physical destination root. Full source IDs
    match existing migration provenance; colliding names get checked suffixes.
    Missing IDs use canonical record content, so identical anonymous records are
    one identity. Old anonymous migrations without identity provenance may get
    a new copy on their first rerun; unrelated existing files are never adopted
    by name alone. --no-skip-existing updates only the matching source identity.

    The original JSONL is left untouched; delete it once you are satisfied
    with the migrated entries.

    Example:

    \\b
        gptme-util memory migrate-knowledge-jsonl --dry-run
        gptme-util memory migrate-knowledge-jsonl --scope user
    """
    import hashlib
    import json as _json
    from pathlib import Path as _Path
    from textwrap import shorten as _shorten

    from ..dirs import get_data_dir  # fmt: skip
    from ..knowledge import _ENTRY_TYPE_LABELS  # fmt: skip
    from ..memory.schema import (  # fmt: skip
        MemoryParseError,
        is_index_file,
        parse_entry,
        slugify,
    )

    if jsonl_path is None:
        source = get_data_dir() / "knowledge" / "entries.jsonl"
    else:
        source = _Path(jsonl_path)

    if not source.exists():
        click.echo(f"No knowledge store at {source} — nothing to migrate.", err=True)
        sys.exit(0)

    raw_lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
    entries = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = _json.loads(line)
        except _json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("problem"), str):
            entries.append(obj)

    if not entries:
        click.echo(f"No valid entries found in {source}.")
        sys.exit(0)

    store = _store()
    # Reads must use the same physical root as save, not the layered read union
    # (even multiple explicit roots can have the same scope).
    try:
        target = type(store)([store.root(scope)])
    except KeyError as e:
        raise click.ClickException(_error(e)) from e
    # Retrieval deduplicates frontmatter names, even within a single root. Only
    # physical filenames can establish which destinations are already occupied.
    root = target.root(scope)
    existing = set()
    identities: dict[str, str] = {}
    for path in sorted(root.path.glob("*.md")):
        existing.add(path.stem)
        if is_index_file(path):
            continue
        try:
            entry = parse_entry(path, scope=root.scope)
        except (MemoryParseError, OSError, UnicodeDecodeError):
            continue  # Unparseable files remain occupied, never overwrite them.
        previous_provenance = entry.metadata.get("provenance", {})
        if not isinstance(previous_provenance, dict):
            continue
        if previous_provenance.get("source") == "knowledge-jsonl":
            identity = previous_provenance.get("migration_identity")
            if not identity and previous_provenance.get("original_id"):
                identity = "id:" + str(previous_provenance["original_id"])
            if isinstance(identity, str) and identity:
                identities.setdefault(identity, path.stem)
    claimed = set(existing)
    migrated = skipped = errors = 0

    for obj in entries:
        problem: str = obj["problem"]
        resolution: str = obj.get("resolution", "")
        raw_type = obj.get("entry_type")
        # Malformed/hand-edited records may carry a non-string entry_type
        # (e.g. a list); fall back to the default instead of aborting.
        entry_type: str = (
            raw_type if isinstance(raw_type, str) and raw_type else "problem_resolution"
        )
        tags = _as_str_list(obj.get("tags"))
        keywords = _as_str_list(obj.get("keywords"))
        original_id: str = obj.get("id", "")
        created_at: str = obj.get("created_at", "")

        # Combine tags and keywords, deduplicate
        all_keywords = list(dict.fromkeys(tags + keywords))

        # Missing IDs use canonical record content; identical anonymous records
        # are one identity. Preserve IDs in provenance, never truncate them for
        # identity comparisons. Reuse published names across reordered reruns.
        identity = (
            "id:" + str(original_id)
            if original_id
            else "content:"
            + hashlib.sha256(
                _json.dumps(obj, sort_keys=True, ensure_ascii=True).encode()
            ).hexdigest()
        )
        name = identities.get(identity)
        if name is None:
            base = slugify(problem[:80])
            if base.startswith("memory"):
                base = "knowledge-" + base
            name = base
            suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
            attempt = 0
            while name in claimed:
                attempt += 1
                name = f"{base}-{suffix}" + (f"-{attempt}" if attempt > 1 else "")
            claimed.add(name)
            identities[identity] = name

        description = _shorten(problem, width=120, placeholder="…")

        # Type-aware section headings; typed entries keep their original
        # type in provenance so the semantic type stays recoverable.
        primary_label, secondary_label = _ENTRY_TYPE_LABELS.get(
            entry_type, ("Problem", "Resolution")
        )
        body = (
            f"## {primary_label}\n\n{problem}\n\n## {secondary_label}\n\n{resolution}\n"
        )

        provenance: dict = {"source": "knowledge-jsonl", "migration_identity": identity}
        if entry_type != "problem_resolution":
            provenance["original_entry_type"] = entry_type
        if original_id:
            provenance["original_id"] = original_id
        if created_at:
            provenance["migrated_from_created_at"] = created_at

        if skip_existing and name in existing:
            if dry_run:
                click.echo(f"  would skip (exists): {name!r}", err=True)
            else:
                click.echo(f"  skip (exists): {name!r}", err=True)
            skipped += 1
            continue

        # save() normalizes names again. Never redirect a recovered filename
        # onto a different physical entry during --no-skip-existing updates.
        if slugify(name) != name:
            click.echo(
                f"  error ({name!r}): noncanonical destination filename", err=True
            )
            errors += 1
            continue

        if dry_run:
            click.echo(f"  would migrate: {name!r} ({len(all_keywords)} keyword(s))")
            existing.add(name)
            migrated += 1
            continue

        try:
            target.save(
                name,
                description,
                body,
                type="general",
                scope=scope,
                keywords=all_keywords or None,
                metadata={"provenance": provenance},
            )
            existing.add(name)
            click.echo(f"  migrated: {name!r}")
            migrated += 1
        except (KeyError, OSError, ValueError, MemoryParseError) as e:
            click.echo(f"  error ({name!r}): {_error(e)}", err=True)
            errors += 1

    action = "would migrate" if dry_run else "migrated"
    click.echo(
        f"\n{action} {migrated}, skipped {skipped}, errors {errors} (source: {source})"
    )
    if errors:
        sys.exit(1)


@memory.command("index")
@click.option("--scope", help="Root whose index to generate (default: the write root).")
@click.option("--write", is_flag=True, help="Write MEMORY.md instead of printing it.")
@click.option(
    "--check",
    is_flag=True,
    help="Exit 1 when MEMORY.md differs from the regenerated index.",
)
@click.option(
    "--budget",
    type=click.IntRange(min=1),
    help="Cap the index at this many bytes.",
)
def memory_index(scope: str | None, write: bool, check: bool, budget: int | None):
    """Generate the always-on index (living entries grouped by type).

    Prints to stdout by default so a hand-curated MEMORY.md is never
    overwritten by accident; pass --write to replace it, --check to verify.
    """
    from ..memory.schema import MemoryParseError  # fmt: skip

    store = _store()
    try:
        if check:
            ok = store.check_index(scope, budget=budget)
            path = store.index_path(scope)
            if not ok:
                state = "DRIFT"
            elif path.exists():
                state = "up to date"
            else:
                state = "no memories yet"
            click.echo(f"{path}: {state}")
            sys.exit(0 if ok else 1)
        if write:
            path = store.write_index(scope, budget=budget)
            click.echo(f"Wrote {path}")
            return
        click.echo(
            _clean(
                store.render_root_index(scope, budget=budget),
                keep_newlines=True,
            ),
            nl=False,
        )
    except (KeyError, OSError, ValueError, MemoryParseError) as e:
        click.echo(f"Error: {_error(e)}", err=True)
        sys.exit(1)


@memory.command("export")
@click.option(
    "--view",
    type=click.Choice(["cc", "codex"]),
    default="cc",
    show_default=True,
    help=(
        "Output format: "
        "'cc' = MEMORY.md index (for CC always-on auto-load or context injection); "
        "'codex' = AGENTS.md memory-section snippet."
    ),
)
@click.option(
    "--scope", help="Root to export from (default: write root for cc, all for codex)."
)
@click.option(
    "--budget",
    type=click.IntRange(min=1),
    help="Byte cap for the export (same as 'index --budget'); applies to both views.",
)
def memory_export(view: Literal["cc", "codex"], scope: str | None, budget: int | None):
    """Export memory entries in a harness-specific format.

    cc:    MEMORY.md index — identical to ``index`` output; pipe into the file
           that Claude Code auto-loads, or inject into a CC hook payload.

    codex: AGENTS.md snippet — a ``## Memory`` section listing living entries
           with recall instructions, ready to paste into an AGENTS.md file for
           workspaces that need a memory bootstrap.

    Example:

    \\b
        gptme-util memory export --view cc > path/to/MEMORY.md
        gptme-util memory export --view codex >> AGENTS.md
    """
    from ..memory.schema import MemoryParseError  # fmt: skip

    store = _store()

    if view == "cc":
        try:
            text = store.render_root_index(scope, budget=budget)
            click.echo(_clean(text, keep_newlines=True), nl=False)
        except (KeyError, OSError, ValueError, MemoryParseError) as e:
            click.echo(f"Error: {_error(e)}", err=True)
            sys.exit(1)

    else:  # view == "codex"
        entries = store.entries(scope=scope)
        living = [e for e in entries if e.status not in ("superseded", "historical")]
        if not living:
            click.echo("(no living memory entries — nothing to export)", err=True)
            return

        header = [
            "## Memory\n",
            "\n",
            "Run recall at session start to surface relevant entries:\n",
            "\n",
            "```bash\n",
            'gptme-util memory recall "<one-line task description>" -k 5\n',
            "```\n",
            "\n",
            "Current entries:\n",
            "\n",
        ]
        footer = [
            "\n",
            "Save a memory with:\n",
            "\n",
            "```bash\n",
            "gptme-util memory save <slug> \"<description>\" --type <type> <<'EOF'\n",
            "<body>\n",
            "EOF\n",
            "```\n",
        ]

        def build(n_entries: int) -> str:
            lines = list(header)
            for entry in living[:n_entries]:
                type_tag = f"[{_strip(entry.type)}] " if entry.type else ""
                lines.append(
                    f"- **{_strip(entry.name)}** — {type_tag}{_strip(entry.description)}\n"
                )
            omitted = len(living) - n_entries
            if omitted:
                lines.append(
                    f"- … {omitted} more entries omitted (budget {budget} bytes)\n"
                )
            lines += footer
            return "".join(lines)

        if budget is None:
            text = build(len(living))
        else:
            n = len(living)
            text = build(n)
            while len(text.encode()) > budget and n > 0:
                n -= 1
                text = build(n)
            if len(text.encode()) > budget:
                click.echo(
                    f"Error: budget {budget} is too small for the codex export header",
                    err=True,
                )
                sys.exit(1)
        click.echo(text, nl=False)
