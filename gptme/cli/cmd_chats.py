"""CLI commands for chat/conversation management.

Heavy imports (LogManager, the tools package) are deferred into the commands that
need them so that `gptme-util chats --help` stays cheap; see
tests/test_util_subcommand_help_imports.py.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import click

from ..dirs import get_logs_dir
from ..util.conversation_ids import is_valid_conversation_lookup

if TYPE_CHECKING:
    from ..logmanager.conversations import ConversationMeta
    from ..tools.base import ToolSpec


# Module-level wrappers (not direct imports) keep these names patchable in tests
# while deferring the `gptme.tools` package until a command actually runs.
def get_tools() -> list[ToolSpec]:
    from ..tools import get_tools as _get_tools

    return _get_tools()


def find_empty_conversations(
    max_messages: int = 1, include_test: bool = False
) -> list[dict]:
    from ..tools.chats import find_empty_conversations as _find

    return _find(max_messages=max_messages, include_test=include_test)


def _is_valid_id(id: str) -> bool:
    """Return True if id can name an existing conversation directory.

    Uses the lookup rule, not the naming rule: chats named ``draft..notes`` or
    with a joined emoji exist on disk (the TUI creates ``--name`` directories
    as given) and must stay readable. Rejects IDs too long for the filesystem
    (Linux NAME_MAX is 255 UTF-8 bytes per path component), which would raise
    ``OSError: [Errno 36] File name too long`` inside ``Path.exists()``, and
    anything that is not a single path component.
    """
    return is_valid_conversation_lookup(id)


def _ensure_tools():
    """Lazily initialize tools only when needed."""
    if not get_tools():
        from ..tools import init_tools

        # Saved chats need no MCP server, and starting them can take seconds.
        init_tools(include_mcp=False)


def _conv_to_dict(conv: ConversationMeta) -> dict:
    """Serialize a ConversationMeta to a JSON-friendly dict."""
    return {
        "id": conv.id,
        "name": conv.name,
        "path": conv.path,
        "created": datetime.fromtimestamp(conv.created, tz=timezone.utc).isoformat(),
        "modified": datetime.fromtimestamp(conv.modified, tz=timezone.utc).isoformat(),
        "messages": conv.messages,
        "branches": conv.branches,
        "workspace": conv.workspace,
        "agent_name": conv.agent_name,
        "model": conv.model,
        "total_cost": round(conv.total_cost, 4),
        "total_input_tokens": conv.total_input_tokens,
        "total_output_tokens": conv.total_output_tokens,
    }


def _format_size(size_bytes: int) -> str:
    """Format bytes as human-readable size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"


def _init_summary_model() -> None:
    """Set up the provider in use, whose summary model writes the summaries."""
    from ..init import init  # fmt: skip

    try:
        init(None, interactive=False, tool_allowlist=[], tool_format="markdown")
    # KeyError: the model's key is missing. ValueError: no provider, or a mistyped model.
    except (ValueError, KeyError) as e:
        raise click.ClickException(str(e.args[0] if e.args else e)) from e


def _warn_no_json_summary() -> None:
    click.echo(
        "Warning: --summarize is not supported with --json; "
        "no summaries will be included.",
        err=True,
    )


@click.group()
def chats():
    """Commands for managing chat logs and queued follow-ups."""


@chats.command("list")
@click.option(
    "-n",
    "--limit",
    default=20,
    type=click.IntRange(min=1),
    help="Maximum number of chats to show.",
)
@click.option(
    "--summarize", is_flag=True, help="Generate LLM-based summaries for chats"
)
@click.option("--json", "output_json", is_flag=True, help="Output as JSON.")
@click.option(
    "--metadata", is_flag=True, help="Show full metadata (ID, model, cost, tokens)."
)
def chats_list(limit: int, summarize: bool, output_json: bool, metadata: bool):
    """List conversation logs."""
    _ensure_tools()

    if output_json:
        if summarize:
            _warn_no_json_summary()
        from ..logmanager import list_conversations  # fmt: skip

        conversations = list_conversations(limit)
        click.echo(json.dumps([_conv_to_dict(c) for c in conversations], indent=2))
        return

    if summarize:
        _init_summary_model()
    from ..tools.chats import list_chats

    list_chats(max_results=limit, metadata=metadata, include_summary=summarize)


@chats.command("search")
@click.argument("query")
@click.option(
    "-n",
    "--limit",
    default=20,
    type=click.IntRange(min=1),
    help="Maximum number of chats to show.",
)
@click.option(
    "--summarize", is_flag=True, help="Generate LLM-based summaries for chats"
)
@click.option("--json", "output_json", is_flag=True, help="Output as JSON.")
@click.option(
    "-c", "--context", default=1, help="Lines of context to show around each match."
)
@click.option(
    "-m",
    "--matches",
    type=click.IntRange(min=0),
    help="Maximum matches to show per conversation (defaults: 1 for text, 3 for JSON).",
)
@click.option(
    "--all-agents",
    is_flag=True,
    help="Also search Cursor and Codex CLI sessions (reads ~/.cursor/ and ~/.codex/).",
)
def chats_search(
    query: str,
    limit: int,
    summarize: bool,
    output_json: bool,
    context: int,
    matches: int | None,
    all_agents: bool,
):
    """Search conversation logs for a phrase, or else for all of its words.

    With --json, only the exact phrase counts.

    JSON snippets center on the first literal case-insensitive match. The
    normal 200-character budget expands for longer queries or when surrounding
    Unicode context is needed to preserve the match's lowercase form.
    """
    if not query.strip():
        raise click.UsageError("search query cannot be empty")
    _ensure_tools()

    if output_json:
        snippet_limit = 3 if matches is None else matches
        if summarize:
            _warn_no_json_summary()
        if all_agents:
            click.echo(
                "Warning: --all-agents is not supported with --json; "
                "only gptme native sessions will be included.",
                err=True,
            )
        from ..logmanager import get_user_conversations  # fmt: skip
        from ..tools.chats import (  # fmt: skip
            _get_matching_messages,
            _load_log,
            _matching_excerpt,
        )

        results = []
        for conv in get_user_conversations():
            log_path = Path(conv.path)
            log_manager = _load_log(log_path)
            matching = _get_matching_messages(log_manager, query)
            if matching:
                entry = _conv_to_dict(conv)
                entry["matches"] = len(matching)
                entry["snippets"] = [
                    {
                        "index": idx,
                        "message_number": idx + 1,
                        "role": msg.role,
                        "content": _matching_excerpt(msg.content, query, budget=200),
                    }
                    for idx, msg in matching[:snippet_limit]
                ]
                results.append(entry)
                if len(results) >= limit:
                    break

        click.echo(json.dumps(results, indent=2))
        return

    if summarize:
        _init_summary_model()
    from ..tools.chats import search_chats, search_external_chats

    search_chats(
        query,
        max_results=limit,
        context_lines=context,
        max_matches=1 if matches is None else matches,
        include_summary=summarize,
    )
    if all_agents:
        search_external_chats(query, max_results=limit)


# read_chat() arguments and the `chats read` flags that set them. "max_results=1"
# comes before its bare name so the whole phrase is replaced.
_READ_FLAGS = {
    "max_results=1": "--limit 1",
    "max_results": "--limit",
    "full=True": "--full",
    "start_message": "--start",
    "context_messages": "--context",
    "content_offset": "--content-offset",
    "max_chars": "--max-chars",
    "incl_system": "--system",
}


def _spell_read_flags(message: str) -> str:
    """Rewrite a read_chat() argument error in terms of the CLI's own flags."""
    for arg, flag in _READ_FLAGS.items():
        message = message.replace(arg, flag)
    return message


@chats.command("read")
@click.argument("id")
@click.option(
    "-n",
    "--limit",
    default=20,
    type=click.IntRange(min=1),
    help="Maximum number of messages to show.",
)
@click.option("--system", is_flag=True, help="Include system messages.")
@click.option(
    "-c",
    "--context",
    default=0,
    type=click.IntRange(min=0),
    help="Visible context messages before start, included in --limit.",
)
@click.option(
    "--start",
    type=click.IntRange(min=1),
    default=None,
    help="Original-log message number (1-based, including hidden system messages).",
)
@click.option(
    "--full",
    is_flag=True,
    help="Read multiline content, bounded by --max-chars per message.",
)
@click.option(
    "--content-offset",
    default=0,
    type=click.IntRange(min=0),
    help="Character offset; requires --full --limit 1 and no context.",
)
@click.option(
    "--max-chars",
    default=10000,
    type=click.IntRange(min=1, max=100000),
    help="Full-mode character limit per message (default: 10000).",
)
def chats_read(
    id: str,
    limit: int,
    system: bool,
    context: int,
    start: int | None,
    full: bool,
    content_offset: int,
    max_chars: int,
):
    """Read a chat with previews, or bounded full text using --full.

    Search's message numbers and JSON message_number are accepted by --start.
    JSON index remains zero-based for compatibility. System visibility never
    changes message numbers. For truncated full text, continue the same message
    with --full --limit 1 --content-offset N using the reported next offset.
    """
    _ensure_tools()

    from ..tools.chats import print_chat  # fmt: skip

    def continuation(number: int, end: int) -> str:
        args = f"--start {number} --full --limit 1 --content-offset {end}"
        if max_chars != 10000:
            args += f" --max-chars {max_chars}"
        return args + (" --system" if system else "")

    def next_page(number: int) -> str:
        args = f"--start {number}"
        if limit != 20:
            args += f" --limit {limit}"
        if full:
            args += " --full"
            if max_chars != 10000:
                args += f" --max-chars {max_chars}"
        return args + (" --system" if system else "")

    from ..session_adapters import resolve

    try:
        external = resolve(id) is not None  # another harness's session
    except ValueError as exc:
        click.echo(str(exc))
        raise SystemExit(1) from exc
    if not external and (
        not _is_valid_id(id)
        or not (get_logs_dir() / id / "conversation.jsonl").exists()
    ):
        click.echo(f"Conversation '{id}' not found.")
        raise SystemExit(1)

    try:
        print_chat(
            id,
            max_results=limit,
            incl_system=system,
            context_messages=context,
            start_message=start,
            full=full,
            content_offset=content_offset,
            max_chars=max_chars,
            continuation=continuation,
            next_page=next_page,
            whole_text="--full",
        )
    except ValueError as e:
        raise click.UsageError(_spell_read_flags(str(e))) from e
    except TimeoutError as e:  # a hung harness adapter
        raise click.ClickException(str(e)) from e


class _TitleConflict(click.ClickException):
    exit_code = 3


@chats.command("rename")
@click.argument("id")
@click.argument("name", required=False)
@click.option(
    "--if-revision",
    metavar="REVISION",
    help="Change nothing (exit code 3) if the title is no longer at REVISION.",
)
@click.option(
    "--pin/--unpin",
    default=None,
    help="Protect the title from automatic naming (a rename does), or allow it again.",
)
@click.option("--json", "output_json", is_flag=True, help="Output the title as JSON.")
def chats_rename(
    id: str,
    name: str | None,
    if_revision: str | None,
    pin: bool | None,
    output_json: bool,
):
    """Rename a conversation's display name.

    Updates the conversation's display name without moving files.
    The conversation ID remains unchanged. A running TUI shows the new name.

    With --json and no NAME, prints the current title: its name, origin (auto,
    manual or unknown), whether it is pinned, and its revision. Pass that revision
    to --if-revision so that a newer rename is never overwritten.
    """
    from tomlkit.exceptions import TOMLKitError  # fmt: skip

    from ..config.title import TitleConflictError  # fmt: skip
    from ..config.user import InvalidConfigError  # fmt: skip
    from ..logmanager.conversations import (  # fmt: skip
        get_conversation_title,
        update_conversation_title,
    )

    # Display names are single-line: a newline would break `chats list`
    # output, and a blank name would make the chat unidentifiable.
    if name is not None:
        name = " ".join(name.split())
        if not name:
            raise click.UsageError("NAME must not be blank.")
    elif pin is None and not output_json:
        raise click.UsageError("Missing argument 'NAME'.")
    elif pin is None and if_revision is not None:
        raise click.UsageError("--if-revision needs NAME, --pin or --unpin.")

    try:
        if not _is_valid_id(id):
            title = None
        elif name is None and pin is None:
            title = get_conversation_title(id)
        else:
            title = update_conversation_title(
                id,
                name=name,
                pinned=True if pin is None else pin,
                if_revision=if_revision,
            )
    except TitleConflictError as e:
        raise _TitleConflict(f"Did not change '{id}': {e}.") from e
    except InvalidConfigError as e:
        # Subclasses TOMLKitError, but may come from another file (the saved
        # agent's gptme.toml). Its message names the file that failed.
        raise click.ClickException(
            f"Cannot rename '{id}': {e}. Repair that file first."
        ) from e
    except TOMLKitError as e:
        # A hand-edited config.toml that is not valid TOML cannot be updated in
        # place; say so instead of dumping a tomlkit traceback.
        raise click.ClickException(
            f"Cannot rename '{id}': its config.toml is not valid TOML ({e}). "
            "Repair the file first."
        ) from e
    if title is None:
        # stdout is for the JSON
        print(f"Chat '{id}' not found", file=sys.stderr if output_json else None)
        sys.exit(1)
    elif output_json:
        click.echo(json.dumps({"id": id, **title.to_dict()}, indent=2))
    elif name is None:
        print(f"{'Pinned' if title.pinned else 'Unpinned'} the title of '{id}'")
    else:
        print(f"Renamed '{id}' to '{name}'")


@chats.command("peers")
@click.option("--workspace", type=click.Path(file_okay=False))
def chats_peers(workspace: str | None) -> None:
    """Discover running local agents and addressable conversations."""
    from ..peers import list_peers

    click.echo(json.dumps(list_peers(workspace), indent=2))


@chats.command("send")
@click.argument("id")
@click.argument("message", nargs=-1, required=True)
@click.option(
    "--peer",
    is_flag=True,
    help="Send attributed peer input; wake supported idle surfaces.",
)
@click.option("--branch", default="main", show_default=True)
@click.option(
    "--sender", help="Sender conversation ID for peer sends outside a running chat."
)
def chats_send(
    id: str, message: tuple[str, ...], peer: bool, branch: str, sender: str | None
) -> None:
    """Queue a prompt for the next turn of a running conversation.

    Use --peer for attributed agent input and idle wake on supported surfaces.
    """
    content = " ".join(message).strip()
    from ..session_adapters import resolve

    # Another harness's session ("<harness>:<id>") is always a peer send.
    try:
        peer = peer or resolve(id) is not None
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if peer:
        from ..peers import send_peer_message

        try:
            if sender is not None and not _is_valid_id(sender):
                raise ValueError("Invalid sender conversation ID")
            sender_logdir = get_logs_dir() / sender if sender is not None else None
            receipt = send_peer_message(
                id, content, branch=branch, sender_logdir=sender_logdir
            )
        except (ValueError, FileNotFoundError, PermissionError, TimeoutError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(json.dumps(receipt, indent=2))
        return
    if not _is_valid_id(id):
        raise click.ClickException(f"Chat '{id}' not found")
    logdir = get_logs_dir() / id
    if not logdir.exists():
        raise click.ClickException(f"Chat '{id}' not found")
    if not content:
        raise click.UsageError("Queued message must not be empty.")
    from ..prompt_queue import queue_prompt

    queue_prompt(logdir, content, branch=branch)
    click.echo(f"Queued prompt for '{id}'")


@chats.command("export")
@click.argument("id")
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["html", "markdown", "jsonl"]),
    default="markdown",
    help="Export format (default: markdown).",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(allow_dash=True),
    default=None,
    help="Output file path, or - to print the export.",
)
@click.option(
    "--safety-check",
    is_flag=True,
    default=False,
    help="Run local heuristic safety analysis on assistant messages before exporting.",
)
@click.option(
    "--safety-json",
    is_flag=True,
    default=False,
    help="Output safety analysis as JSON (implies --safety-check, skips export).",
)
@click.option(
    "--judge",
    is_flag=True,
    default=False,
    help=(
        "Add advisory LLM-as-Judge annotation to safety check (implies --safety-check)."
        " Uses haiku-4.5 via OpenRouter. Requires OPENROUTER_API_KEY."
        " Advisory-only — never a gate. Post-cutoff arXiv citations may produce"
        " false positives; use live-source verification for recent citations."
    ),
)
def chats_export(
    id: str,
    fmt: str,
    output: str | None,
    safety_check: bool,
    safety_json: bool,
    judge: bool,
):
    """Export a conversation to HTML, Markdown or JSONL.

    Exports the conversation with the given ID to a file.
    JSONL writes one visible message per line (role, ISO timestamp, content),
    without attachments or internal metadata. HTML includes conversation
    text and display assets for offline viewing; attachments are not embedded
    and are shown as omitted rather than linked to the original server.
    Active conversations are exported from the persisted messages loaded for
    this invocation, without taking ownership from the running writer.

    Use --safety-check to run a local heuristic analysis of assistant messages
    for hedging/uncertainty signals and jailbreak bypass indicators before exporting.
    No network calls are made; the check is fully local.

    Use --judge to additionally annotate each segment with an advisory LLM-as-Judge
    score (haiku-4.5 via OpenRouter). This requires OPENROUTER_API_KEY and makes
    network calls. The annotation is advisory-only — it is never used as a gate.

    Examples:

        gptme-util chats export my-conversation

        gptme-util chats export my-conversation -f html -o chat.html

        gptme-util chats export my-conversation -f jsonl

        gptme-util chats export my-conversation -f jsonl -o - | jq .content

        gptme-util chats export my-conversation --safety-check

        gptme-util chats export my-conversation --safety-json

        gptme-util chats export my-conversation --judge
    """
    _ensure_tools()
    from ..util.export import (
        export_chat_to_html,
        export_chat_to_jsonl,
        export_chat_to_markdown,
    )

    # Only the export itself may go to stdout then; the rest goes to stderr.
    to_stdout = output == "-"

    logdir = get_logs_dir() / id
    if not _is_valid_id(id) or not logdir.exists():
        click.echo(f"Chat '{id}' not found", err=to_stdout)
        raise SystemExit(1)

    try:
        from ..logmanager import LogManager

        manager = LogManager.load(logdir, lock=False)
        # Not .log: after a compaction, that is a summary and what came after it.
        log = manager.full_log
    except FileNotFoundError as exc:
        raise click.ClickException(f"Chat '{id}' not found") from exc
    except OSError as exc:
        raise click.ClickException(f"Cannot read chat '{id}': {exc}") from exc

    if safety_check or safety_json or judge:
        import json as _json  # fmt: skip

        from ..util.safety import CALIBRATED_JUDGE_MODEL, check_messages  # fmt: skip

        judge_model = CALIBRATED_JUDGE_MODEL if judge else None
        report = check_messages(log.messages, source=id, judge_model=judge_model)
        if safety_json:
            click.echo(_json.dumps(report.to_dict(), indent=2))
            return
        click.echo(report.to_text(), err=to_stdout)
        click.echo(err=to_stdout)
        if report.flags:
            click.echo(f"⚠  Safety flags: {', '.join(report.flags)}", err=to_stdout)

    ext = "md" if fmt == "markdown" else fmt
    output_path = Path(output) if output else Path(f"{id}.{ext}")

    def export(path: Path) -> None:
        if fmt == "jsonl":
            export_chat_to_jsonl(log, path)
        elif fmt == "html":
            export_chat_to_html(id, log, path)
        else:
            export_chat_to_markdown(id, log, path)

    try:
        if to_stdout:
            # Via a file, so that a failed export prints nothing and the bytes
            # are the same as with a file name.
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp) / "export"
                export(tmp_path)
                data = tmp_path.read_bytes()
            click.echo(data, nl=False)
            return

        # The default JSONL filename can coincide with conversation.jsonl.
        if output_path.exists() and output_path.samefile(manager.logfile):
            raise click.ClickException("Cannot overwrite the source conversation log")
        export(output_path)
    except BrokenPipeError:
        # A reader that stops early, such as head. Click exits quietly.
        raise
    except (OSError, RuntimeError) as exc:
        # RuntimeError: the HTML export could not fetch its display assets.
        raise click.ClickException(f"Export failed: {exc}") from exc

    click.echo(f"Exported conversation to {output_path}")


@chats.command("clean")
@click.option(
    "-n",
    "--max-messages",
    default=1,
    help="Treat conversations with at most N messages as empty (default: 1).",
)
@click.option(
    "--include-test",
    is_flag=True,
    help="Include test/eval conversations in scan.",
)
@click.option(
    "--delete",
    is_flag=True,
    help="Actually delete empty conversations (default is dry-run).",
)
@click.option("--json", "json_output", is_flag=True, help="Output as JSON.")
def chats_clean(max_messages: int, include_test: bool, delete: bool, json_output: bool):
    """Find and remove empty or trivial conversations.

    By default, lists conversations with 0-1 messages (dry-run).
    Use --delete to actually remove them.

    \b
    Examples:
        gptme-util chats clean                  # List empty conversations
        gptme-util chats clean -n 2             # Include conversations with <=2 messages
        gptme-util chats clean --delete         # Delete empty conversations
        gptme-util chats clean --include-test   # Include test/eval conversations
    """
    from ..logmanager.cleanup import delete_empty_conversation
    from ..logmanager.fork import read_workspace_links_once

    _ensure_tools()

    results = find_empty_conversations(
        max_messages=max_messages,
        include_test=include_test,
    )

    if not results:
        if json_output:
            click.echo(
                json.dumps(
                    {
                        "found": 0,
                        "deleted": 0,
                        "freed_bytes": 0,
                        "total_bytes": 0,
                        "conversations": [],
                    }
                )
            )
        else:
            click.echo("No empty conversations found.")
        return

    total_size = sum(r["size_bytes"] for r in results)

    if json_output:
        deleted_count = 0
        freed_bytes = 0
        if delete:
            with read_workspace_links_once():
                for r in results:
                    try:
                        if delete_empty_conversation(
                            r["conversation"].id, max_messages=max_messages
                        ):
                            deleted_count += 1
                            freed_bytes += r["size_bytes"]
                    except OSError as e:
                        click.echo(
                            f"Warning: could not delete {r['conversation'].id}: {e}",
                            err=True,
                        )

        output = {
            "found": len(results),
            "deleted": deleted_count,
            "freed_bytes": freed_bytes,
            "total_bytes": total_size,
            "conversations": [
                {
                    "id": r["conversation"].id,
                    "name": r["conversation"].name,
                    "messages": r["conversation"].messages,
                    "size_bytes": r["size_bytes"],
                }
                for r in results
            ],
        }
        click.echo(json.dumps(output, indent=2))
        return

    click.echo(
        f"Found {len(results)} conversation(s) with <={max_messages} messages "
        f"({_format_size(total_size)} total):\n"
    )

    for r in results:
        conv = r["conversation"]
        size = _format_size(r["size_bytes"])
        click.echo(f"  {conv.id}  {conv.messages} msg  {size}")

    if delete:
        click.echo()
        deleted = 0
        freed_bytes = 0
        with read_workspace_links_once():
            for r in results:
                conv_id = r["conversation"].id
                try:
                    if delete_empty_conversation(conv_id, max_messages=max_messages):
                        deleted += 1
                        freed_bytes += r["size_bytes"]
                except OSError as e:
                    click.echo(f"Warning: could not delete {conv_id}: {e}", err=True)

        click.echo(
            f"Deleted {deleted} conversation(s), freed {_format_size(freed_bytes)}."
        )
    else:
        click.echo("\nDry run. Use --delete to remove these conversations.")


def _slice_at_turn(messages: list, turn: int) -> list:
    """Return messages up to the end of the Nth user turn (1-indexed).

    Turn 0: system/pre-user messages only (no user input included).
    Turn N: through the Nth complete user+assistant exchange.

    If N exceeds the number of turns in the conversation, all messages
    are returned (no truncation).
    """
    if turn < 0:
        raise ValueError(f"Turn must be non-negative, got {turn}")

    if turn == 0:
        result = []
        for msg in messages:
            if msg.role == "user":
                break
            result.append(msg)
        return result

    user_count = 0
    for i, msg in enumerate(messages):
        if msg.role == "user":
            user_count += 1
            if user_count == turn:
                # Include all messages through the rest of this exchange
                # (up to but not including the next user message)
                for j in range(i + 1, len(messages)):
                    if messages[j].role == "user":
                        return list(messages[:j])
                # This was the last user turn — include all remaining
                return list(messages)

    # Requested turn exceeds available turns — include all messages
    return list(messages)


@chats.command("fork")
@click.argument("id")
@click.option(
    "--at-turn",
    "at_turn",
    required=True,
    type=click.IntRange(min=0),
    metavar="N",
    help="Fork at turn N. Turn 0 = system context only; turn N = through Nth user+assistant exchange.",
)
@click.option(
    "--name",
    "fork_name",
    default=None,
    metavar="NAME",
    help="Name for the forked session. Defaults to '<source>-fork-<timestamp>'.",
)
def chats_fork(id: str, at_turn: int, fork_name: str | None):
    """Fork a session at a specific turn into a new session.

    Creates a new session containing only the first N user turns from the
    source session. The source session is never modified.

    Turn 0 keeps only pre-user messages (e.g. system prompt).
    Turn N includes through the Nth complete user+assistant exchange.

    Saved tools, host allowlist and agent profile are retained (including empty
    restrictions). The fork gets its own workspace and default model; agent
    paths, environment, MCP configuration and confirmation overrides are not copied.

    Examples:

    \b
        # Fork at turn 2
        gptme-util chats fork my-session --at-turn 2

    \b
        # Fork at turn 5 with a custom name
        gptme-util chats fork my-session --at-turn 5 --name retry-v2
    """
    from datetime import datetime, timezone  # fmt: skip

    from ..config.chat import ChatConfig  # fmt: skip
    from ..logmanager import conversation_name_error  # fmt: skip
    from ..logmanager.fork import copy_logdir_tree, copy_messages_for_fork  # fmt: skip
    from ..logmanager.manager import Log  # fmt: skip

    if not _is_valid_id(id):
        raise click.UsageError(f"Invalid conversation ID: {id!r}")

    logs_dir = get_logs_dir()
    source_logdir = logs_dir / id
    source_logfile = source_logdir / "conversation.jsonl"

    if not source_logdir.exists():
        raise click.UsageError(f"Session not found: {id!r}")
    if not source_logfile.exists():
        raise click.UsageError(f"Session has no conversation: {id!r}")

    source_msgs = list(Log.read_jsonl(source_logfile).messages)

    user_turn_count = sum(1 for m in source_msgs if m.role == "user")
    if at_turn > user_turn_count:
        raise click.UsageError(
            f"Turn {at_turn} out of range — session '{id}' has {user_turn_count} user turn(s) "
            f"(valid range: 0–{user_turn_count})"
        )

    sliced = _slice_at_turn(source_msgs, at_turn)

    if fork_name:
        new_name = fork_name
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        new_name = base_name = f"{id}-fork-{ts}"
        # A second fork within the same second gets a number.
        n = 2
        while (logs_dir / new_name).exists():
            new_name = f"{base_name}-{n}"
            n += 1

    name_err = conversation_name_error(new_name)
    if name_err:
        raise click.UsageError(name_err)

    new_logdir = logs_dir / new_name
    try:
        new_logdir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise click.UsageError(
            f"Session name '{new_name}' already exists. Choose a different name with --name."
        ) from None

    try:
        # Copy only explicit policy, never the entire config (which may contain
        # credentials, source workspace/agent paths or confirmation overrides).
        source_config = ChatConfig()
        source_config_path = source_logdir / "config.toml"
        if source_config_path.is_symlink() and not source_config_path.exists():
            raise click.ClickException("Cannot fork unreadable source config.toml")
        if source_config_path.exists():
            try:
                source_config = ChatConfig.from_logdir(source_logdir)
            except ValueError as e:
                raise click.ClickException(
                    f"Cannot fork unreadable source config.toml: {e}"
                ) from e
            if source_config._logdir is None or source_config._degraded:
                raise click.ClickException("Cannot fork unreadable source config.toml")
        ChatConfig(
            _logdir=new_logdir,
            workspace=(new_logdir / "workspace").resolve(),
            tools=source_config.tools,
            allow_hosts=source_config.allow_hosts,
            agent_profile=source_config.agent_profile,
        ).save()
        for subdir in ("files", "attachments"):
            copy_logdir_tree(source_logdir / subdir, new_logdir / subdir)
        copied = copy_messages_for_fork(
            sliced, source_logdir, new_logdir, files_already_copied=True
        )
        Log(copied).write_jsonl(new_logdir / "conversation.jsonl")
    except Exception:
        shutil.rmtree(new_logdir, ignore_errors=True)
        raise

    click.echo(
        f"Forked '{id}' at turn {at_turn} → '{new_name}' ({len(sliced)} messages kept)"
    )


@chats.command("stats")
@click.argument("id", required=False)
@click.option(
    "--since",
    default=None,
    help="Only include conversations since this date (YYYY-MM-DD or Nd for N days ago).",
)
@click.option("--json", "as_json", is_flag=True, help="Output as JSON.")
def chats_stats(id: str | None, since: str | None, as_json: bool):
    """Show conversation statistics.

    Without an ID, displays overview of conversation history including counts,
    date ranges, message totals, and activity breakdown. Model usage is attributed
    to each originating model. A conversation counts once for each model it used,
    so model counts can exceed the total conversation count. Legacy histories
    without per-model usage fall back to the last model (or unknown).

    With an ID, shows detailed stats for one conversation including role counts,
    tool calls, token usage, and duration.
    """
    from ..tools.chats import conversation_stats  # fmt: skip

    if id and since:
        raise click.UsageError("Cannot use --since when inspecting a specific chat.")

    try:
        conversation_stats(since=since, as_json=as_json, conversation_id=id)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
