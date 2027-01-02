"""
Export and replay commands: export, summarize, replay.
"""

import logging
import shlex
from html.parser import HTMLParser
from pathlib import Path

from .base import CommandContext, command

logger = logging.getLogger(__name__)


@command("summarize")
def cmd_summarize(ctx: CommandContext) -> None:
    """Summarize the conversation."""
    from .. import llm  # fmt: skip
    from ..logmanager import prepare_messages  # fmt: skip
    from ..message import print_msg  # fmt: skip

    msgs = prepare_messages(ctx.manager.log.messages)
    msgs = [m for m in msgs if not m.hide]
    print_msg(llm.summarize(msgs), requested=True)


def _complete_replay(partial: str, _prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete replay command options."""
    from ..tools import get_tools  # fmt: skip

    options = [
        ("last", "Replay only the last assistant message"),
        ("all", "Replay all assistant messages"),
    ]
    completions: list[tuple[str, str]] = [
        (opt, desc) for opt, desc in options if opt.startswith(partial.lower())
    ]

    # Also suggest tool names
    completions.extend(
        (tool.name, f"Replay all {tool.name} operations")
        for tool in get_tools()
        if tool.name.startswith(partial.lower())
    )

    return completions


@command("replay", completer=_complete_replay)
def cmd_replay(ctx: CommandContext) -> None:
    """Replay the conversation or specific tool operations."""
    from ..message import print_msg  # fmt: skip
    from ..tools import ToolUse, execute_msg  # fmt: skip

    # Check if replaying a specific tool
    if ctx.args and ctx.args[0].lower() not in ["last", "all"]:
        tool_name = ctx.args[0]
        _replay_tool(ctx.manager.log, tool_name)
        return

    # Determine replay scope for messages
    if ctx.args:
        scope = ctx.args[0].lower()
        if scope not in ["last", "all"]:
            print(f"Invalid option '{scope}'. Use 'last', 'all', or a tool name.")
            return
    else:
        print("Replay options:")
        print("  last - Replay only the last assistant message")
        print("  all  - Replay all assistant messages")
        print("  <tool> - Replay all operations for a specific tool (e.g., todo)")
        scope = input("Choose (last/all/<tool>): ").strip().lower()
        if scope not in ["last", "all"]:
            # Try as tool name
            _replay_tool(ctx.manager.log, scope)
            return

    assistant_messages = [msg for msg in ctx.manager.log if msg.role == "assistant"]

    if not assistant_messages:
        print("No assistant messages found to replay.")
        return

    if scope == "last":
        # Find the last assistant message that contains tool uses
        last_with_tools = None
        for msg in reversed(assistant_messages):
            # Check if message has any tool uses by trying to execute it
            if any(ToolUse.iter_from_content(msg.content)):
                last_with_tools = msg
                break

        if not last_with_tools:
            print("No assistant messages with tool uses found to replay.")
            return

        messages_to_replay = [last_with_tools]
        print("Replaying last assistant message with tool uses...")
    else:  # scope == "all"
        messages_to_replay = assistant_messages
        print(f"Replaying all {len(assistant_messages)} assistant messages...")

    for msg in messages_to_replay:
        for reply_msg in execute_msg(msg):
            print_msg(reply_msg, oneline=False, requested=True)


def _replay_tool(log, tool_name: str) -> None:
    """Replay all operations for a specific tool from the conversation log."""
    from ..tools import ToolUse, get_tool  # fmt: skip

    tool = get_tool(tool_name)
    if not tool:
        print(f"Tool '{tool_name}' is not available. Use /tools to see loaded tools.")
        return

    print(f"Replaying all '{tool_name}' operations...")
    count = 0

    helper_name = f"_{tool_name}"
    # The tool's module may differ from its name (append lives in save.py,
    # ipython in python.py), so ask the spec where it is defined.
    module_name = f"gptme.tools.{tool_name}"
    execute = getattr(tool, "execute", None)
    if execute is not None and getattr(execute, "__module__", None):
        module_name = execute.__module__
    try:
        tool_module = __import__(module_name, fromlist=[helper_name])
    except ImportError as e:
        logger.warning(f"Cannot import {module_name} for {tool_name} replay: {e}")
        tool_module = None

    for msg in log:
        # Only the conversation's own tool calls: the system prompt's tool
        # examples (and user-pasted snippets) are not operations to restore,
        # matching /replay last|all, which also replay assistant messages only.
        if msg.role != "assistant":
            continue
        for tooluse in ToolUse.iter_from_content(msg.content):
            if tooluse.tool != tool.name:
                continue
            # A tool can provide its own way to read the operations of a call
            # (e.g. todo, whose native calls carry a single "command" string).
            if tool_module is not None and hasattr(tool_module, "_replay_lines"):
                lines = tool_module._replay_lines(tooluse)
            else:
                body = tooluse.content or ""
                lines = [
                    line.strip() for line in body.strip().split("\n") if line.strip()
                ]
            if not lines:
                continue

            count += 1
            # Execute the tool operation
            for line in lines:
                # Use the tool's execute function directly
                # For tools like todo, this will update internal state
                try:
                    parts = shlex.split(line)
                    if parts:
                        # Import the tool's helper function if it exists
                        # For todo, this would be _todowrite
                        if tool_module is not None and hasattr(
                            tool_module, helper_name
                        ):
                            helper_func = getattr(tool_module, helper_name)
                            result = helper_func(*parts)
                            if result:
                                print(f"  {result}")
                except Exception as e:
                    logger.warning(
                        f"Failed to replay {tool_name} operation '{line}': {e}"
                    )

    if count == 0:
        print(
            f"No '{tool_name}' operations found to replay. Use /replay all to see all operations."
        )
    else:
        print(f"✅ Replayed {count} '{tool_name}' operations")


_EXPORT_USAGE = "Usage: /export [file.html | file.md | file.jsonl]"


class _ExportMarkers(HTMLParser):
    """Finds what our HTML export writes, in the page's markup and not its comments."""

    def __init__(self) -> None:
        super().__init__()
        self._in: str | None = None
        self.title: str | None = None  # the page's first <title>, not an SVG's
        self.has_data = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self._in = tag if tag in ("title", "script") else None
        if tag == "title" and self.title is None:
            self.title = ""
        elif tag == "title":
            self._in = None

    def handle_endtag(self, tag: str) -> None:
        self._in = None

    def handle_data(self, data: str) -> None:
        if self._in == "title" and self.title is not None:
            self.title += data
        elif self._in == "script" and "window.CHAT_DATA = " in data:
            self.has_data = True


def _is_html_export(path: Path) -> bool:
    """Whether ``path`` is a page written by ``export_chat_to_html``."""
    markers = _ExportMarkers()
    markers.feed(path.read_text(encoding="utf-8", errors="replace"))
    return (markers.title or "").endswith(" - gptme") and markers.has_data


def _may_write_export(path: Path, html_export: bool) -> bool:
    """Whether ``path`` is free, an earlier HTML export, or may be overwritten.

    Only an HTML export replaces an earlier one without asking, and only a file that
    is a page of ours: a Markdown or JSONL target, or an HTML file that merely
    quotes the title, is asked about.
    """
    if not path.is_file():
        return True
    if html_export and _is_html_export(path):
        return True
    try:
        answer = input(f"{path} already exists. Overwrite it? [y/N] ")
    except (EOFError, KeyboardInterrupt):  # also when there is nobody to ask
        answer = ""
    return answer.strip().lower() in ("y", "yes")


@command("export")
def cmd_export(ctx: CommandContext) -> None:
    """Export conversation text/display assets as offline HTML, or as Markdown or JSONL by file name; attachments are omitted."""
    from ..util.export import (  # fmt: skip
        export_chat_to_html,
        export_chat_to_jsonl,
        export_chat_to_markdown,
    )

    # The whole argument is the path, so that it may contain spaces
    path_arg = ctx.full_args.strip()
    if path_arg.startswith("-"):
        print(f"❌ /export takes a file name, not options. {_EXPORT_USAGE}")
        return
    # Export the chat. An unknown ~user, an unwritable path or an unreachable CDN
    # must not end the session.
    try:
        output_path = (
            Path(path_arg).expanduser()
            if path_arg
            else Path(f"{ctx.manager.logfile.parent.name}.html")
        )
        suffix = output_path.suffix.lower() if path_arg else ".html"
        if suffix not in ("", ".html", ".htm", ".md", ".markdown", ".jsonl"):
            print(f"❌ Can't export to a {suffix!r} file. {_EXPORT_USAGE}")
            return
        if not _may_write_export(
            output_path, suffix not in (".md", ".markdown", ".jsonl")
        ):
            print(f"Nothing exported: {output_path} was left as it is.")
            return
        # Not .log: after a compaction, that is a summary and what came after it.
        log = ctx.manager.full_log
        if suffix in (".md", ".markdown"):
            export_chat_to_markdown(ctx.manager.name, log, output_path)
        elif suffix == ".jsonl":
            export_chat_to_jsonl(log, output_path)
        else:
            export_chat_to_html(ctx.manager.name, log, output_path)
    except (OSError, RuntimeError) as exc:
        print(f"❌ Export failed: {exc}")
        return
    print(f"Exported conversation to {output_path}")
