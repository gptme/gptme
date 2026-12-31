"""
A working memory todo tool for conversation-scoped task planning.

This tool provides a lightweight todo list that exists within the current conversation context,
complementing the existing persistent task management system in gptme-agent-template.

Key principles:

- Working Memory Layer: Ephemeral todos for current conversation context
- Complements Persistent Tasks: Works alongside existing task files without conflicts
- Simple State Model: pending, in_progress, completed, paused
- Conversation Scoped: Resets between conversations, doesn't persist to disk
- Auto-replay: Automatically restores todo state when resuming conversations
"""

import logging
import re
import shlex
from collections import Counter
from collections.abc import Generator
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from dateutil.parser import isoparse

from ..hooks import HookType
from ..hooks.types import ToolExecutePreData
from ..logmanager import LogManager
from ..message import Message
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
    _codeblock_char_ranges,
    find_json_end,
    get_tool_format,
)

logger = logging.getLogger(__name__)

# Server workers recreate LogManagers between tools, so ownership is the log
# directory and branch, not a manager instance or an inherited ContextVar value.
_todo_stores: dict[tuple[Path, str], dict[str, dict]] = {}
_todo_lock = RLock()


def _get_todos() -> dict[str, dict]:
    """Return the current conversation's store; unbound readers see no todos."""
    manager = LogManager.get_current_log()
    if manager is None:
        return {}
    with _todo_lock:
        return _todo_stores.setdefault(
            (manager.logdir.resolve(), manager.current_branch), {}
        )


def _snapshot_todos() -> dict[str, dict]:
    manager = LogManager.get_current_log()
    if manager is None:
        return {}
    with _todo_lock:
        todos = _todo_stores.get((manager.logdir.resolve(), manager.current_branch), {})
        return {key: value.copy() for key, value in todos.items()}


class TodoItem:
    """Represents a single todo item with state and metadata."""

    def __init__(
        self,
        id: str,
        text: str,
        state: str = "pending",
        created: datetime | None = None,
    ):
        self.id = id
        self.text = text
        self.state = state  # pending, in_progress, completed, paused
        self.created = created or datetime.now(tz=timezone.utc)
        self.updated = datetime.now(tz=timezone.utc)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "state": self.state,
            "created": self.created.isoformat(),
            "updated": self.updated.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TodoItem":
        item = cls(data["id"], data["text"], data["state"])
        item.created = isoparse(data["created"])
        item.updated = isoparse(data["updated"])
        return item


def _generate_todo_id(todos: dict[str, dict]) -> str:
    """Generate a simple incremental ID for new todos."""
    existing_ids = [int(id) for id in todos if id.isdigit()]
    return str(max(existing_ids, default=0) + 1)


def has_incomplete_todos() -> bool:
    """Check if there are any incomplete todos in working memory.

    Used by auto_reply_hook to determine if the agent should continue
    working instead of being asked about completion.

    Returns:
        True if there are any pending or in_progress todos.
    """
    for todo in _snapshot_todos().values():
        if todo["state"] in ("pending", "in_progress", "paused"):
            return True
    return False


def get_incomplete_todos_summary() -> str:
    """Get a summary of incomplete todos for continuation prompts.

    Returns:
        A formatted string listing incomplete todos, or empty string if none.
    """
    incomplete = [
        todo
        for todo in _snapshot_todos().values()
        if todo["state"] in ("pending", "in_progress", "paused")
    ]
    if not incomplete:
        return ""

    # Sort by ID for consistent ordering (numeric IDs first, then alphabetically)
    incomplete.sort(
        key=lambda x: (0, int(x["id"])) if x["id"].isdigit() else (1, x["id"])
    )

    lines = []
    for todo in incomplete:
        state_emoji = {"in_progress": "🔄", "paused": "⏸️"}.get(todo["state"], "🔲")
        lines.append(f"  {state_emoji} {todo['text']}")

    return "\n".join(lines)


def _format_todo_list() -> str:
    """Format the current todo list for display."""
    todos = _snapshot_todos()
    if not todos:
        return "📝 Todo list is empty"

    # State emojis
    state_emojis = {
        "pending": "🔲",
        "in_progress": "🔄",
        "completed": "✅",
        "paused": "⏸️",
    }

    output = ["Todo List:"]

    # Sort all todos by ID (task order)
    all_todos = sorted(todos.values(), key=lambda x: int(x["id"]))

    for todo in all_todos:
        emoji = state_emojis[todo["state"]]
        output.append(f"{todo['id']}. {emoji} {todo['text']}")

    # Summary
    total = len(todos)
    state_counter = Counter(t["state"] for t in todos.values())
    breakdown = ", ".join([f"{k}: {v}" for k, v in state_counter.items()])

    output.append("")
    output.append(f"Summary: {total} total ({breakdown})")

    return "\n".join(output)


def _write_operations(tooluse: ToolUse) -> list[str]:
    """Return the write operations of a todo call, in any invocation format.

    Handles the positional form (``@todo write`` plus a body) and the
    single-string form that native tool calls use (``{"command": "write add
    ..."}``), including write operations sent without the ``write``
    subcommand, as the argument or as the body of a bare ``todo`` block.
    """
    if tooluse.args:
        if tooluse.args[0].lower() != "write":
            return []
        body = tooluse.content or ""
    else:
        command = (tooluse.kwargs or {}).get("command", "")
        if not isinstance(command, str):
            # A malformed call (e.g. {"command": null}) is skipped, not fatal.
            return []
        if not command.strip():
            command = tooluse.content or ""
            if _split_command(command)[0] not in (*_WRITE_OPS, "write"):
                return []
        subcommand, body = _split_command(command)
        if subcommand != "write":
            if subcommand not in _WRITE_OPS:
                return []
            body = command
    return [line.strip() for line in body.strip().split("\n") if line.strip()]


def _replay_lines(tooluse: ToolUse) -> list[str]:
    """Operation lines to replay for a todo call (any invocation format)."""
    return _write_operations(tooluse)


def _refused_repeated_write(
    call: ToolUse,
    messages: list[Message],
    index: int,
    call_index: int,
    todos: dict[str, dict],
) -> bool:
    """Did ``call`` in ``messages[index]`` run before a repeated ``write`` worked?

    Only those versions wrote this error (see ``_todowrite``). The refused lines
    added nothing, so replaying them now would shift the IDs that later calls
    refer to.
    """
    legacy_output: str | None = None
    for msg in messages[index + 1 :]:
        if msg.role == "assistant":
            return False
        if call.call_id and msg.call_id and msg.call_id != call.call_id:
            continue  # another call's output, which may quote the error
        provenance = (msg.metadata or {}).get("tool_call")
        if provenance is not None and provenance != call_index:
            continue
        if msg.role != "system" or not any(
            line.startswith("Error: Unknown operation 'write'")
            for line in msg.content.splitlines()
        ):
            continue
        # Old markdown/XML results have neither an ID nor tool provenance.
        # Match the entire old result, not an error quoted in shell output.
        if legacy_output is None:
            old_todos = {key: dict(value) for key, value in todos.items()}
            results = []
            for line in _write_operations(call):
                try:
                    parts = shlex.split(line)
                except ValueError:
                    return False  # execution raised before yielding any result
                parts = _old_clear(parts)
                if parts:
                    results.append(_apply_write(old_todos, parts[0], *parts[1:]))
            legacy_output = "\n".join(results)
        if msg.content == legacy_output:
            return True
    return False


def _old_clear(parts: list[str]) -> list[str]:
    """Read ``clear <word>`` like older versions: only ``completed`` was known."""
    if len(parts) > 1 and parts[0].lower() == "clear":
        if parts[1].lower() != "completed":
            return parts[:1]
    return parts


def _cleared_all_in_an_old_version(
    call: ToolUse, messages: list[Message], index: int, call_index: int
) -> bool:
    """Did ``clear done``, or another unknown word, in ``call`` clear every todo?

    It did before ``clear`` read its word like ``update``. Its output then was
    that of a plain ``clear``, so there is one more of those than plain calls.
    If it then failed at a line it couldn't read, that error was all it output.
    """
    plain = other = 0
    stopped = False
    for line in _write_operations(call):
        try:
            parts = _drop_repeated_write(shlex.split(line))
        except ValueError:
            stopped = True
            break  # execution stopped here
        words = [part.lower() for part in parts]
        if words[:1] != ["clear"] or words[1:2] == ["completed"]:
            continue
        if words[1:] in ([], ["all"]):
            plain += 1
        else:
            other += 1
    if not other:
        return False
    cleared_all = 0
    for msg in messages[index + 1 :]:
        if msg.role == "assistant":
            break
        if call.call_id and msg.call_id and msg.call_id != call.call_id:
            continue
        provenance = (msg.metadata or {}).get("tool_call")
        if msg.role != "system" or provenance not in (None, call_index):
            continue
        if stopped and msg.content.startswith("Error executing tool 'todo':"):
            return True
        cleared_all += len(re.findall(r"(?m)^Cleared \d+ todos$", msg.content))
    return cleared_all > plain


def _is_bare_write_body(call: ToolUse) -> bool:
    """Is ``call`` a bare ``todo`` block whose body starts with ``write``?"""
    if call.args:
        return False
    command = (call.kwargs or {}).get("command", "")
    if not isinstance(command, str) or command.strip():
        return False
    return _split_command(call.content or "")[0] == "write"


def _read_by_an_old_version(
    call: ToolUse,
    messages: list[Message],
    index: int,
    call_index: int,
    calls: list[ToolUse],
) -> bool:
    """Did a bare ``write ...`` block in ``messages[index]`` run as a read?

    Before gptme/gptme#7671 such a block showed the list and stored nothing, so
    replaying its lines now would add items that never existed and shift the
    IDs that later calls refer to. Its output was the list; a write's output
    never is.
    """
    if not _is_bare_write_body(call):
        return False
    results = []
    list_prefixes = ("Todo List:", "📝 Todo list is empty")
    for msg in messages[index + 1 :]:
        if msg.role == "assistant":
            break
        if msg.role != "system":
            continue
        provenance = (msg.metadata or {}).get("tool_call")
        if call.call_id:
            if msg.call_id == call.call_id:
                return msg.content.startswith(list_prefixes)
        elif provenance == call_index:
            return msg.content.startswith(list_prefixes)
        # Old logs may retain the tool name even without a call occurrence.
        tool = (msg.metadata or {}).get("tool")
        if tool == "todo" or (
            tool is None
            and (
                msg.content.startswith(list_prefixes)
                or re.match(
                    r"(?:Added todo \d+:|Updated todo \d+ (?:state|text) to:|"
                    r"Removed todo \d+:|Cleared \d+ (?:completed )?todos(?:\n|$)|"
                    r"Error: (?:Todo [\s\S]*? not found(?:\n|$)|(?:add|update|remove) requires |"
                    r"Missing operation\.|Unknown (?:operation|subcommand|todo command)|"
                    r"todo (?:read|write) ))",
                    msg.content,
                )
            )
        ):
            results.append(msg)

    # Each todo call yields one result. Match only todo-shaped legacy outputs,
    # in todo-call order, so unrelated tools can emit any number of messages.
    # An ambiguous count is not evidence that this write ran as a read.
    todo_calls = [tooluse for tooluse in calls if tooluse.tool == "todo"]
    if (
        not call.call_id
        and len(results) == len(todo_calls)
        and all(
            not msg.call_id and (msg.metadata or {}).get("tool_call") is None
            for msg in results
        )
    ):
        todo_index = sum(tooluse.tool == "todo" for tooluse in calls[:call_index])
        return results[todo_index].content.startswith(list_prefixes)
    return False


def _call_identity(call: ToolUse) -> tuple:
    return call.tool, call.args, call.content, call.kwargs, call.call_id


def _restore_todos(
    messages: list[Message], stop_before: ToolUse | None = None
) -> tuple[dict[str, dict], bool]:
    """Rebuild into a private store so replay cannot touch another conversation."""
    todos: dict[str, dict] = {}
    restored = False
    for index, msg in enumerate(messages):
        # System prompts contain examples, not executed assistant instructions.
        if msg.role != "assistant":
            continue
        # A wrapper mention is not a call. Probe outside fenced examples and
        # native JSON arguments, where XML is data rather than an invocation.
        # Parse the original below to retain execution-time call provenance.
        native_calls = list(
            ToolUse.iter_from_content(msg.content, tool_format_override="tool")
        )
        excluded = _codeblock_char_ranges(msg.content)
        for call in native_calls:
            if call._format == "tool" and call.start is not None:
                start = msg.content.find("{", call.start)
                end = find_json_end(msg.content, start)
                if end is not None:
                    excluded.append((start, end))
        # Legacy logs have no parser metadata. Inline code is documentation,
        # not evidence that the message executed in XML mode.
        excluded.extend(
            match.span() for match in re.finditer(r"`[^`\n]*`", msg.content)
        )
        xml_content = msg.content
        for start, end in sorted(excluded, reverse=True):
            xml_content = xml_content[:start] + " " * (end - start) + xml_content[end:]
        xml = (
            next(
                ToolUse.iter_from_content(xml_content, tool_format_override="xml"), None
            )
            is not None
        )
        # An inline XML example must not override actual markdown/native calls.
        # Ignore apparent calls inside XML bodies: those can themselves contain
        # fenced examples (e.g. a shell heredoc), not independent invocations.
        xml_ranges = [
            match.span()
            for match in re.finditer(
                r"<(tool-use|function_calls)>.*?</\1>", xml_content, re.DOTALL
            )
        ]
        line_offsets = [0]
        for line in msg.content.splitlines(keepends=True):
            line_offsets.append(line_offsets[-1] + len(line))
        has_non_xml_call = any(
            call.start is not None
            and not any(
                start
                <= (
                    line_offsets[call.start]
                    if call._format == "markdown"
                    else call.start
                )
                < end
                for start, end in xml_ranges
            )
            for call in native_calls
        )
        recorded_format = (msg.metadata or {}).get("tool_format")
        if recorded_format in ("markdown", "xml", "tool"):
            calls = list(
                ToolUse.iter_from_content(
                    msg.content, tool_format_override=recorded_format
                )
            )
        elif (
            xml
            and (not has_non_xml_call or get_tool_format() == "xml")
            and (
                get_tool_format() == "xml"
                or re.search(r"(?m)^\s*<(tool-use|function_calls)>", xml_content)
            )
        ):
            # Both syntaxes may be present in old logs. Without provenance,
            # use the active parser to break that ambiguity, not precedence
            # that turns a fenced example into an executed write.
            calls = list(
                ToolUse.iter_from_content(msg.content, tool_format_override="xml")
            )
        else:
            calls = native_calls
        for call_index, tooluse in enumerate(calls):
            if (
                stop_before is not None
                and stop_before._source_content is msg.content
                and msg is messages[-1]
                # Provenance plus occurrence identifies the original call even
                # when confirmation edits replace its arguments or content.
                and (
                    tooluse._occurrence == stop_before._occurrence
                    if stop_before._occurrence is not None
                    else stop_before.start is None
                    or (
                        tooluse._format == stop_before._format
                        and tooluse.start == stop_before.start
                    )
                )
            ):
                return todos, restored
            if tooluse.tool != "todo":
                continue
            if _read_by_an_old_version(tooluse, messages, index, call_index, calls):
                continue
            refused = _refused_repeated_write(
                tooluse, messages, index, call_index, todos
            )
            # Every version that refused a repeated ``write`` also cleared all.
            cleared_all = refused or _cleared_all_in_an_old_version(
                tooluse, messages, index, call_index
            )
            for line in _write_operations(tooluse):
                try:
                    parts = shlex.split(line)
                    if not refused:
                        parts = _drop_repeated_write(parts)
                    if cleared_all:
                        parts = _old_clear(parts)
                    if parts:
                        _apply_write(todos, parts[0], *parts[1:])
                        restored = True
                except Exception as exc:
                    logger.warning("Failed to replay todo operation %r: %s", line, exc)
                    # Execution aborts the rest of this call on a parse error.
                    # Later calls remain independent and can still be replayed.
                    break
    return todos, restored


def replay_todo_on_session_start(
    logdir: Path | None,
    workspace: Path | None,
    initial_msgs: list[Message],
    branch: str | None = None,
    **kwargs: object,
) -> Generator[Message, None, None]:
    """Restore only the named conversation, even before its manager is loaded."""
    if logdir is None:
        return
    path = Path(logdir).resolve()
    manager = LogManager.get_current_log()
    if branch is None:
        branch = (
            manager.current_branch
            if manager is not None and manager.logdir.resolve() == path
            else "main"
        )
    with _todo_lock:
        todos, restored = _restore_todos(initial_msgs)
        if restored:
            _todo_stores[path, branch] = todos
        else:
            # CLI initial_msgs may contain only prompts; load() reads the saved
            # history afterwards. Leave restoration to STEP_PRE in that case.
            _todo_stores.pop((path, branch), None)
    if restored:
        yield Message("system", "Restored todo state from previous session", hide=True)


def ensure_todo_state(
    manager: LogManager, **kwargs: object
) -> Generator[Message, None, None]:
    """Restore resumed server conversations before generating any new tool calls.

    Server SESSION_START runs only for new conversations. Never lazily replay
    from a tool getter: the log may already contain the call being executed.
    """
    key = (manager.logdir.resolve(), manager.current_branch)
    with _todo_lock:
        if key not in _todo_stores:
            log = manager.full_log
            _todo_stores[key], _ = _restore_todos(log.messages)
    yield from ()


def restore_todos_before_tool(
    data: ToolExecutePreData,
) -> Generator[Message, None, None]:
    """Restore direct/rerun calls without replaying their pending message."""
    manager = LogManager.get_current_log()
    if manager is None or data.tool_use is None or data.tool_use.tool != "todo":
        return
    key = (manager.logdir.resolve(), manager.current_branch)
    with _todo_lock:
        if key in _todo_stores:
            return
        log = manager.full_log
        messages = log.messages

        # Establish ownership by identity first: equal independent commands are
        # not pending calls. Active views and lossless history are deserialized
        # separately, so map an owned view message to its full-history copy by
        # timestamp AND content before applying the call-occurrence boundary.
        stop_before = data.tool_use
        owner = next(
            (
                msg
                for msg in reversed(manager.log.messages)
                if msg.role == "assistant"
                and stop_before._source_content is msg.content
            ),
            None,
        )
        for index in range(len(messages) - 1, -1, -1):
            msg = messages[index]
            if stop_before._source_content is msg.content or (
                owner is not None
                and msg.role == "assistant"
                and msg.timestamp == owner.timestamp
                and msg.content == owner.content
            ):
                messages = messages[: index + 1]
                stop_before = replace(stop_before, _source_content=msg.content)
                break
        _todo_stores[key], _ = _restore_todos(messages, stop_before=stop_before)
    yield from ()


def clear_conversation_todos(logdir: Path) -> None:
    """Release stores after the owner has established the conversation is idle."""
    path = logdir.resolve()
    with _todo_lock:
        for key in list(_todo_stores):
            if key[0] == path:
                del _todo_stores[key]


def clear_todo_state(
    manager: LogManager, server_managed: bool = False, **kwargs: object
) -> Generator[Message, None, None]:
    """Release CLI stores; server eviction must synchronize with reconnects."""
    if not server_managed:
        clear_conversation_todos(manager.logdir)
    yield from ()


def _todo(operation: str, *args: str) -> str:
    """Helper function for todo replay - routes to appropriate handler.

    This exists for compatibility with _replay_tool which looks for _{tool_name} helpers.
    """
    operation = operation.lower()
    if operation == "read":
        return _todoread()
    # Treat as a write operation (add, update, remove, clear)
    return _todowrite(operation, *args)


def _todoread() -> str:
    """Helper function for todo read - used by tests and execute function."""
    return _format_todo_list()


def _drop_repeated_write(parts: list[str]) -> list[str]:
    """Drop the subcommand from the front of a parsed operation line.

    Models often repeat it on every line: ``write add "a"``, ``write add "b"``.
    """
    while parts and parts[0].lower() == "write":
        parts = parts[1:]
    return parts


def _todowrite(operation: str, *args: str) -> str:
    """Helper function for todo write - used by tests and execute function."""
    if LogManager.get_current_log() is None:
        raise RuntimeError("Todo writes require an active conversation")
    parts = _drop_repeated_write([operation, *args])
    if not parts:
        return "Error: Missing operation. Use: add, update, remove, clear"
    with _todo_lock:
        return _apply_write(_get_todos(), *parts)


_STATES = ("pending", "in_progress", "completed", "paused")


def _parse_state(value: str) -> str | None:
    """Return the state ``value`` names, or None if it is todo text.

    Models also write states as ``done``, ``Completed`` or ``in-progress``.
    """
    state = re.sub(r"[\s-]+", "_", value.strip().lower())
    if state in ("done", "complete"):
        return "completed"
    return state if state in _STATES else None


def _apply_write(todos: dict[str, dict], operation: str, *args: str) -> str:
    """Apply one operation to an explicitly owned store (also used by replay)."""
    operation = operation.lower()

    if operation == "add":
        if not args:
            return 'Error: add requires todo text. Usage: add "todo text"'

        todo_text = " ".join(args)
        todo_id = _generate_todo_id(todos)

        item = TodoItem(todo_id, todo_text)
        todos[todo_id] = item.to_dict()

        return f"Added todo {todo_id}: {todo_text}"

    if operation == "update":
        if len(args) < 2:
            return 'Error: update requires ID and state/text. Usage: update ID state OR update ID "new text"'

        todo_id = args[0]
        if todo_id not in todos:
            return f"Error: Todo {todo_id} not found"

        update_value = " ".join(args[1:])

        # Check if it's a state update or text update
        state = _parse_state(update_value)
        if state:
            todos[todo_id]["state"] = state
            todos[todo_id]["updated"] = datetime.now(tz=timezone.utc).isoformat()
            return f"Updated todo {todo_id} state to: {state}"
        todos[todo_id]["text"] = update_value
        todos[todo_id]["updated"] = datetime.now(tz=timezone.utc).isoformat()
        return f"Updated todo {todo_id} text to: {update_value}"

    if operation == "remove":
        if not args:
            return "Error: remove requires ID. Usage: remove ID"

        todo_id = args[0]
        if todo_id not in todos:
            return f"Error: Todo {todo_id} not found"

        todo_text = todos[todo_id]["text"]
        del todos[todo_id]
        return f"Removed todo {todo_id}: {todo_text}"

    if operation == "clear":
        if args and _parse_state(args[0]) == "completed":
            # Clear only completed todos
            completed_ids = [
                id for id, todo in todos.items() if todo["state"] == "completed"
            ]
            for todo_id in completed_ids:
                del todos[todo_id]
            count = len(completed_ids)
            return f"Cleared {count} completed todos"
        if args and [arg.lower() for arg in args] != ["all"]:
            return (
                f"Error: clear does not know '{' '.join(args)}'; nothing was cleared. "
                "Usage: clear OR clear completed"
            )
        # Clear all todos
        count = len(todos)
        todos.clear()
        return f"Cleared {count} todos"

    return f"Error: Unknown operation '{operation}'. Use: add, update, remove, clear"


# Write operations accepted as a bare first token, e.g. a caller that sends
# 'add "text"' without the 'write' subcommand.
_WRITE_OPS = ("add", "update", "remove", "clear")


def _split_command(command: str) -> tuple[str, str]:
    """Split a single-command string into (subcommand, body).

    Structured ("tool"-format) callers supply the whole command as one string,
    e.g. ``write add "do the thing"``. The subcommand is the first token, the
    rest is the operation body.
    """
    parts = command.strip().split(None, 1)
    if not parts:
        return "", ""
    return parts[0].lower(), parts[1] if len(parts) > 1 else ""


def execute_todo(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Execute todo command with read/write subcommands."""
    if not args:
        # Structured ("tool"-format) callers supply the whole command as a
        # single ``command`` kwarg and leave ``args`` empty. Recover the
        # subcommand and the body from that string so both invocation styles
        # work (markdown blocks set ``args`` positionally).
        command = (kwargs or {}).get("command", "")
        if not isinstance(command, str):
            command = ""
        command = command.strip()
        if command:
            subcommand, body = _split_command(command)
            if subcommand in _WRITE_OPS:
                # A write operation sent without the 'write' subcommand.
                subcommand, body = "write", command.strip()
            args = [subcommand]
            code = body

    if not args and code and code.strip():
        # A markdown block without a subcommand (```todo): its body is the
        # command, as for structured calls. Write operations imply `write`;
        # a leading `write` or `read` names the subcommand.
        first, rest = _split_command(code)
        if first in _WRITE_OPS:
            args = ["write"]
        elif first == "write":
            args, code = ["write"], rest
        elif first == "read":
            if rest.strip():
                # Showing the list would let the caller believe it was saved.
                yield Message(
                    "system",
                    "Error: todo read takes no operations; nothing was saved. "
                    'To edit, use: write add "todo text" | update ID state | '
                    "remove ID | clear",
                )
                return
            args = ["read"]
        else:
            # Showing the list here would let the caller believe it was saved.
            yield Message(
                "system",
                f"Error: Unknown todo command '{first}'. Use: read | "
                'write add "todo text" | update ID state | remove ID | clear',
            )
            return

    if not args:
        # Default to read if no subcommand
        yield Message("system", _todoread())
        return

    subcommand = args[0].lower()

    if subcommand == "read":
        yield Message("system", _todoread())
        return

    elif subcommand == "write":
        if not code:
            yield Message(
                "system",
                'Error: todo write requires operations. Usage: add "todo text" | update ID state | remove ID | clear',
            )
            return

        # Split code into lines for multiple operations
        lines = [line.strip() for line in code.strip().split("\n") if line.strip()]

        if not lines:
            yield Message(
                "system",
                'Error: todo write requires operations. Usage: add "todo text" | update ID state | remove ID | clear',
            )
            return

        results: list[str] = []

        # Process each line as a separate operation
        for number, line in enumerate(lines, start=1):
            try:
                parts = shlex.split(line)
            except ValueError as e:
                # Earlier lines are already stored. Report them with the error,
                # or the caller sends the whole call again and duplicates them.
                error = (
                    f"Error: todo write could not read line {number} of "
                    f"{len(lines)}: {line}\n({e}. Put text that contains an "
                    'apostrophe in double quotes, e.g. add "Fix the user\'s login".)\n'
                )
                if results:
                    error += (
                        "The results above are saved; send only this line and "
                        "the ones after it again."
                    )
                else:
                    error += "Nothing was saved."
                yield Message(
                    "system",
                    "\n".join([*results, error]),
                    metadata={"tool_status": "failed"},
                )
                return
            if not parts:
                continue

            operation = parts[0]
            operation_args = parts[1:]

            # Use the helper function
            result = _todowrite(operation, *operation_args)
            results.append(result)

        # Combine results
        yield Message("system", "\n".join(results))

    else:
        yield Message(
            "system",
            f"Error: Unknown subcommand '{subcommand}'. Use: todo read | todo write",
        )


def examples_todo(tool_format):
    """Generate examples for todo tool."""
    return f"""
> User: What's on my todo list?
> Assistant: Let me check the current todo list.
{ToolUse("todo", ["read"], "").to_output(tool_format)}
> System: Todo List:
...

> Assistant: I'll break this complex task into steps.
{
        ToolUse(
            "todo",
            ["write"],
            '''
add "Set up project structure"
add "Implement core functionality"
'''.strip(),
        ).to_output(tool_format)
    }

> Assistant: Starting the first task.
{ToolUse("todo", ["write"], "update 1 in_progress").to_output(tool_format)}

> Assistant: Completed the project setup.
{
        ToolUse(
            "todo",
            ["write"],
            '''
update 1 completed
update 2 in_progress
'''.strip(),
        ).to_output(tool_format)
    }

> Assistant: Clearing completed todos to focus on remaining work.
{ToolUse("todo", ["write"], "clear completed").to_output(tool_format)}
""".strip()


# Tool specification
todo = ToolSpec(
    name="todo",
    desc="Manage an in-session todo list (ephemeral, not persisted across conversations)",
    block_types=["todo"],
    parameters=[
        Parameter(
            name="command",
            type="string",
            required=False,
            description=(
                'Todo command, e.g. "read" or \'write add "todo text"\'. '
                "Multiple write operations can be separated by newlines."
            ),
        )
    ],
    instructions="""
### When to use the todo tool

Use todo as working memory for 3+ step tasks in the current conversation.
For persistent cross-session tracking, use `gptodo` or task files instead.

Manage todos for the current conversation.

Subcommands:
- `todo read` - Show the current todo list
- `todo write` - Edit todos

The `command` parameter takes the whole command, e.g. `read` or
`write add "todo text"` (multiple write operations separated by newlines).

Write operations:
- add "todo text" - Add an item
- update ID state - Set state (pending/in_progress/completed/paused)
- update ID "new text" - Rename an item
- remove ID - Remove an item
- clear - Clear all todos
- clear completed - Clear completed todos

States: pending, in_progress, completed, paused

Todo state is auto-replayed when resuming the conversation.
    """.strip(),
    examples=examples_todo,
    execute=execute_todo,
    hooks={
        "replay_todos": (
            HookType.SESSION_START.value,
            replay_todo_on_session_start,
            10,  # High priority: run early in session start
        ),
        "ensure_todos": (HookType.STEP_PRE.value, ensure_todo_state, 10),
        "restore_todos_before_tool": (
            HookType.TOOL_EXECUTE_PRE.value,
            restore_todos_before_tool,
            10,
        ),
        "clear_todos": (HookType.SESSION_END.value, clear_todo_state, 10),
    },
)


__all__ = [
    "todo",
    "has_incomplete_todos",
    "get_incomplete_todos_summary",
]
