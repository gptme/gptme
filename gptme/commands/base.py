"""
Core command registry, decorator, and base types.
"""

import functools
import io
import logging
import re
from collections.abc import Callable, Generator
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from ..hooks.elicitation import ElicitationRequest, ElicitationResponse
    from ..logmanager import LogManager
    from ..message import Message

logger = logging.getLogger(__name__)


@dataclass
class CommandContext:
    """Context object containing all command handler parameters."""

    args: list[str]
    full_args: str
    manager: "LogManager"
    # Asks the user where the command can't read the terminal itself (the TUI).
    # Ctrl-C at the question is a cancelled answer, not a KeyboardInterrupt.
    ask: "Callable[[ElicitationRequest], ElicitationResponse] | None" = None


# Original handler type (before decoration)
OriginalCommandHandler = (
    Callable[[CommandContext], Generator["Message", None, None]]
    | Callable[[CommandContext], None]
)

# Wrapped handler type (after decoration - always returns generator)
CommandHandler = Callable[[CommandContext], Generator["Message", None, None]]

# Completer function type: (partial_arg, previous_args) -> list of (completion, description)
CommandCompleter = Callable[[str, list[str]], list[tuple[str, str]]]

# Command registry
_command_registry: dict[str, CommandHandler] = {}

# Commands whose output is for the user to read: it is kept in the log, but the
# model must not answer it. Commands that hand the model something to act on
# (/shell, /commit, /rag, /skill:<name>, ...) stay out of this set.
_INFO_COMMANDS = frozenset({"compact", "lesson", "mcp", "skills"})

# Completer registry - maps command names to their completer functions
_command_completers: dict[str, CommandCompleter] = {}

# Optional owning tool for dynamically registered commands. Process-global:
# sibling sessions on gptme-server share the registry. Dispatch consults the
# session-local loaded-tool set so a disable in this session cannot run the
# command here without yanking it from every other session.
_command_owners: dict[str, str] = {}

# Plugin (name, folder path) that registered a command. Plugin commands are
# registered once per process, so dispatch re-checks that the session's own
# config still enables that plugin (workspace switch, trust revocation).
_command_plugin_owners: "dict[str, tuple[str, Path | None]]" = {}


def command(
    name: str,
    aliases: list[str] | None = None,
    completer: CommandCompleter | None = None,
    auto_undo: bool = True,
):
    """Decorator to register command handlers.

    Args:
        name: Command name (without leading /)
        aliases: Optional list of command aliases
        completer: Optional function for argument completion.
                   Takes (partial_arg, previous_args) and returns list of (completion, description) tuples.
        auto_undo: If True (default), automatically undo the command message before execution.
                   Set to False for commands that should be visible to the assistant
                   or that handle undo themselves.
    """

    def decorator(func: OriginalCommandHandler) -> OriginalCommandHandler:
        # wraps() keeps the docstring reachable for /help and command listings.
        @functools.wraps(func)
        def wrapper(ctx: CommandContext) -> Generator:
            # Auto-undo the command message so it doesn't appear in the conversation
            if auto_undo:
                ctx.manager.undo(1, quiet=True)
                ctx.manager.write()

            result = func(ctx)
            if result is not None:
                # It's a generator, yield from it
                yield from result
            # If it's not a generator, we just don't yield anything

        _command_registry[name] = wrapper
        if aliases:
            for alias in aliases:
                _command_registry[alias] = wrapper

        # Register completer if provided
        if completer:
            _command_completers[name] = completer
            if aliases:
                for alias in aliases:
                    _command_completers[alias] = completer

        return func

    return decorator


def register_command(
    name: str,
    handler: CommandHandler,
    aliases: list[str] | None = None,
    completer: CommandCompleter | None = None,
    owner_tool: str | None = None,
) -> None:
    """Register a command handler dynamically (for tools).

    Args:
        name: Command name (without leading /)
        handler: Function that takes CommandContext and yields Messages
        aliases: Optional list of command aliases
        completer: Optional function for argument completion.
                   Takes (partial_arg, previous_args) and returns list of (completion, description) tuples.
        owner_tool: Tool that owns this command. When set, dispatch and listing
                    require that tool to be loaded in the current session.
    """
    _command_registry[name] = handler
    names = [name, *(aliases or [])]
    if aliases:
        for alias in aliases:
            _command_registry[alias] = handler

    # Register completer if provided
    if completer:
        _command_completers[name] = completer
        if aliases:
            for alias in aliases:
                _command_completers[alias] = completer

    # A new registration replaces any plugin attribution; init_commands()
    # records the plugin again after its register_commands() returns.
    for cmd_name in names:
        _command_plugin_owners.pop(cmd_name, None)

    if owner_tool is not None:
        for cmd_name in names:
            _command_owners[cmd_name] = owner_tool
    else:
        # Re-registering without an owner must drop a stale mapping so the
        # command is unowned (always enabled), matching the docstring.
        for cmd_name in names:
            _command_owners.pop(cmd_name, None)

    logger.debug(
        f"Registered command: {name}" + (f" (aliases: {aliases})" if aliases else "")
    )


def unregister_command(name: str) -> None:
    """Unregister a command handler.

    Args:
        name: Command name to unregister
    """
    if name in _command_registry:
        del _command_registry[name]
        logger.debug(f"Unregistered command: {name}")
    if name in _command_completers:
        del _command_completers[name]
    _command_owners.pop(name, None)
    _command_plugin_owners.pop(name, None)


def _command_enabled_in_session(name: str) -> bool:
    """True if this command may run in the current session.

    Unowned commands (built-ins, plugins) are always enabled. Tool-owned
    commands require their owner to be in the session-local loaded set.
    """
    plugin_owner = _command_plugin_owners.get(name)
    if plugin_owner is not None:
        from ..plugins.registry import get_active_plugins

        if not any(
            (p.name, p._folder_path) == plugin_owner for p in get_active_plugins()
        ):
            return False
    owner = _command_owners.get(name)
    if owner is None:
        return True
    from ..tools import has_tool  # fmt: skip

    return has_tool(owner)


def get_registered_commands() -> list[str]:
    """Get list of all registered command names."""
    return list(_command_registry.keys())


def get_command_completer(name: str) -> CommandCompleter | None:
    """Get the completer function for a command.

    Args:
        name: Command name (without leading /)

    Returns:
        Completer function or None if no completer registered, or if the
        command's owning tool is not loaded in this session.
    """
    if not _command_enabled_in_session(name):
        return None
    return _command_completers.get(name)


def execute_cmd(
    msg: "Message",
    log: "LogManager",
    *,
    from_user: bool = False,
    report_errors: bool = False,
    ask: "Callable[[ElicitationRequest], ElicitationResponse] | None" = None,
) -> bool:
    """Executes any user-command, returns True if command was executed.

    ``from_user``: see :func:`handle_cmd`. ``ask``: see :class:`CommandContext`.
    ``report_errors``: print a failure instead of raising it, so that a failed
    command (e.g. ``/export`` while offline) does not end an interactive chat.
    """
    from ..util.content import is_message_command  # fmt: skip
    from ..util.interrupt import interruptible  # fmt: skip

    assert msg.role == "user"

    # if message starts with / treat as command
    # absolute paths dont trigger false positives by checking for single /
    if is_message_command(msg.content):
        responses: list[Message] = []
        try:
            # The prompt that read this command turned Ctrl-C off. Without turning it
            # back on, `/shell sleep 60` could not be stopped.
            with interruptible():
                for resp in handle_cmd(msg.content, log, from_user=from_user, ask=ask):
                    log.append(resp)
                    responses.append(resp)
        except Exception as e:
            from ..config.trust import sanitize_for_prompt  # fmt: skip
            from ..llm import is_provider_error  # fmt: skip
            from ..llm.credential_errors import describe_provider_failure  # fmt: skip
            from ..message import is_output_json  # fmt: skip
            from ..tools.complete import SessionCompleteException  # fmt: skip

            # A completed session still ends the chat.
            if not report_errors or isinstance(e, SessionCompleteException):
                raise
            logger.debug("Command failed", exc_info=True)
            name = msg.content.split()[0]
            # A refused key, for one: says which key, and doesn't repeat it.
            failed_request = is_provider_error(e)
            reason = (
                describe_provider_failure(e) if failed_request else str(e)
            ).strip()
            if isinstance(e, EOFError) and reason in ("", "EOF when reading a line"):
                # Ctrl-D at the command's own question, like Ctrl-C there. Another
                # text is a real error, such as a compressed file cut short.
                notice = f"\n{name} cancelled."
            else:
                reason = reason or f"({type(e).__name__})"
                notice = f"❌ {name} failed: {reason}"
            if is_output_json():
                _emit_json_command_output(notice.strip())
            else:
                # The reason can hold text that is not the user's own.
                print(sanitize_for_prompt(notice, allow_newlines=True))
            # The model would otherwise answer what a failed command left at the
            # end of the log: its partial output, and its own line.
            left = [(m.role, m.content) for m in log.log]
            n = len(responses)
            if n and left[-n:] != [(r.role, r.content) for r in responses]:
                n = 0
            if left[: len(left) - n][-1:] == [("user", msg.content)]:
                n += 1
            if n:
                log.undo(n, quiet=True)
        return True
    return False


def _emit_json_command_output(content: str) -> None:
    """Emit captured command output as a JSON-mode assistant message."""
    from ..message import Message, print_msg  # fmt: skip

    content = content.rstrip("\n")
    if content:
        print_msg(Message("assistant", content))


def _collect_command_outputs(*captured_outputs: str) -> list[str]:
    """Collect distinct captured outputs while preserving order."""
    outputs: list[str] = []
    seen: set[str] = set()
    for output in captured_outputs:
        output = output.rstrip("\n")
        if output and output not in seen:
            outputs.append(output)
            seen.add(output)
    return outputs


def _yield_json_command_output(
    handler: CommandHandler,
    ctx: CommandContext,
) -> Generator["Message", None, None]:
    """Capture command stdout per generator step without hijacking yielded messages."""
    from ..util import console  # fmt: skip

    command_iter = iter(handler(ctx))
    while True:
        stdout_buffer = io.StringIO()
        next_msg = None
        completed = False
        error = None
        with console.capture() as console_capture, redirect_stdout(stdout_buffer):
            try:
                next_msg = next(command_iter)
            except StopIteration:
                completed = True
            except Exception as exc:  # pragma: no cover - passthrough
                error = exc

        outputs = _collect_command_outputs(
            stdout_buffer.getvalue(),
            console_capture.get(),
        )
        if outputs:
            _emit_json_command_output("\n".join(outputs))
        if error is not None:
            raise error
        if completed:
            return
        assert next_msg is not None
        yield next_msg


def as_command_output(msg: "Message") -> "Message":
    """Mark a message as command output the model should not answer."""
    return msg.replace(metadata={**(msg.metadata or {}), "command_output": True})


def handle_cmd(
    cmd: str,
    manager: "LogManager",
    *,
    from_user: bool = False,
    ask: "Callable[[ElicitationRequest], ElicitationResponse] | None" = None,
) -> Generator["Message", None, None]:
    """Handles a command.

    ``from_user`` means a person entered this command, so a tool call it makes
    directly counts as approved by them. A user-role message is not enough:
    subagent prompts and queued prompts can be written by a model.
    """
    cmd = cmd.lstrip("/")
    logger.debug(f"Executing command: {cmd}")
    # Slash-only input (e.g. "/") classifies as a command via
    # is_message_command but carries no command name. Fall back to an empty
    # name so it lands in the unknown-command path below instead of crashing
    # on empty-list unpacking.
    name, *args = [s for s in re.split(r"[\n\s]", cmd) if s] or [""]
    for msg in _run_cmd(name, args, cmd, manager, from_user=from_user, ask=ask):
        yield as_command_output(msg) if name in _INFO_COMMANDS else msg


def _run_cmd(
    name: str,
    args: list[str],
    cmd: str,
    manager: "LogManager",
    *,
    from_user: bool,
    ask: "Callable[[ElicitationRequest], ElicitationResponse] | None",
) -> Generator["Message", None, None]:
    from ..message import is_output_json  # fmt: skip

    # Split args off at the same whitespace that ended the name (incl. newline).
    name_and_args = re.split(r"\s", cmd.lstrip(), maxsplit=1)
    full_args = name_and_args[1] if len(name_and_args) > 1 else ""

    # Check if command is registered
    if name in _command_registry:
        if not _command_enabled_in_session(name):
            manager.undo(1, quiet=True)
            if name in _command_owners:
                msg = (
                    f"Command /{name} is unavailable because tool "
                    f"'{_command_owners[name]}' is not enabled in this session."
                )
            else:
                msg = (
                    f"Command /{name} is unavailable because its plugin "
                    "is not enabled in this session."
                )
            if is_output_json():
                _emit_json_command_output(msg)
            else:
                print(msg)
            return
        handler = _command_registry[name]
        ctx = CommandContext(args=args, full_args=full_args, manager=manager, ask=ask)
        if is_output_json():
            yield from _yield_json_command_output(handler, ctx)
            return
        yield from handler(ctx)
        return

    # Fallback to tool execution
    from ..tools import ToolUse  # fmt: skip

    tooluse = ToolUse(name, [], full_args, _human_approved=from_user)
    if tooluse.is_runnable:
        yield from tooluse.execute(log=manager.log, workspace=manager.workspace)
    else:
        manager.undo(1, quiet=True)
        msg = "Unknown command. Use /help to see available commands."
        if name in _OTHER_AGENT_COMMANDS:
            msg = f"Unknown command. {_OTHER_AGENT_COMMANDS[name]}"
        if is_output_json():
            _emit_json_command_output(msg)
        else:
            print(msg)


# Commands people type by habit from other agents, and what gptme does instead.
_OTHER_AGENT_COMMANDS = {
    "init": "gptme reads AGENTS.md, CLAUDE.md and Cursor rules at start; "
    "run `gptme-init` in a shell to create an AGENTS.md.",
    "resume": "Start gptme with `gptme --resume` for the last conversation "
    "here, or `gptme --name NAME` for another one.",
}


def get_commands_with_descriptions() -> list[tuple[str, str]]:
    """Get all registered commands with their descriptions.

    Returns a sorted list of (name, description) tuples for all registered commands.
    Uses action_descriptions for built-in commands, falls back to handler
    docstrings for dynamically registered commands.
    """
    from .meta import action_descriptions

    # Build a plain str->str lookup to avoid Literal key type constraints
    desc_lookup: dict[str, str] = {str(k): v for k, v in action_descriptions.items()}

    commands: list[tuple[str, str]] = []
    seen_handlers: set[int] = set()  # Track handler object IDs to skip aliases

    # Iterate a snapshot: another thread (e.g. a server conversation loading a
    # tool) may register commands concurrently, and mutating a dict while
    # looping over it raises RuntimeError.
    for name, handler in list(_command_registry.items()):
        if not _command_enabled_in_session(name):
            continue
        handler_id = id(handler)
        if handler_id in seen_handlers:
            continue
        seen_handlers.add(handler_id)

        if name in desc_lookup:
            commands.append((name, desc_lookup[name]))
        else:
            # Fall back to handler docstring
            doc = getattr(handler, "__doc__", None)
            if not doc:
                wrapped = getattr(handler, "__wrapped__", None)
                if wrapped:
                    doc = getattr(wrapped, "__doc__", None)
            desc = doc.strip().split("\n")[0] if doc else f"/{name} command"
            commands.append((name, desc))

    return sorted(commands, key=lambda x: x[0])


def get_user_commands() -> list[str]:
    """Returns user commands enabled in this session.

    Includes built-ins and tool-registered commands whose owning tool is
    loaded. Process-global registrations of disabled tools are omitted.
    """
    return [
        f"/{cmd}" for cmd in list(_command_registry) if _command_enabled_in_session(cmd)
    ]
