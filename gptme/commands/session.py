"""
Session management commands: log, undo, edit, rename, fork, delete, exit, restart, clear.
"""

import os
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..hooks.elicitation import ElicitationRequest, ElicitationResponse
    from ..logmanager import LogManager
    from ..message import Message

from .base import CommandContext, command


def _complete_log(partial: str, _prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete log command flags."""
    completions: list[tuple[str, str]] = []
    if partial.startswith("-") or not partial:
        if "--hidden".startswith(partial):
            completions.append(("--hidden", "Show hidden system messages"))
    return completions


@command("log", completer=_complete_log)
def cmd_log(ctx: CommandContext) -> None:
    """Show the conversation log."""
    ctx.manager.log.print(show_hidden="--hidden" in ctx.args)


def _complete_rename(partial: str, _prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete rename with suggestions."""
    completions: list[tuple[str, str]] = []
    if "auto".startswith(partial):
        completions.append(("auto", "Auto-generate name from conversation"))
    return completions


@command("rename", completer=_complete_rename)
def cmd_rename(ctx: CommandContext) -> None:
    """Rename the conversation."""
    # rename the conversation
    print("Renaming conversation")
    new_name = " ".join(ctx.args)
    if not new_name:
        new_name = input("New name (leave empty to auto-generate): ").strip()
    _rename(ctx.manager, new_name)


def _complete_fork(partial: str, _prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete fork with conversation name suggestions."""
    import time

    completions: list[tuple[str, str]] = []
    # Suggest a timestamped fork name
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    suggestion = f"fork-{timestamp}"
    if suggestion.startswith(partial) or not partial:
        completions.append((suggestion, "Timestamped fork name"))
    return completions


def _follow_fork(source: Path, dest: Path) -> None:
    """Move a terminal session working in ``source`` to the same place in ``dest``.

    Otherwise the fork would keep changing the original's files.
    """
    from ..util.workspace import _shell_var, get_workspace_cwd

    if get_workspace_cwd() is not None:
        return  # a server or subagent session: its workspace is fixed

    def in_fork(cwd: Path) -> Path | None:
        cwd, root = cwd.resolve(), source.resolve()
        if not cwd.is_relative_to(root):
            return None
        target = dest.resolve() / cwd.relative_to(root)
        return target if target.is_dir() else None

    process_cwd = in_fork(Path.cwd())
    if process_cwd:
        os.chdir(process_cwd)
    shell = _shell_var.get()
    # The shell can be somewhere else than the process.
    if shell and (shell_cwd := in_fork(shell.get_cwd())):
        shell.run(f"cd -- {shlex.quote(str(shell_cwd))}", output=False)


@command("fork", completer=_complete_fork)
def cmd_fork(ctx: CommandContext) -> None:
    """Fork the conversation."""
    from ..util.program_status import set_conversation  # fmt: skip

    # Every word, like /rename: a name may contain spaces
    new_name = " ".join(ctx.args) or input("New name: ").strip()
    source = ctx.manager.logdir
    try:
        ctx.manager.fork(new_name)
    except ValueError as exc:
        print(f"❌ {exc}")
        return
    except FileExistsError:
        print(f"❌ There is already a conversation named {new_name!r}")
        return
    # manager.fork() already switched: report the new ID even if following fails
    set_conversation(ctx.manager.logdir.name)
    _follow_fork(source, ctx.manager.logdir)
    print(f"✅ Forked conversation to: {ctx.manager.logdir}")


_DELETE_FORCE_FLAGS = ("--force", "-f")
_DELETE_PREFIXES = (*_DELETE_FORCE_FLAGS, "--")


def _complete_delete(partial: str, prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete conversation IDs for deletion."""
    from ..logmanager import list_conversations  # fmt: skip

    if prev_args and (len(prev_args) != 1 or prev_args[0] not in _DELETE_PREFIXES):
        return []
    if not prev_args and partial.startswith("-"):
        return [
            (prefix, description)
            for prefix, description in (
                ("--force", "Delete without confirmation"),
                ("-f", "Delete without confirmation"),
                ("--", "Treat the rest as the conversation ID"),
            )
            if prefix.startswith(partial)
        ]

    # Get recent conversations
    conversations = list_conversations(limit=20)
    return [
        (
            f"-- {conv.id}"
            if not prev_args and conv.id.split(maxsplit=1)[0] in _DELETE_PREFIXES
            else conv.id,
            conv.name or "",
        )
        for conv in conversations
        if conv.id
        and conv.id == conv.id.strip()
        and (
            conv.id.startswith(partial)
            or (conv.name or "").lower().startswith(partial.lower())
        )
    ]


def _is_current_conversation(logdir: "Path", conv_id: str) -> bool:
    """Whether ``conv_id`` names the active conversation's directory.

    Compares the directories, not just the names: on case-insensitive
    filesystems (macOS, Windows) 'My-Conv' names the same directory as
    'my-conv', and a symlinked alias points at it too.
    """
    if logdir.name == conv_id:
        return True
    from ..dirs import get_logs_dir
    from ..logmanager.conversations import _conversation_dir
    from ..util.conversation_ids import is_valid_conversation_lookup

    if not is_valid_conversation_lookup(conv_id):
        return False
    try:
        conv_dir = _conversation_dir(get_logs_dir(), conv_id)
        return conv_dir is not None and os.path.samefile(conv_dir, logdir)
    except OSError:
        return False


@command("delete", aliases=["rm"], completer=_complete_delete)
def cmd_delete(ctx: CommandContext) -> None:
    """Delete a conversation by ID.

    Usage:
        /delete           - List recent conversations with their IDs
        /delete <id>      - Delete the conversation with the given ID
        /delete --force <id> - Delete without confirmation (alias: -f)
        /delete -- <id>   - Treat the rest as the literal ID
    """
    from ..logmanager import delete_conversation, list_conversations  # fmt: skip

    # Consume at most one leading option. Keep all internal ID whitespace.
    conv_id = ctx.full_args.strip()
    first = conv_id.split(maxsplit=1)[0] if conv_id else ""
    force = first in _DELETE_FORCE_FLAGS
    if first in _DELETE_PREFIXES:
        conv_id = conv_id[len(first) :].lstrip()

    if not conv_id:
        # List conversations to help user find the ID
        conversations = list_conversations(limit=10)
        if not conversations:
            print("No conversations found.")
            return

        print("Recent conversations (use /delete <id> to delete):\n")
        for i, conv in enumerate(conversations, 1):
            # Mark current conversation
            is_current = ctx.manager.logdir.name == conv.id
            marker = " (current)" if is_current else ""
            print(f"  {i}. {conv.name} [id: {conv.id}]{marker}")
        print("\nNote: Cannot delete the current conversation.")
        return

    # Only accept a literal directory name: paths could resolve to another ID.
    if Path(conv_id).name != conv_id or conv_id == ".." or "\\" in conv_id:
        print("❌ Conversation ID must be a single path component.")
        return

    # Prevent deleting current conversation
    if _is_current_conversation(ctx.manager.logdir, conv_id):
        print("❌ Cannot delete the current conversation.")
        print("   Start a new conversation first, then delete this one.")
        return

    # Confirm deletion unless --force
    if not force:
        try:
            response = input(
                f"Delete conversation '{conv_id}'? This cannot be undone. [y/N] "
            )
        except EOFError:  # Ctrl-D, or nobody to ask (the TUI)
            print(f"Cancelled. To delete without asking: /delete --force {conv_id}")
            return
        except KeyboardInterrupt:
            print("Cancelled.")
            return
        confirmed = response.lower().strip() in ("y", "yes")
        if not confirmed:
            print("Cancelled.")
            return

    # Attempt deletion
    if delete_conversation(conv_id):
        print(f"✅ Deleted conversation: {conv_id}")
    else:
        print(f"❌ Conversation not found: {conv_id}")


@command("edit")
def cmd_edit(ctx: CommandContext) -> None:
    """Edit previous messages."""
    _edit(ctx.manager)


@command("undo")
def cmd_undo(ctx: CommandContext) -> None:
    """Undo the last action(s)."""
    from ..config.trust import sanitize_for_prompt  # fmt: skip
    from ..message import conversation_start, turn_messages  # fmt: skip

    # auto_undo already removed the '/undo' command itself
    # if int, undo n messages. Restrict to ASCII decimals: str.isdigit() is also
    # true for non-ASCII digits such as '²' or '३', where int() either raises or
    # silently reads a different count than the user wrote.
    arg = " ".join(ctx.args)
    if arg and not (arg.isascii() and arg.isdecimal()):
        # Guessing a count would remove messages nobody asked to remove
        print(
            f"Nothing undone: {sanitize_for_prompt(arg)!r} is not a number of "
            "messages. Usage: /undo [N]"
        )
        return
    n = int(arg) if arg else 1
    from ..util import file_history
    from ..util.content import is_message_command  # fmt: skip

    messages = ctx.manager.log.messages
    # What a command printed in the web UI is not a step to take back by itself.
    for i, m in enumerate(reversed(messages)):
        if i >= n:
            break
        if m.ui_only and (m.metadata or {}).get("command_output"):
            n += 1
    start = conversation_start(messages)
    if messages:
        if start == len(messages):
            print("Nothing to undo.")
            return
        n = min(n, len(messages) - start)
    cut = len(messages) - n
    # A list printed by /skills, /mcp, ... goes together with the command.
    if (
        0 < cut < len(messages)
        and (messages[cut].metadata or {}).get("command_output")
        and messages[cut - 1].role == "user"
        and is_message_command(messages[cut - 1].content)
    ):
        n += 1
        cut -= 1
    turns, partial = file_history.turns_of_tail(messages, n)
    # The turn whose later part goes: its messages, id, and where that part starts.
    part = (messages, partial[0], cut) if partial else None
    if ctx.manager.current_view and not any(
        file_history.starts_turn(m) for m in messages[: cut + 1]
    ):
        # Compaction dropped the start of that turn; only the full history has it.
        history = ctx.manager.history_log.messages
        away = file_history.turn_compacted_away(history, messages[cut:])
        # Turns without stored timestamps share an id; that one is offered already.
        if away and away[0] not in turns:
            part = (history, *away)
    ctx.manager.undo(n)
    # The chat loop waits for the user instead of answering what is last now.
    ctx.manager.undone_to = turn_messages(ctx.manager.log)
    # Making room for one take-back must not drop the others, nor the rest of a
    # partly undone turn, which is named below.
    offered = (*turns, part[1]) if part else tuple(turns)
    for turn in turns:
        notes = [
            "Not taken back, this command may have changed files: "
            f"{sanitize_for_prompt(command_line)}"
            for command_line in file_history.commands_in_turn(
                messages, turn, from_index=cut
            )
        ]
        notes += [
            f"Not taken back, no earlier version was kept: {sanitize_for_prompt(edit)}"
            for edit in file_history.edits_without_history(
                ctx.manager.logdir, messages, turn, from_index=cut
            )
        ]
        for note in notes:
            print(note)
        # The messages are gone already: one unreadable record must not hide the rest.
        try:
            _offer_take_back(
                ctx.manager.logdir, turn, keep=offered, ask=ctx.ask, notes=notes
            )
        except (OSError, ValueError) as e:
            print(
                "Could not take back all files of that turn: "
                f"{sanitize_for_prompt(str(e))}"
            )
    # Files go back only with the whole turn; a part would leave the
    # conversation saying a file was written that no longer is. Commands in the
    # removed part still ran, so they are named even though its files stay.
    if part:
        part_messages, part_turn, part_start = part
        for command_line in file_history.commands_in_turn(
            part_messages, part_turn, from_index=part_start
        ):
            print(
                "Not taken back, this command may have changed files: "
                f"{sanitize_for_prompt(command_line)}"
            )
        for edit in file_history.edits_without_history(
            ctx.manager.logdir, part_messages, part_turn, from_index=part_start
        ):
            print(
                "Not taken back, no earlier version was kept: "
                f"{sanitize_for_prompt(edit)}"
            )
        try:
            found = file_history.changes(ctx.manager.logdir, part_turn)
        except (OSError, ValueError) as e:
            found = None
            print(
                "Could not read which files that turn changed: "
                f"{sanitize_for_prompt(str(e))}"
            )
        if found and not partial:
            print(
                f"That turn changed {len(found.paths)} file(s), which stay as they "
                "are, because its start was compacted:"
            )
            for path in found.paths:
                print(f"  {sanitize_for_prompt(str(path))}")
        elif found and partial:
            print(
                f"The rest of that turn changed {len(found.paths)} file(s); "
                f"/undo {partial[1] - n} takes it back with its files."
            )


def _answer(question: str) -> str:
    """Ask in the terminal; Ctrl-C and Ctrl-D give an empty answer."""
    from ..util.prompt import prompt_alert

    try:
        return prompt_alert(question)
    except (KeyboardInterrupt, EOFError):
        return ""


def _agrees(question: str) -> bool:
    return _answer(question) in ("y", "yes")


# Per file; a longer diff would push the question and the file list off the screen.
_MAX_SHOWN_DIFF_LINES = 100
_MAX_SHOWN_DIFF_WIDTH = 500


def _differences(logdir: Path, turn: str, paths: list[Path]) -> str:
    """What taking ``paths`` back would lose: each file before the turn and now."""
    from ..config.trust import sanitize_for_prompt
    from ..util import file_history

    out: list[str] = []
    for path in paths:
        out.append(f"\n{sanitize_for_prompt(str(path))}")
        lines = file_history.diff_lines(logdir, turn, path)
        if lines is None:
            out.append("  cannot be shown (not text, too large, or not readable)")
        elif not lines:
            out.append("  the same lines (an empty file, or only line endings differ)")
        else:
            for line in lines[:_MAX_SHOWN_DIFF_LINES]:
                # A tab would be shown as \x09; the first character is the diff's own.
                shown = sanitize_for_prompt(line[:1] + line[1:].expandtabs(4))
                cut = " ..." if len(shown) > _MAX_SHOWN_DIFF_WIDTH else ""
                out.append(f"  {shown[:_MAX_SHOWN_DIFF_WIDTH]}{cut}")
            if len(lines) > _MAX_SHOWN_DIFF_LINES:
                out.append(f"  ... {len(lines) - _MAX_SHOWN_DIFF_LINES} more line(s)")
    return "\n".join(out)


def _offer_take_back(
    logdir: Path,
    turn: str,
    keep: tuple[str, ...] = (),
    ask: "Callable[[ElicitationRequest], ElicitationResponse] | None" = None,
    notes: "Sequence[str]" = (),
) -> None:
    """Name the files a turn changed and, with somebody at the keyboard, offer them back.

    ``keep`` are the turns this undo still offers; making room must not drop them.
    ``ask`` shows a question in a dialog instead of in the terminal. What was printed
    so far may not be on the screen then, so the dialog repeats ``notes``.
    """
    from ..config.trust import can_prompt, sanitize_for_prompt
    from ..hooks.elicitation import ElicitationRequest
    from ..util import file_history
    from ..util.interrupt import interruptible

    def shown(path: Path) -> str:
        # The model chose the name: no escape sequence or line break of its own.
        return sanitize_for_prompt(str(path))

    def agrees_in_dialog(question: str, details: str) -> bool:
        assert ask is not None
        answer = ask(
            ElicitationRequest(
                "confirmation", question, default=False, description=details
            )
        )
        return not answer.cancelled and answer.value == "yes"

    found = file_history.changes(logdir, turn)
    if found is None:
        return
    listing = [f"That turn changed {len(found.paths)} file(s):"]
    for path in found.changed + found.created:
        mark = " (changed since)" if path in found.changed_since else ""
        verb = "created" if path in found.created else "changed"
        listing.append(f"  {verb} {shown(path)}{mark}")
    listing += [
        f"  changed {shown(path)} (too large, its earlier version was not kept)"
        for path in found.not_kept
    ]
    print("\n".join(listing))
    if not found.changed and not found.created:
        return  # nothing to offer: no earlier version was kept
    # A server started from a terminal has a tty too, but nobody in the web UI
    # can answer there, and the command would hang.
    if ask is None and not can_prompt():
        print("Files were not taken back, because there is no terminal to ask in.")
        return
    offered = found.changed + found.created
    if ask is not None:
        # The dialog scrolls, so the differences are in it from the start.
        try:
            differences = _differences(logdir, turn, offered)
        except KeyboardInterrupt:  # comparing two large files can take long
            differences = "\nStopped comparing the files."
        details = "\n".join([*notes, *listing, differences])
        if not agrees_in_dialog("Take the files back too?", details):
            print("The files stay as they are.")
            return
    else:
        question = "Take the files back too? [y/N/d = show differences]"
        while (answer := _answer(question)) in ("d", "diff"):
            try:
                with interruptible():  # comparing two large files can take long
                    print(_differences(logdir, turn, offered) + "\n")
            except KeyboardInterrupt:
                print("\nStopped showing the differences.")
        if answer not in ("y", "yes"):
            return
    done = file_history.take_back(logdir, turn, keep=keep)
    print(f"Took back {len(done.changed) + len(done.created)} file(s).")
    for path in done.failed:
        print(f"  could not write back {shown(path)}; it was left as it is")
    if done.changed_since:
        names = [shown(p) for p in done.changed_since]
        if (
            agrees_in_dialog("Overwrite files changed since?", "\n".join(names))
            if ask is not None
            else _agrees(f"Changed since: {', '.join(names)}. Overwrite? [y/N]")
        ):
            forced = file_history.take_back(logdir, turn, force=True, keep=keep)
            print(f"Took back {len(forced.changed) + len(forced.created)} more.")
            for path in forced.failed:
                print(f"  could not write back {shown(path)}; it was left as it is")


@command("clear", aliases=["cls"])
def cmd_clear(ctx: CommandContext) -> None:
    """Clear the terminal screen."""
    # ANSI escape code to clear screen and move cursor to home position
    print("\033[2J\033[H", end="")


@command("exit")
def cmd_exit(ctx: CommandContext) -> None:
    """Exit the program."""
    from ..hooks import HookType, trigger_hook

    # Trigger session end hooks before exiting
    logdir = ctx.manager.logdir
    for msg in trigger_hook(HookType.SESSION_END, logdir=logdir, manager=ctx.manager):
        ctx.manager.append(msg)
    ctx.manager.write()

    sys.exit(0)


def _complete_restart(partial: str, prev_args: list[str]) -> list[tuple[str, str]]:
    from ..tools.restart import complete_restart

    return complete_restart(partial, prev_args)


@command("restart", completer=_complete_restart)
def cmd_restart(ctx: CommandContext) -> None:
    """Restart gptme, or reopen this conversation in another interface.

    Usage: /restart [cli|tui|web]

    Without an argument, restarts the current process. Useful for:
    - Applying configuration changes that require a restart
    - Reloading tools after code modifications
    - Recovering from state issues

    `/restart tui` reopens the conversation in gptme-tui, `/restart cli` in
    the plain CLI, and `/restart web` closes this session and opens the
    conversation in the web UI of a running gptme-server.
    """
    from ..tools.restart import (
        RestartError,
        _do_restart,
        check_interface_available,
        open_web,
        parse_restart_target,
        prepare_web_switch,
    )
    from ..util.prompt import prompt_alert

    conversation_name = ctx.manager.logdir.name
    # check the target is usable before asking, so a failure changes nothing
    try:
        target = parse_restart_target(ctx.args)
        web_url = None
        if target == "web":
            web_url = prepare_web_switch(conversation_name)
        elif target == "tui":
            check_interface_available(target)
    except RestartError as e:
        print(e)
        return

    question = {
        None: "Restart gptme? This will exit and restart the process.",
        "cli": "Restart this conversation in the CLI?",
        "tui": "Restart this conversation in the TUI (gptme-tui)?",
        "web": "Exit and open this conversation in the web UI?",
    }[target]
    response = prompt_alert(f"{question} [y/N]")
    confirmed = response in ("y", "yes")
    if not confirmed:
        print("Restart cancelled.")
        return

    # This session ends here, as with /exit: for a restart the new process
    # replaces this one, and for the web target the web UI takes over the
    # conversation. Either way run SESSION_END hooks first, like the TUI does,
    # so session-scoped cleanup (persistent shell, orphaned subagents, cost
    # summary) is not lost on the handover.
    from ..hooks import HookType, trigger_hook

    for msg in trigger_hook(
        HookType.SESSION_END, logdir=ctx.manager.logdir, manager=ctx.manager
    ):
        ctx.manager.append(msg)
    ctx.manager.write(sync=True)

    if target == "web":
        assert web_url is not None
        open_web(web_url)  # releases the conversation lock first
        sys.exit(0)

    program = "gptme-tui" if target == "tui" else "gptme"
    print(f"Restarting {program} with conversation: {conversation_name}")

    # Perform the restart
    try:
        _do_restart(conversation_name, target=target, source="cli")
    except RestartError as e:
        print(e)


def _edit(manager: "LogManager") -> None:
    """Edit messages in editor."""
    from ..message import msgs_to_toml  # fmt: skip

    # generate editable toml of all messages
    res = _edit_until_valid(msgs_to_toml(reversed(manager.log)))
    if res is None:
        print("Edit discarded; conversation unchanged.")
        return
    manager.edit(list(reversed(res)))
    print("Applied edited messages, write /log to see the result")


def _edit_until_valid(text: str) -> list["Message"] | None:
    """Edit TOML until it parses, or discard the edit on cancellation."""
    from ..message import toml_to_msgs
    from ..util.prompt import prompt_alert
    from ..util.useredit import edit_text_with_editor

    while True:
        try:
            text = edit_text_with_editor(text, "toml")
        except (KeyboardInterrupt, EOFError):
            return None
        except OSError as e:
            print(f"Can't edit: {e}")
            return None
        except RuntimeError as e:  # also how vim cancels (:cq)
            print(e)
            return None
        try:
            return toml_to_msgs(text)
        except Exception as e:
            print(f"\nFailed to parse TOML: {e}")
        try:
            if prompt_alert("Retry edit? [Y/n]") not in ("", "y", "yes"):
                return None
        except (KeyboardInterrupt, EOFError):
            return None


def _rename(manager: "LogManager", new_name: str) -> None:
    """Rename a conversation."""
    from ..config import ChatConfig  # fmt: skip
    from ..config.chat import chat_config_lock  # fmt: skip
    from ..config.title import TitleConflictError, TitleOrigin  # fmt: skip
    from ..logmanager import prepare_messages  # fmt: skip
    from ..util.auto_naming import generate_llm_name  # fmt: skip

    origin: TitleOrigin = "manual"
    revision = None
    if new_name in ["", "auto"]:
        origin = "auto"
        revision = ChatConfig.from_logdir(manager.logdir).title.revision
        msgs = prepare_messages(manager.log.messages)[1:]  # skip system message
        new_name = generate_llm_name(msgs)
        if " " in new_name:
            raise ValueError(f"Generated name contains spaces: '{new_name}'")
        print(f"Generated name: {new_name}")
        if sys.stdin.isatty():
            from ..util.prompt import prompt_alert

            response = prompt_alert("Confirm? [y/N]")
            confirmed = response in ("y", "yes")
        else:
            # Non-interactive mode - auto-approve
            confirmed = True
        if not confirmed:
            print("Aborting")
            return

    # Load or create chat config and update the name
    with chat_config_lock(manager.logdir):
        chat_config = ChatConfig.from_logdir(manager.logdir)
        try:
            chat_config.title.require(revision)
        except TitleConflictError as e:
            print(f"Not renamed: {e}")
            return
        # Asking for a name, or confirming a generated one, is a choice: pin it.
        chat_config.set_title(new_name, origin=origin, pinned=True)
        chat_config.save()

    print(f"Renamed conversation to: {new_name}")
