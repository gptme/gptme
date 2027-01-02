"""
You can use the tmux tool to run long-lived and/or interactive applications in a tmux session. Requires tmux to be installed.

This tool is suitable to run long-running commands or interactive applications that require user input.
Examples of such commands: ``npm run dev``, ``python3 server.py``, ``python3 train.py``, etc.
It allows for inspecting pane contents and sending input.
"""

import functools
import logging
import re
import shlex
import shutil
import subprocess
import threading
import time
from collections.abc import Generator
from pathlib import Path
from time import sleep

from ..hooks import ConfirmAction, get_confirmation
from ..hooks.confirm import decline_messages
from ..message import Message
from ..sandbox import sandbox_enabled_from_env
from ..util.context import md_codeblock
from ..util.output_storage import save_large_output
from ..util.workspace import current_workspace
from .base import (
    Parameter,
    ToolSpec,
    ToolUse,
)

logger = logging.getLogger(__name__)

# Default truncation settings for pane output
# These can be adjusted via function parameters if needed
DEFAULT_PRE_LINES = 50  # Lines to show at start
DEFAULT_POST_LINES = (
    150  # Lines to show at end (more recent output is usually more relevant)
)
MAX_OUTPUT_LINES = 200  # Total max lines before truncation kicks in
# Character bound on the inline preview. Line truncation alone does not bound
# size: native panes (``%N``) can be arbitrarily wide and ``capture-pane`` lines
# are not wrapped to a fixed width. 200 lines of a 120-column session is ~24k.
MAX_OUTPUT_CHARS = 40_000


def _conversation_logdir() -> Path | None:
    """The active conversation's log directory, if any."""
    try:
        from ..logmanager import LogManager

        manager = LogManager.get_current_log()
    except Exception:  # pragma: no cover - defensive; never block pane output
        return None
    return manager.logdir if manager and manager.logdir else None


def _redact_pane_output(content: str) -> str:
    """Apply the shell's credential-redaction policy to pane text.

    The saved capture and the inline preview both derive from the returned
    text, so a ``cat .env`` in a pane is not written to ``tool-outputs/`` or
    shown unredacted. Same switch and heuristic as shell output
    (``GPTME_SHELL_REDACT_SECRETS``); this is not a general secret scanner.
    """
    from ..config import get_config
    from ..util.redact import redact_secret_values_from_output

    if not get_config().get_env_bool("GPTME_SHELL_REDACT_SECRETS", True):
        return content
    return redact_secret_values_from_output(content)[0]


def _truncate_output(
    content: str,
    pre_lines: int = DEFAULT_PRE_LINES,
    post_lines: int = DEFAULT_POST_LINES,
    logdir: Path | None = None,
    context: str | None = None,
    max_chars: int = MAX_OUTPUT_CHARS,
) -> str:
    """Bound pane output to prevent context overflow.

    Keeps ``pre_lines`` head and ``post_lines`` tail lines, then bounds the
    retained pane content to ``max_chars`` characters. The truncation marker
    (which can name the saved file) is added on top of that bound, so the
    returned string can exceed ``max_chars`` by the marker length. When
    anything is omitted, the full captured text
    (after the shell's credential redaction, ``GPTME_SHELL_REDACT_SECRETS``)
    is saved under the conversation's ``tool-outputs/tmux/`` and the marker
    names the file. The saved file is the pane scrollback tmux still held at
    capture time; history beyond tmux's ``history-limit`` was never captured.

    Args:
        content: The full output content
        pre_lines: Number of lines to keep at the start
        post_lines: Number of lines to keep at the end
        logdir: Conversation directory to save full output under; defaults to
            the active conversation. Without one, nothing is saved.
        context: Context string for saved file (e.g., "inspect-pane gptme_1")
        max_chars: Character bound on retained pane content (marker excluded)

    Returns:
        Truncated content with message about truncation, or original if short enough
    """
    content = _redact_pane_output(content)
    lines = content.split("\n")
    total_lines = len(lines)
    over_lines = total_lines > pre_lines + post_lines
    if not over_lines and len(content) <= max_chars:
        return content

    if logdir is None:
        logdir = _conversation_logdir()
    saved_path = None
    if logdir:
        try:
            _, saved_path = save_large_output(
                content=content,
                logdir=logdir,
                output_type="tmux",
                command_info=context,
            )
        except Exception as e:  # saving is best-effort; the bound still applies
            logger.warning("Could not save full tmux output: %s", e)

    saved_note = (
        f", full captured scrollback saved to {saved_path}" if saved_path else ""
    )

    if over_lines:
        head, tail = lines[:pre_lines], lines[-post_lines:] if post_lines else []
        omitted = total_lines - len(head) - len(tail)
        marker = f"... ({omitted} lines truncated{saved_note}) ..."
        preview = "\n".join(head + [marker] + tail)
        if len(preview) <= max_chars:
            return preview
        if len("\n".join(head + tail)) <= max_chars:  # only the marker tipped it over
            return preview
        # Bound each region separately: joining them before slicing would make
        # distant lines appear consecutive when one region is short.
        head_text, tail_text = "\n".join(head), "\n".join(tail)
        prefix = f"{omitted} lines and "
    else:
        head_text = tail_text = content
        prefix = ""

    head_chars = max_chars // 4
    tail_chars = max_chars - head_chars
    kept_head = head_text[:head_chars]
    kept_tail = tail_text[-tail_chars:] if tail_chars else ""
    retained_length = len(head_text) + len(tail_text) if over_lines else len(content)
    omitted_chars = retained_length - len(kept_head) - len(kept_tail)
    marker = f"... ({prefix}{omitted_chars} characters truncated{saved_note}) ..."
    return f"{kept_head}\n{marker}\n{kept_tail}"


# Examples of identifiers:
#   session: gptme_0
#   window: gptme_0:0
#   pane: gptme_0:0.0


def _require_unsandboxed() -> None:
    """Host tmux sessions and their server environment are not sandboxed."""
    if sandbox_enabled_from_env():
        raise RuntimeError(
            "tmux is disabled while GPTME_SANDBOX is enabled; use the shell tool instead."
        )


def _run_tmux_command(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a tmux command with consistent logging and error handling."""
    _require_unsandboxed()
    print(" ".join(cmd))
    result = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    print(result.stdout, result.stderr)
    return result


def _run_tmux_command_with_retry(
    cmd: list[str], retries: int = 10, delay: float = 0.1
) -> subprocess.CompletedProcess:
    """Retry follow-up tmux commands while a new session target becomes ready."""
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(retries):
        try:
            return _run_tmux_command(cmd)
        except subprocess.CalledProcessError as error:
            last_error = error
            if attempt == retries - 1:
                raise
            sleep(delay)

    assert last_error is not None
    raise last_error


def get_sessions() -> list[str]:
    _require_unsandboxed()
    try:
        output = subprocess.run(
            ["tmux", "has"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        logger.warning("tmux has timed out")
        return []
    if output.returncode != 0:
        return []
    try:
        output = subprocess.run(
            ["tmux", "list-sessions"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        logger.warning("tmux list-sessions timed out")
        return []
    if output.returncode != 0:
        logger.warning(
            f"tmux list-sessions failed (rc={output.returncode}): {output.stderr.strip()}"
        )
        return []
    return [session.split(":")[0] for session in output.stdout.split("\n") if session]


def _exact_target(target: str) -> str:
    """Make a session target match that session name only.

    tmux resolves ``-t gptme_1`` by prefix when no such session exists, so it
    would act on ``gptme_10``. ``=`` disables that; pane commands also need the
    ``:`` to read a bare name as a session. A session name can hold neither ``:``
    nor ``.``, so ``name.1`` is a pane of that session.
    """
    if not re.match(r"\w", target):
        # IDs (%5, @2, $1), relative targets (:1, .1, {last}) and exact ones
        # have no name to complete.
        return target
    if ":" in target:
        return f"={target}"
    name, dot, pane = target.partition(".")
    return f"={name}:{dot}{pane}"


class _PaneUnreadable(Exception):
    """tmux refused to read a pane, usually because its session has ended."""


class _PaneTimeout(_PaneUnreadable):
    """tmux took too long to answer; the pane may well still be there."""


def _capture_pane(pane_id: str) -> str:
    """Capture the content of a tmux pane including scrollback history.

    Raises:
        _PaneUnreadable: with tmux's reason, so a missing pane is not taken for
            an empty one.
    """
    _require_unsandboxed()
    try:
        result = subprocess.run(
            # -p: print to stdout
            # -J: join soft-wrapped lines so credential redaction sees full values
            # -S -: start from beginning of scrollback
            # -E -: end at bottom of scrollback
            [
                "tmux",
                "capture-pane",
                "-p",
                "-J",
                "-S",
                "-",
                "-E",
                "-",
                "-t",
                _exact_target(pane_id),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired as e:
        logger.warning(f"tmux capture-pane timed out for pane {pane_id}")
        raise _PaneTimeout("tmux timed out") from e
    if result.returncode != 0:
        raise _PaneUnreadable(
            result.stderr.strip() or f"tmux exited with code {result.returncode}"
        )
    # Strip trailing whitespace but preserve content
    return result.stdout.rstrip()


# decorator for lock
# Lock for new_session to avoid race conditions when creating sessions concurrently
_new_session_lock = threading.Lock()


def flock(lock):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with lock:
                return func(*args, **kwargs)

        return wrapper

    return decorator


# @flock to avoid race conditions when creating new sessions concurrently
# as can happen in tests, causing flakiness
@flock(_new_session_lock)
def new_session(command: str) -> Message:
    # Match the directory used by the new-session guardrail, independently of
    # the process cwd or an already-running tmux server's default directory.
    # tmux expands -c as a format; double literal hashes before parsing argv.
    directory = _escape_tmux_semicolon(str(current_workspace()).replace("#", "##"))
    # Retry loop to handle race conditions where session already exists
    max_retries = 5
    session_id = ""
    for attempt in range(max_retries):
        _max_session_id = 0
        for session in get_sessions():
            # Only parse sessions matching exact pattern "gptme_N" (not gptme_gw0_*, gptme_test_*, etc.)
            if session.startswith("gptme_"):
                parts = session.split("_")
                if len(parts) == 2 and parts[1].isdigit():
                    _max_session_id = max(_max_session_id, int(parts[1]))
        # Add attempt offset to avoid collision on retry
        session_id = f"gptme_{_max_session_id + 1 + attempt}"
        try:
            cmd = [
                "tmux",
                "new-session",
                "-d",
                "-s",
                session_id,
                "-c",
                directory,
                "bash",
            ]
            _run_tmux_command(cmd)
            break  # Success, exit retry loop
        except subprocess.TimeoutExpired:
            raise  # Timeout is not a session name collision, propagate immediately
        except subprocess.CalledProcessError:
            if attempt == max_retries - 1:
                raise  # Re-raise on last attempt
            # Session might already exist (race condition), retry with higher ID
            sleep(0.1)  # Brief delay before retry
            continue

    # set session size
    target = _exact_target(session_id)
    cmd = ["tmux", "resize-window", "-t", target, "-x", "120", "-y", "40"]
    _run_tmux_command_with_retry(cmd)

    cmd = ["tmux", "send-keys", "-t", target, command, "Enter"]
    _run_tmux_command_with_retry(cmd)

    # sleep 1s and capture output
    sleep(1)
    stripped_command = command.strip("'")
    try:
        output = _capture_pane(session_id)
    except _PaneUnreadable as e:
        return Message(
            "system",
            f"Ran `{stripped_command}` in session {session_id}, "
            f"but its output can't be read: {e}",
        )
    # Truncate output if too long
    truncated_output = _truncate_output(
        output,
        context=f"new-session {command[:50]}",
    )
    return Message(
        "system",
        f"Running `{stripped_command}` in session {session_id}.\n{md_codeblock('output', truncated_output)}",
    )


def _parse_send_keys(keys: str) -> list[str]:
    """Decode the literal key arguments passed to tmux, including quoting."""
    try:
        return shlex.split(keys)
    except ValueError:
        return [keys]


def _escape_tmux_semicolon(arg: str) -> str:
    """Make a trailing ``;`` literal: tmux treats an argv element ending in an
    unescaped ``;`` (including a bare ``;``) as a command separator, so
    ``send-keys x ';' run-shell ...`` would run a second tmux command outside
    the inspected key text."""
    if arg.endswith(";"):
        return arg[:-1] + "\\;"
    return arg


def get_tmux_key_text(keys: str) -> str:
    """Return typed text for literal-input policy checks, not terminal emulation.

    tmux concatenates argument text without spaces. Common submission/whitespace
    keys are decoded; arbitrary control keys and existing pane state are outside
    this stateless policy's scope.
    """
    # tmux matches key names case-insensitively (``space``, ``ENTER``, ``c-m``).
    special = {
        "enter": "\n",
        "return": "\n",
        "c-m": "\n",
        "c-j": "\n",
        "space": " ",
        "tab": "\t",
        "c-i": "\t",
    }
    return "".join(special.get(key.lower(), key) for key in _parse_send_keys(keys))


def get_tmux_pane_cwd(pane_id: str) -> Path | None:
    """Read the target's directory without reading its contents or running keys.

    Match ``send_keys`` shorthand and restrict native IDs to our namespace.
    A disappearing pane or unavailable server has no observable directory.
    """
    _require_unsandboxed()
    if not (
        pane_id.startswith("%") and pane_id[1:].isdigit()
    ) and not pane_id.startswith("gptme_"):
        pane_id = f"gptme_{pane_id}"
    try:
        result = subprocess.run(
            [
                "tmux",
                "display-message",
                "-p",
                "-t",
                _exact_target(pane_id),
                "#{session_name}\t#{pane_current_path}",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    owner, separator, directory = result.stdout.rstrip("\n").partition("\t")
    if result.returncode or not separator or not owner.startswith("gptme_"):
        return None
    path = Path(directory)
    return path if path.is_absolute() else None


def send_keys(pane_id: str, keys: str) -> Message:
    _require_unsandboxed()
    if pane_id.startswith("%") and pane_id[1:].isdigit():
        # Native pane IDs cannot be prefixed. Check ownership before accepting
        # them so this shorthand does not grant access to unrelated sessions.
        try:
            owner = subprocess.run(
                ["tmux", "display-message", "-p", "-t", pane_id, "#{session_name}"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            return Message(
                "system", f"Failed to send keys to tmux pane `{pane_id}`: timed out"
            )
        if owner.returncode != 0:
            return Message(
                "system", f"Failed to find tmux pane `{pane_id}`: {owner.stderr}"
            )
        if not owner.stdout.strip().startswith("gptme_"):
            return Message(
                "system",
                f"Failed to send keys to tmux pane `{pane_id}`: outside the gptme_ session namespace",
            )
    elif not pane_id.startswith("gptme_"):
        pane_id = f"gptme_{pane_id}"
    # Shared with the policy accessor so quoting is decoded identically.
    key_args = [_escape_tmux_semicolon(a) for a in _parse_send_keys(keys)]
    try:
        result = subprocess.run(
            # "--" keeps key text like "-N" typed, not parsed as tmux options,
            # matching what the policy accessor sees.
            ["tmux", "send-keys", "-t", _exact_target(pane_id), "--", *key_args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return Message(
            "system", f"Failed to send keys to tmux pane `{pane_id}`: timed out"
        )
    if result.returncode != 0:
        return Message(
            "system", f"Failed to send keys to tmux pane `{pane_id}`: {result.stderr}"
        )
    sleep(1)
    try:
        output = _capture_pane(pane_id)
    except _PaneUnreadable as e:
        return Message(
            "system",
            f"Sent '{keys}' to pane `{pane_id}`, but its output can't be read: {e}",
        )
    # Truncate output if too long
    truncated_output = _truncate_output(
        output,
        context=f"send-keys {pane_id}",
    )
    return Message(
        "system",
        f"Sent '{keys}' to pane `{pane_id}`\n{md_codeblock('output', truncated_output)}",
    )


def inspect_pane(pane_id: str, logdir: Path | None = None) -> Message:
    """Inspect the content of a tmux pane.

    Args:
        pane_id: The tmux pane ID to inspect
        logdir: Conversation directory to save full output under if truncated;
            defaults to the active conversation

    Returns:
        Message with pane content (truncated if too long)
    """
    if not (
        pane_id.startswith("%") and pane_id[1:].isdigit()
    ) and not pane_id.startswith("gptme_"):
        pane_id = f"gptme_{pane_id}"
    try:
        content = _capture_pane(pane_id)
    except _PaneUnreadable as e:
        return Message("system", f"Failed to inspect tmux pane `{pane_id}`: {e}")

    # Truncate if content is too long to prevent context overflow
    truncated = _truncate_output(
        content,
        logdir=logdir,
        context=f"inspect-pane {pane_id}",
    )

    return Message(
        "system",
        f"""Pane content:
{ToolUse("output", [], truncated).to_output()}""",
    )


def kill_session(session_id: str) -> Message:
    _require_unsandboxed()
    if not session_id.startswith("gptme_"):
        session_id = f"gptme_{session_id}"
    try:
        result = subprocess.run(
            ["tmux", "kill-session", "-t", _exact_target(session_id)],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        return Message(
            "system",
            f"Failed to kill tmux session with ID {session_id}: timed out",
        )
    if result.returncode != 0:
        return Message(
            "system",
            f"Failed to kill tmux session with ID {session_id}: {result.stderr}",
        )
    return Message("system", f"Killed tmux session with ID {session_id}")


def list_sessions() -> Message:
    sessions = get_sessions()
    return Message("system", f"Active tmux sessions: {sessions}")


def wait_for_output(
    session_id: str,
    timeout: int = 60,
    stable_time: int = 3,
    logdir: Path | None = None,
) -> Message:
    """Wait for command output to stabilize in a tmux session.

    Monitors the pane output and waits until it remains unchanged for
    `stable_time` seconds, or until `timeout` is reached.

    Args:
        session_id: The tmux session ID to monitor
        timeout: Maximum time to wait in seconds (default: 60)
        stable_time: Seconds of unchanged output to consider stable (default: 3)

    Returns:
        Message with the final output and status
    """
    if not session_id.startswith("gptme_"):
        session_id = f"gptme_{session_id}"

    start_time = time.time()
    last_output: str | None = None  # None means no output captured yet
    last_change_time = start_time
    poll_interval = 0.5  # Poll more frequently for responsiveness

    while True:
        elapsed = time.time() - start_time
        try:
            current_output = _capture_pane(session_id)
        except _PaneTimeout as e:
            # Nothing was read, so this is neither new output nor a stable one.
            last_change_time = time.time()
            elapsed = last_change_time - start_time
            if elapsed < timeout:
                sleep(poll_interval)
                continue
            seen = (
                "nothing was read"
                if last_output is None
                else "last output seen:\n"
                + md_codeblock(
                    "output",
                    _truncate_output(
                        last_output,
                        context=f"wait {session_id} (timeout)",
                        logdir=logdir,
                    ),
                )
            )
            return Message(
                "system",
                f"Failed to read tmux session `{session_id}` within {timeout}s "
                f"({e}); {seen}",
            )
        except _PaneUnreadable as e:
            if last_output is None:
                return Message(
                    "system", f"Failed to read tmux session `{session_id}`: {e}"
                )
            truncated_output = _truncate_output(
                last_output,
                context=f"wait {session_id} (ended)",
                logdir=logdir,
            )
            return Message(
                "system",
                f"Session `{session_id}` can no longer be read after {elapsed:.1f}s; "
                f"it may have ended: {e}\nLast output seen:\n"
                f"{md_codeblock('output', truncated_output)}",
            )

        # Check if output changed (comparing stripped content)
        if last_output is None or current_output != last_output:
            last_output = current_output
            last_change_time = time.time()

        # Check if output has been stable long enough
        # Only declare stable if we have meaningful output (not just empty/whitespace)
        stable_duration = time.time() - last_change_time
        if stable_duration >= stable_time:
            # Truncate output if too long
            truncated_output = _truncate_output(
                current_output,
                context=f"wait {session_id}",
                logdir=logdir,
            )
            return Message(
                "system",
                f"Session `{session_id}` output stabilized after {elapsed:.1f}s "
                f"(stable for {stable_duration:.1f}s).\n"
                f"{md_codeblock('output', truncated_output)}",
            )

        # Check timeout
        if elapsed >= timeout:
            # Truncate output if too long
            truncated_output = _truncate_output(
                current_output,
                context=f"wait {session_id} (timeout)",
                logdir=logdir,
            )
            return Message(
                "system",
                f"Session `{session_id}` timed out after {timeout}s "
                f"(output still changing).\n"
                f"{md_codeblock('output', truncated_output)}\n"
                f"Session still active. Use `kill-session {session_id}` to terminate "
                f"or `send-keys {session_id} C-c` to interrupt.",
            )

        # Poll at configured interval
        sleep(poll_interval)


def _split_tmux_commands(cmd: str) -> list[str]:
    """Split tmux batches, treating each new-session Bash unit as opaque.

    Top-level semicolons/newlines remain tmux separators, not implicit shell
    continuations. Use a shell compound (e.g. parentheses) for a shell sequence.
    Other verbs, especially send-keys, retain their literal quoting rules.
    """
    commands = []
    current = []
    in_quotes = False
    quote_char = None
    escaped = False
    in_comment = False
    at_word_start = True
    command_word: list[str] = []
    command_word_done = False
    is_shell_command = False
    source = cmd.encode("utf-8")
    byte_offset = 0
    shell_end = 0

    for char in cmd:
        start_byte = byte_offset
        byte_offset += len(char.encode("utf-8"))
        if start_byte < shell_end:
            current.append(char)
            if byte_offset == shell_end:
                # Resume comment detection at the parsed unit's boundary:
                # ')' ends a word, but a command/substitution suffix may not.
                at_word_start = char.isspace() or char in ";|&()<>"
            continue
        if not command_word_done:
            if char.isspace() and command_word:
                command_word_done = True
                is_shell_command = "".join(command_word) == "new-session"
                # A newline/separator before any shell argument is still a
                # tmux boundary, not permission to consume the following verb.
                suffix = source[start_byte:].lstrip(b" \t\r")
                if is_shell_command and suffix and suffix[:1] not in (b"\n", b";"):
                    # Only parse the shell suffix: preceding/following send-keys
                    # payloads are not Bash. A top-level node owns all internal
                    # separators, including heredoc bodies and nested compounds.
                    from .shell import _parse_bash

                    root = _parse_bash(source[start_byte:])
                    if root.named_children:
                        node = root.named_children[0]
                        if node.type == "ERROR" and node.children:
                            # A later literal send-keys payload can make the
                            # parser wrap an otherwise complete first unit in
                            # ERROR. Recover only a clean leading child ending
                            # at an explicit batch separator, never a child from
                            # inside an unfinished compound.
                            first = node.children[0]
                            boundary = first.next_sibling
                            if (
                                first.is_named
                                and not first.has_error
                                and first.start_byte == node.start_byte
                                and boundary is not None
                                and (
                                    boundary.type == ";"
                                    or b"\n"
                                    in source[
                                        start_byte + first.end_byte : start_byte
                                        + boundary.start_byte
                                    ].replace(b"\\\n", b"")
                                )
                            ):
                                node = first
                        # Recovery can detach an unfinished heredoc from its
                        # command as a sibling ERROR, leaving `cat` apparently
                        # valid. Never dispatch that truncated prefix.
                        following = node.next_sibling
                        detached_error = (
                            following is not None
                            and following.type == "ERROR"
                            and not source[
                                start_byte + node.end_byte : start_byte
                                + following.start_byte
                            ].strip()
                        )
                        if node.has_error or node.type == "ERROR" or detached_error:
                            raise ValueError(
                                "Incomplete or unsupported new-session shell syntax"
                            )
                        nodes = [node]
                        suffix = source[start_byte:]
                        while nodes:
                            child = nodes.pop()
                            if child.type == "heredoc_end":
                                # The grammar accepts `EOF; verb` or ` EOF` as
                                # a terminator. Bash requires the delimiter to
                                # occupy its physical line (only <<- strips tabs).
                                line_start = (
                                    suffix.rfind(b"\n", 0, child.start_byte) + 1
                                )
                                line_end = suffix.find(b"\n", child.end_byte)
                                if line_end == -1:
                                    line_end = len(suffix)
                                prefix = suffix[line_start : child.start_byte]
                                parent = child.parent
                                strip_tabs = (
                                    parent is not None
                                    and suffix[
                                        parent.start_byte : parent.start_byte + 3
                                    ]
                                    == b"<<-"
                                )
                                if (
                                    prefix.strip(b"\t") if strip_tabs else prefix
                                ) or suffix[child.end_byte : line_end]:
                                    raise ValueError("Invalid heredoc terminator line")
                            nodes.extend(child.named_children)
                        shell_end = start_byte + node.end_byte
                        current.append(char)
                        continue
            elif not char.isspace():
                command_word.append(char)
        if in_comment and char != "\n":
            current.append(char)
            continue
        if char == "\n":
            in_comment = False
        if escaped:
            escaped = False
            # Literal tmux keys such as C-\\ retain their fallback at a batch
            # newline. Shell commands still support backslash-newline joining.
            if char != "\n" or in_quotes or is_shell_command:
                current.append(char)
                at_word_start = False
                continue
        if char == "\\" and quote_char != "'":
            # Preserve escapes for send_keys' shlex parsing or new_session's shell.
            current.append(char)
            escaped = True
            continue

        if char == "#" and not in_quotes and is_shell_command and at_word_start:
            # Only new-session forwards shell syntax; send-keys treats # literally.
            in_comment = True
            current.append(char)
        elif char in ["'", '"']:
            if not in_quotes:
                in_quotes = True
                quote_char = char
            elif quote_char == char:
                in_quotes = False
                quote_char = None
            current.append(char)
        elif char in "\n;" and not in_quotes:
            if current:
                text = "".join(current)
                commands.append(text.lstrip() if is_shell_command else text.strip())
                current = []
            command_word = []
            command_word_done = False
            is_shell_command = False
        else:
            current.append(char)

        at_word_start = not in_quotes and (char.isspace() or char in ";|&()<>")

    # Preserve send_keys' literal fallback for unmatched quotes and trailing
    # backslashes (e.g. C-\\), but validate every shell unit before any dispatch.
    if current:
        text = "".join(current)
        commands.append(text.lstrip() if is_shell_command else text.strip())

    for command in commands:
        parts = command.split(maxsplit=1)
        if len(parts) == 2 and parts[0] == "new-session":
            bash = shutil.which("bash")
            if bash is None:
                raise ValueError(
                    "Cannot validate new-session shell syntax: Bash unavailable"
                )
            try:
                result = subprocess.run(
                    [bash, "-n"],
                    input=parts[1],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise ValueError(
                    f"Cannot validate new-session shell syntax: {exc}"
                ) from exc
            # Bash returns zero for unterminated heredocs with an EOF warning.
            # Unlike shell.split_commands, tmux must not send an incomplete unit
            # and then interpret the remaining body as separate tool commands.
            if result.returncode or result.stderr:
                raise ValueError(
                    result.stderr.strip() or "Invalid new-session shell syntax"
                )
    return commands


def _tmux_call_text(
    code: str | None, args: list[str] | None, kwargs: dict[str, str] | None
) -> str:
    """The tmux command batch of a call, from either input shape."""
    if code is not None and args is not None:
        # Trailing spaces can invalidate a heredoc terminator; keep the source
        # intact until shell boundaries have been validated.
        return code
    if kwargs is not None:
        return kwargs.get("command", "")
    return ""


def get_tmux_operations(tool_use: ToolUse) -> list[tuple[str, str]] | None:
    """Public structured input of a ``tmux`` call, for policy hooks.

    Returns the call's operations in order as ``(verb, arguments)`` pairs,
    split exactly as execution splits them (``new-session``'s arguments are the
    shell command it starts; ``send-keys``' are ``"<pane> <keys>"``). Returns
    ``None`` when ``tool_use`` is not a ``tmux`` call and ``[]`` for a batch
    the tool rejects before running anything.
    """
    if tool_use.tool != "tmux":
        return None
    try:
        commands = _split_tmux_commands(
            _tmux_call_text(tool_use.content, tool_use.args, tool_use.kwargs)
        )
    except ValueError:
        return []
    operations = []
    for command in commands:
        parts = command.split(maxsplit=1)
        if parts:
            operations.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return operations


def execute_tmux(
    code: str | None,
    args: list[str] | None,
    kwargs: dict[str, str] | None,
) -> Generator[Message, None, None]:
    """Executes a command in tmux and returns the output."""
    try:
        _require_unsandboxed()
    except RuntimeError as exc:
        yield Message("system", f"Error: {exc}")
        return
    if code is not None and args is not None:
        assert not args
    cmd = _tmux_call_text(code, args, kwargs)

    try:
        commands = _split_tmux_commands(cmd)
    except ValueError as exc:
        yield Message("system", f"Error: {exc}")
        return

    # Get confirmation via hook system (hook will display preview)
    confirm_result = get_confirmation()
    if confirm_result.action != ConfirmAction.CONFIRM:
        yield from decline_messages(confirm_result)
        return

    # Execute each command
    for cmd in commands:
        parts = cmd.split(maxsplit=1)
        if not parts:
            continue

        command = parts[0]
        if command == "list-sessions":
            yield list_sessions()
            continue

        if len(parts) < 2:
            yield Message("system", f"Error: Missing arguments for command: {command}")
            continue

        _args = parts[1]
        if command == "new-session":
            yield new_session(_args)
        elif command == "send-keys":
            send_parts = _args.split(maxsplit=1)
            if len(send_parts) < 2:
                yield Message(
                    "system",
                    "Error: send-keys requires both pane_id and keys arguments",
                )
                continue
            pane_id, keys = send_parts
            yield send_keys(pane_id, keys)
        elif command == "inspect-pane":
            yield inspect_pane(_args)
        elif command == "kill-session":
            yield kill_session(_args)
        elif command == "wait":
            # Parse optional timeout and stable_time from args
            # Format: wait <session_id> [timeout] [stable_time]
            wait_parts = _args.split()
            wait_session_id = wait_parts[0]
            try:
                wait_timeout = int(wait_parts[1]) if len(wait_parts) > 1 else 60
                wait_stable = int(wait_parts[2]) if len(wait_parts) > 2 else 3
            except ValueError:
                yield Message(
                    "system",
                    "Error: wait timeout and stable time must be integers",
                )
                continue
            yield wait_for_output(wait_session_id, wait_timeout, wait_stable)
        else:
            yield Message("system", f"Error: Unknown command: {command}")


instructions = """
Run interactive/persistent apps (REPLs, TUIs, servers) needing keyboard input or
repeated pane inspection. Prefer shell background jobs for noninteractive work.
Use `wait <session_id> [timeout] [stable_time]` to await stable output.

Top-level semicolons/newlines separate tmux commands. Shell sequences need a
compound: `new-session (cmd1; cmd2)`. Heredocs/nested compounds stay intact;
heredoc terminators occupy their own lines. `send-keys` is literal, not Bash.
Invalid/unsupported boundaries reject the whole batch; use shell or a script.
"""
# TODO: change the "commands" to Python functions registered with the Python tool?


def examples(tool_format):
    escaped_hello_world = "'print(\"Hello, world!\")'"
    all_examples = f"""
#### Running subagents

> User: start subagent to fix lints in parallel
> Assistant: Let's start a subagent in a new tmux session:
{
        ToolUse(
            "tmux",
            [],
            '''new-session gptme --non-interactive "fix lint 1"
new-session gptme --non-interactive "fix lint 2"''',
        ).to_output(tool_format)
    }

#### Running specific agent

> User: Ask Bob about his latest work
> Assistant: Sure! Let's start a tmux session running Bob (~/bob/):
{
        ToolUse(
            "tmux",
            [],
            "new-session cd ~/bob && gptme --non-interactive 'What is your latest work?'",
        ).to_output(tool_format)
    }

#### Managing a dev server

> User: Start the dev server
> Assistant: Certainly! To start the dev server we should use tmux:
{ToolUse("tmux", [], "new-session npm run dev").to_output(tool_format)}
> System: Running `npm run dev` in session gptme_1

> User: Can you show me the current content of the pane?
> Assistant: Of course! Let's inspect the pane content:
{ToolUse("tmux", [], "inspect-pane gptme_1").to_output(tool_format)}
> System:
{md_codeblock("output", "Server is running on localhost:5600")}

> User: Stop the dev server
> Assistant: I'll send 'Ctrl+C' to the pane to stop the server:
{ToolUse("tmux", [], "send-keys 0 C-c").to_output(tool_format)}
> System: Sent 'C-c' to pane 0

#### Get info from ncurses applications

> User: start top and give me a summary
> Assistant: Sure! Let's start the top command in a tmux session:
{ToolUse("tmux", [], "new-session top").to_output(tool_format)}
> System: Running `top` in session gptme_1.
{md_codeblock("output", "(output from top shown here)")}
> Assistant: The load is...

#### Send keys to a session

> User: start ipython
> Assistant: Let's start an ipython session:
{ToolUse("tmux", [], "new-session ipython").to_output(tool_format)}
> System: Running `ipython` in session 2.
{md_codeblock("output", "(output from ipython shown here)")}
> User: Run 'print("Hello, world!")' in the ipython session
{ToolUse("tmux", [], f"send-keys 2 {escaped_hello_world} Enter").to_output(tool_format)}

#### Listing active sessions

> User: List all active tmux sessions
{ToolUse("tmux", [], "list-sessions").to_output(tool_format)}
> System: Active tmux sessions ['0', 'gptme_1']

#### Waiting for command completion

> User: Run a build and wait for it to finish
> Assistant: I'll start the build in tmux and wait for it to complete:
{ToolUse("tmux", [], "new-session npm run build").to_output(tool_format)}
> System: Running `npm run build` in session gptme_1.
> Assistant: Now let's wait for the build to finish:
{ToolUse("tmux", [], "wait gptme_1 120").to_output(tool_format)}
> System: Session `gptme_1` output stabilized after 45.2s (stable for 3.0s).
```output
...build output...
Build completed successfully!
```

#### Ending a session

> User: I changed my mind
> Assistant: No problem! Let's kill the session and start over:
> Assistant:
{ToolUse("tmux", [], "kill-session gptme_1").to_output(tool_format)}
> System: Killed tmux session with ID gptme_1
"""
    # we want to skip the last two examples in prompting
    return "####".join(all_examples.split("####")[:-2])


tool = ToolSpec(
    name="tmux",
    desc="Executes shell commands in a tmux session",
    instructions=instructions,
    examples=examples,
    execute=execute_tmux,
    block_types=["tmux"],
    available=lambda: (
        shutil.which("tmux") is not None and not sandbox_enabled_from_env()
    ),
    available_hint="tmux requires tmux installed and GPTME_SANDBOX disabled.",
    parameters=[
        Parameter(
            name="command",
            type="string",
            description="The command and arguments to execute.",
            required=True,
        ),
    ],
)
__doc__ = tool.get_doc(__doc__)
