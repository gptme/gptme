"""Refuse a Bash ``kill`` aimed at gptme itself.

In a PID namespace gptme can be PID 2 (or any small number), so a model that
means "stop job 2" and types ``kill 2`` signals its own harness. Naming the job
controls differently does not prevent that whole class, so the shell tool
refuses a ``kill`` that statically targets gptme, one of its ancestors, or PID 1.

Only literal PIDs are checked: ``kill $PID``, ``xargs kill`` and indirect forms
are not resolved. ``pkill`` and ``killall`` are already denylisted by
``shell_validation``.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node

# kill options that take a value, so the value is not mistaken for a target.
_KILL_VALUE_OPTS = frozenset({"-s", "-n", "--signal"})
# Listing modes: their arguments are signal numbers or names, never targets.
_KILL_LIST_OPTS = frozenset({"-l", "-L", "--list", "--table"})


def _proc_ppid(pid: int) -> int | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # comm may contain spaces/parens; the ppid is the 2nd field after the last ')'.
    try:
        return int(stat.rsplit(")", 1)[1].split()[1])
    except (IndexError, ValueError):
        return None


def _ps_ppid(pid: int) -> int | None:
    """Parent PID via ``ps``, for platforms without ``/proc`` (macOS, BSD)."""
    try:
        out = subprocess.run(
            ["ps", "-o", "ppid=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        ).stdout
        return int(out.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def protected_pids() -> set[int]:
    """gptme's own PID, its ancestors, and PID 1."""
    pids = {1, os.getpid()}
    pid = os.getppid()
    on_linux = sys.platform.startswith("linux")
    while pid > 1 and pid not in pids:
        pids.add(pid)
        parent = _proc_ppid(pid) if on_linux else _ps_ppid(pid)
        if parent is None:
            break
        pid = parent
    return pids


def _kill_targets(args: list[str]) -> list[str]:
    targets: list[str] = []
    skip = False
    in_targets = False
    have_signal = False
    for arg in args:
        if in_targets:
            targets.append(arg)
        elif skip:
            skip = False
        elif arg == "--":
            in_targets = True
        elif arg in _KILL_LIST_OPTS:
            # `kill -l 9 2` prints signal names for every number: no signal is sent.
            return []
        elif arg.startswith("-") and len(arg) > 1:
            if have_signal and re.fullmatch(r"-\d+", arg):
                # `kill -9 -1`: the signal is already given, so this is a group.
                in_targets = True
                targets.append(arg)
                continue
            have_signal = True
            skip = arg in _KILL_VALUE_OPTS
        else:
            in_targets = True
            targets.append(arg)
    return targets


# Words that run the next word as a command without changing which program it is,
# mapped to the options that take a separate value (`sudo -u root kill 2`).
_WRAPPERS: dict[str, frozenset[str]] = {
    "command": frozenset(),
    "builtin": frozenset(),
    "exec": frozenset({"-a"}),
    "sudo": frozenset(
        {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "-a", "-c", "-r", "-t"}
        | {"--user", "--group", "--host", "--prompt", "--close-from", "--chdir"}
        | {"--chroot", "--role", "--type", "--command-timeout", "--other-user"}
        | {"--auth-type", "--login-class"}
    ),
    "nohup": frozenset(),
    "env": frozenset({"-u", "-C", "-S", "--unset", "--chdir", "--split-string"}),
    "time": frozenset({"-f", "-o", "--format", "--output"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
}
# Wrappers whose first non-option word is a value (`timeout 5 kill 2`).
_WRAPPER_POSITIONAL = frozenset({"timeout"})


# Argument node types. Expansions are kept (as their unresolved source text) so
# they still occupy an argument position: dropping `$(printf TERM)` from
# `kill -s $(printf TERM) 2` would make `2` look like the signal.
_WORD_NODE_TYPES = frozenset(
    {
        "command_name",
        "word",
        "string",
        "raw_string",
        "ansi_c_string",
        "number",
        "concatenation",
        "simple_expansion",
        "expansion",
        "command_substitution",
        "arithmetic_expansion",
        "process_substitution",
    }
)


def _is_kill_word(word: str) -> bool:
    """``kill``, ``/bin/kill`` and ``/usr/bin/kill`` all run kill."""
    return word == "kill" or word.endswith("/kill")


def _strip_wrappers(words: list[str]) -> list[str]:
    """Drop leading ``command``/``sudo``/``timeout``... with their options and values."""
    while words and os.path.basename(words[0]) in _WRAPPERS:
        wrapper = os.path.basename(words[0])
        valued = _WRAPPERS[wrapper]
        words = words[1:]
        while words and (words[0].startswith("-") or "=" in words[0]):
            takes_value = words[0] in valued
            words = words[1:]
            if takes_value and words:
                words = words[1:]
        if wrapper in _WRAPPER_POSITIONAL and words:
            words = words[1:]
    return words


def _signal_zero(args: list[str]) -> bool:
    """``kill -0`` and ``kill -s 0`` only test whether a process exists.

    The signal can only sit in the first slot: in ``kill -9 -0 2`` the signal is
    already ``-9``, so ``-0`` is a process group target, and ``kill -- -0 2``
    starts with ``--``. Anything later is a target, never a signal.
    """
    if not args:
        return False
    if args[0] == "-0":
        return True
    return args[0] in ("-s", "-n", "--signal") and args[1:2] == ["0"]


def _unquote(text: str) -> str:
    if text.startswith(("$'", '$"')):
        text = text[1:]  # `$'2'` and `$"2"` expand to the plain text `2`
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    return text


def _job_stop_hint() -> str:
    from .shell_background import jobs_controls_reachable

    if jobs_controls_reachable():
        return (
            "To stop a managed background job use `job_stop(N)` from the jobs "
            "tool: job IDs are not PIDs."
        )
    return (
        "Managed background job IDs are not PIDs, and no job controls are "
        "reachable in this session, so a managed job cannot be stopped from here."
    )
_EXPANSION_TYPES = frozenset(
    {
        "simple_expansion",
        "expansion",
        "command_substitution",
        "arithmetic_expansion",
        "process_substitution",
    }
)


def _has_expansion(node: Node) -> bool:
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type in _EXPANSION_TYPES:
            return True
        stack.extend(n.children)
    return False


def _decode_word(node: Node) -> str:
    """The literal word bash makes of ``node``: ``\\kill``, ``k'i'll`` and
    ``$'\\x6b'ill`` are all ``kill``.

    A word that expands (``$X``, ``$(...)``) is not resolved: it keeps its
    source text, so it still occupies an argument position.
    """
    raw = node.text or b""
    text = raw.decode(errors="surrogateescape")
    if _has_expansion(node):
        return _unquote(text)
    from ..hooks._credential_words import _decode_ansi_c

    edits: list[tuple[int, int, bytes]] = []
    stack = [node]
    try:
        while stack:
            n = stack.pop()
            if n.type == "ansi_c_string":
                body = (n.text or b"").decode(errors="surrogateescape")[2:-1]
                quoted = shlex.quote(_decode_ansi_c(body))
                edits.append(
                    (n.start_byte, n.end_byte, quoted.encode(errors="surrogateescape"))
                )
            else:
                stack.extend(n.children)
        for start, end, replacement in sorted(edits, reverse=True):
            offset = node.start_byte
            raw = raw[: start - offset] + replacement + raw[end - offset :]
        parts = shlex.split(raw.decode(errors="surrogateescape"))
    except ValueError:  # unbalanced quotes, or a `$'..'` we refuse to emulate
        return _unquote(text)
    return parts[0] if len(parts) == 1 else _unquote(text)


# Characters after which an unquoted `#` starts a comment (bash: start of word).
_WORD_BREAK = " \t\n;|&()<>"
# Characters that end an unquoted here-document delimiter word.
_HEREDOC_STOP = " \t\n;|&()<>"


def _heredoc_operator(cmd: str, i: int) -> tuple[str, bool, int] | None:
    """Parse the ``<<`` operator at ``i`` into (delimiter, strip_tabs, end)."""
    j = i + 2
    strip_tabs = False
    if j < len(cmd) and cmd[j] == "-":
        strip_tabs = True
        j += 1
    while j < len(cmd) and cmd[j] in " \t":
        j += 1
    if j >= len(cmd) or cmd[j] == "\n":
        return None
    if cmd[j] in "'\"":
        end = cmd.find(cmd[j], j + 1)
        if end == -1:
            return None
        return cmd[j + 1 : end], strip_tabs, end + 1
    chars: list[str] = []
    k = j
    while k < len(cmd) and cmd[k] not in _HEREDOC_STOP:
        if cmd[k] == "\\" and k + 1 < len(cmd):
            if cmd[k + 1] != "\n":  # a spliced delimiter, e.g. `<<EO\<newline>F`
                chars.append(cmd[k + 1])
            k += 2
        else:
            chars.append(cmd[k])
            k += 1
    if not chars:
        return None
    return "".join(chars), strip_tabs, k


def _heredoc_terminator(
    cmd: str, start: int, delim: str, strip_tabs: bool
) -> tuple[int, int] | None:
    """``(start, stop)`` of the delimiter line at or after ``start``."""
    pos = start
    while pos <= len(cmd):
        nl = cmd.find("\n", pos)
        end = len(cmd) if nl == -1 else nl
        line = cmd[pos:end]
        if (line.lstrip("\t") if strip_tabs else line) == delim:
            return pos, (end if nl == -1 else end + 1)
        if nl == -1:
            return None
        pos = nl + 1
    return None


def _heredoc_body(cmd: str, pos: int, delim: str, strip_tabs: bool) -> tuple[str, int]:
    """The body from ``pos`` up to and including its delimiter line, verbatim."""
    found = _heredoc_terminator(cmd, pos, delim, strip_tabs)
    if found is None:
        return cmd[pos:], len(cmd)
    _, stop = found
    return cmd[pos:stop], stop


def _strip_line_continuations(cmd: str) -> str:
    """Delete bash line continuations (backslash + newline) the way bash does.

    Outside quotes and inside double quotes bash removes the pair before it
    splits words, so ``ki\\<newline>ll 2`` runs ``kill 2``. Inside single quotes
    and ``$'...'`` the pair is literal and stays, and bash does not splice lines
    inside a comment. A here-document body is copied verbatim (its splicing
    rules depend on whether the delimiter is quoted), while the command line
    that opens it is still normalized.
    """
    out: list[str] = []
    i, n = 0, len(cmd)
    quote: str | None = None  # None, "'", '"', or "ansi"
    prev = ""  # last character emitted, to spot the start of a comment
    pending: list[tuple[str, bool]] = []  # here-documents awaiting their body
    arith = 0  # open parens inside `$((..))` / `((..))`: `<<` there is a shift
    escaped = False  # the last emitted char came from a `\x` escape
    while i < n:
        was_escaped, escaped = escaped, False
        c = cmd[i]
        if arith:
            # Bash reads arithmetic as an expression, not as words: quotes do
            # not open, `#` does not comment, and `<<` is a left shift. Only
            # parens matter, plus the line continuations bash still splices.
            if c == "\\" and cmd[i + 1 : i + 2] == "\n":
                i += 2
                continue
            if c == "(":
                arith += 1
            elif c == ")":
                arith -= 1
            out.append(c)
            prev = c
            i += 1
        elif quote == "'":
            out.append(c)
            if c == "'":
                quote = None
            prev = c
            i += 1
        elif quote == "ansi":
            if c == "\\" and i + 1 < n:
                out.append(cmd[i : i + 2])
                prev = cmd[i + 1]
                escaped = True
                i += 2
                continue
            out.append(c)
            if c == "'":
                quote = None
            prev = c
            i += 1
        elif (
            quote is None
            and c == "#"
            and (i == 0 or (prev in _WORD_BREAK and not was_escaped))
        ):
            # A comment runs to the end of the line; bash does not splice it.
            end = cmd.find("\n", i)
            if end == -1:
                out.append(cmd[i:])
                break
            out.append(cmd[i : end + 1])
            prev = "\n"
            i = end + 1
        elif quote is None and c == "$" and cmd[i + 1 : i + 3] == "((":
            out.append("$((")
            prev = "("
            arith = 2
            i += 3
        elif (
            quote is None
            and c == "("
            and cmd[i + 1 : i + 2] == "("
            and (i == 0 or prev in _WORD_BREAK)
        ):
            out.append("((")
            prev = "("
            arith = 2
            i += 2
        elif quote is None and c == "<" and cmd[i + 1 : i + 2] == "<":
            if cmd[i + 2 : i + 3] == "<":  # `<<<` is a here-string, not a heredoc
                out.append(cmd[i : i + 3])
                prev = "<"
                i += 3
                continue
            parsed = _heredoc_operator(cmd, i)
            if parsed is None:  # cannot read the delimiter: do not guess
                return cmd
            delim, strip_tabs, end = parsed
            body_start = cmd.find("\n", end)
            body_start = -1 if body_start == -1 else body_start + 1
            if body_start == -1 or (
                _heredoc_terminator(cmd, body_start, delim, strip_tabs) is None
            ):
                # No delimiter line ahead, so this is not a here-document:
                # `<<` inside an arithmetic expansion is a shift (`$((1 << 2))`,
                # `((1 << 2))`), and bash rejects an unterminated here-document
                # rather than running the rest of the script as its body.
                out.append(cmd[i : i + 2])
                prev = "<"
                i += 2
                continue
            out.append(cmd[i:end])
            prev = cmd[end - 1]
            pending.append((delim, strip_tabs))
            i = end
        elif c == "\\" and i + 1 < n:
            if cmd[i + 1] == "\n":
                i += 2  # line continuation: drop the pair
                continue
            out.append(cmd[i : i + 2])
            prev = cmd[i + 1]
            escaped = True
            i += 2
        elif c == "$" and quote is None and cmd[i + 1 : i + 2] == "'":
            out.append("$'")
            quote = "ansi"
            prev = "'"
            i += 2
        elif quote is None and c == "\n":
            out.append(c)
            prev = "\n"
            i += 1
            while pending:
                delim, strip_tabs = pending.pop(0)
                body, i = _heredoc_body(cmd, i, delim, strip_tabs)
                out.append(body)
                if body:
                    prev = body[-1]
        else:
            if c == "'" and quote is None:
                quote = "'"
            elif c == '"':
                quote = None if quote == '"' else '"'
            out.append(c)
            prev = c
            i += 1
    return "".join(out)


def find_self_kill(cmd: str) -> str | None:
    """Return a refusal message if ``cmd`` runs a ``kill`` that hits gptme."""
    # Bash removes line continuations before splitting words, so a word can be
    # split across lines (`ki\<newline>ll` is `kill`). Normalize first.
    cmd = _strip_line_continuations(cmd)
    # Cheap prefilter. Quotes and backslashes can split the word (`k'i'll`), and
    # an ANSI-C string can spell it (`$'\\x6b'ill`).
    if "kill" not in re.sub(r"[\\'\"]", "", cmd) and "$'" not in cmd:
        return None
    from .shell import _parse_bash

    protected = protected_pids()
    stack = [_parse_bash(cmd.encode())]
    while stack:
        node = stack.pop()
        if node.type == "command":
            words = [
                _decode_word(c)
                for c in node.named_children
                if c.text is not None and c.type in _WORD_NODE_TYPES
            ]
            words = _strip_wrappers(words)
            if words and _is_kill_word(words[0]):
                args = words[1:]
                for target in [] if _signal_zero(args) else _kill_targets(args):
                    if re.fullmatch(r"-?\d+", target) and abs(int(target)) in protected:
                        pid = abs(int(target))
                        what = (
                            "PID 1"
                            if pid == 1
                            else f"PID {pid} (gptme or an ancestor of it)"
                        )
                        return (
                            f"Not run: `kill {' '.join(args)}` would signal {what}, "
                            "which would kill gptme itself. No part of this script was "
                            f"run.\n\n{_job_stop_hint()}"
                        )
        stack.extend(reversed(node.children))
    return None
