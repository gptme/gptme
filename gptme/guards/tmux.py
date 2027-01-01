"""Rule: never kill the user's tmux server.

Agent sessions often run inside the user's own tmux, so ``$TMUX`` is set. A tmux
client picks its socket from ``-S``, then ``-L``, then ``$TMUX``, and only then
``$TMUX_TMPDIR``. So ``TMUX_TMPDIR=/tmp/scratch tmux kill-server``, meant for a
scratch server, kills the real one and every pane in it (2026-12-08 incident).

Denied: ``kill-server`` (or an unambiguous prefix) without ``-L``/``-S``, or with
one that still reaches the user's server, and ``pkill``/``killall`` (or ``pgrep``
feeding ``kill``, as ``kill $(pgrep tmux)`` or ``pgrep tmux | xargs kill``) for tmux
without naming another socket. Out of scope: ``bash -c``/``eval`` strings.

Ported from gptme-contrib's ``tmux-server-guard.py``.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

from .shell import simple_commands, strip_wrappers, tokenize

if TYPE_CHECKING:
    from collections.abc import Sequence

RULE = "tmux-kill-server"

# tmux global options that take an argument: [-c shell-command] [-f file]
# [-L socket-name] [-S socket-path] [-T features].
_TMUX_ARG_OPTS = frozenset("cfLST")
_KILL_SERVER_PREFIX = "kill-ser"  # shortest unambiguous prefix of kill-server
_PKILL_WORD = re.compile(r"\b(?:pkill|killall)\b", re.IGNORECASE)
_TMUX_WORD = re.compile(r"\btmux", re.IGNORECASE)

REASON = (
    "Blocked: this would kill the user's real tmux server (and every agent session in it). "
    "When $TMUX is set, tmux uses that socket over TMUX_TMPDIR, so only -L/-S select another server "
    "(and -L default, or -S .../default or $TMUX, still reach the user's own server). "
    "Name the scratch server explicitly: `env -u TMUX tmux -L <name> kill-server` or "
    "`env -u TMUX tmux -S <path> kill-server`, and kill helper processes by PID. "
    "If the user really wants their main server killed, ask them to do it."
)


def _socket_is_default(flag: str, value: str, tmux_env: str | None) -> bool:
    """True if ``-L value`` / ``-S value`` still selects the user's own server.

    The user's server is ``default`` and, inside tmux, the socket in ``$TMUX``:
    ``-L <its basename>`` and ``-S <its path>`` both reach it.
    """
    own = (tmux_env or "").split(",", 1)[0]
    if flag == "L":
        return value == "default" or (bool(own) and value == os.path.basename(own))
    if re.search(r"\$\{?TMUX(?![A-Za-z0-9_])", value):
        return True
    if value == "default" or value.endswith("/default"):
        return True
    return bool(own) and os.path.normpath(value) == os.path.normpath(own)


def _tmux_kills_default_server(
    args: Sequence[str], tmux_env: str | None = None
) -> bool:
    """*args* starts after ``tmux``. True for kill-server on the default server.

    tmux gives ``-S`` precedence over ``-L`` whatever their order, and a
    repeated flag's last value wins, so both are recorded and judged after parsing.
    """
    sockets: dict[str, str] = {}
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            i += 1
            break
        if not tok.startswith("-") or tok == "-":
            break
        for j, ch in enumerate(tok[1:], start=1):
            if ch in _TMUX_ARG_OPTS:
                if j == len(tok) - 1:
                    i += 1  # argument is the next word
                    value = args[i] if i < len(args) else ""
                else:
                    value = tok[j + 1 :]
                if ch in "LS":
                    sockets[ch] = value
                break
        i += 1
    flag = "S" if "S" in sockets else "L" if "L" in sockets else None
    named_socket = flag is not None and not _socket_is_default(
        flag, sockets[flag], tmux_env
    )
    # The rest is one or more tmux commands separated by ";" words (typed as \;).
    expect_command = True
    for tok in args[i:]:
        if tok == ";":
            expect_command = True
            continue
        ends_command = tok.endswith(";")  # tmux also splits on a trailing ";"
        tok = tok.rstrip(";")
        if (
            expect_command
            and tok.startswith(_KILL_SERVER_PREFIX)
            and "kill-server".startswith(tok)
        ):
            return not named_socket
        expect_command = ends_command
    return False


def _pattern_targets_tmux(pattern: str, tmux_env: str | None = None) -> bool:
    """True if a pkill/pgrep pattern can match the user's tmux server.

    Any pattern mentioning tmux counts (``.*tmux.*`` too), unless it names a
    socket other than the user's own (``tmux -L gf-fixture``).
    """
    # "tmux" anywhere (``.*tmux.*``, ``/usr/bin/tmux``), but not as the start of
    # another name (``tmuxinator``). Case-insensitive, because ``pkill -i`` and
    # ``killall -I`` are.
    hit = re.search(r"tmux(?![\w-])", pattern, re.IGNORECASE)
    if not hit:
        try:
            if re.search(pattern, "tmux", re.IGNORECASE) is None:
                return False
        except re.error:
            return False
        return True
    # Only flags after "tmux" belong to it (``pkill -SIGTERM tmux`` names no socket).
    after = pattern[hit.start() :]
    named = re.search(r"(?:^|\s)-[A-Za-z0-9]*([LS])\s*(\S+)", after)
    # Alternation or an optional part can match the user's server despite the flag.
    if not named or re.search(r"[|?*({]", pattern):
        return True
    return _socket_is_default(named.group(1), named.group(2), tmux_env)


def _pkill_targets_tmux(args: Sequence[str], tmux_env: str | None = None) -> bool:
    """*args* starts after ``pkill``/``killall``/``pgrep``."""
    return any(
        not a.startswith("-") and _pattern_targets_tmux(a, tmux_env) for a in args
    )


def _killall_targets_tmux(args: Sequence[str], tmux_env: str | None = None) -> bool:
    """``killall`` matches whole process names, unless ``-r``/``--regexp`` is given.

    A name containing ``/`` is an executable path: killall kills every process
    running that file, so ``/usr/bin/tmux`` hits the server like ``tmux`` does.
    """
    regexp = False
    targets: list[str] = []
    options_ended = False
    for a in args:
        if not options_ended and a == "--":
            options_ended = True
            continue
        if not options_ended and a.startswith("-"):
            if a == "--regexp" or (not a.startswith("--") and "r" in a):
                regexp = True
            continue
        targets.append(a)
    if regexp:
        return any(_pattern_targets_tmux(t, tmux_env) for t in targets)
    return any(os.path.basename(t).lower() == "tmux" for t in targets)


def _head(argv: Sequence[str]) -> tuple[str, list[str]]:
    args = strip_wrappers(argv)
    if not args:
        return "", []
    return os.path.basename(args[0]), args[1:]


def _spells_pkill_tmux(command: str) -> bool:
    """``pkill``/``killall`` naming tmux, for commands the tokenizer cannot parse.

    Looks at the first ``pkill`` of each simple command only. One regex over the
    whole text rescans from every ``pkill`` and turns quadratic.
    """
    for segment in re.split(r"[;&|\n]", command):
        kill = _PKILL_WORD.search(segment)
        if kill and _TMUX_WORD.search(segment, kill.end()):
            return True
    return False


def detect(command: str, tmux_env: str | None = None) -> str | None:
    """Return a deny reason if *command* would kill the user's tmux server.

    *tmux_env* is the session's ``$TMUX`` value, if any.
    """
    # Quotes and escapes can split the name (``t""mux``), so screen without them.
    # Don't short-circuit pkill/killall/pgrep, whose regex patterns (e.g.
    # ``tm[u]x``) can match ``tmux`` without containing the literal substring.
    normalized = command.translate(str.maketrans("", "", "'\"\\\n"))
    if "tmux" not in normalized and not any(
        tool in normalized for tool in ("pkill", "killall", "pgrep")
    ):
        return None
    tokens = tokenize(command)
    if tokens is None:  # unbalanced quoting: refuse if it spells the kill out
        spelled_out = _KILL_SERVER_PREFIX in command
        return REASON if spelled_out or _spells_pkill_tmux(command) else None
    heads = [_head(argv) for argv in simple_commands(tokens)]
    for head, args in heads:
        if head == "tmux" and _tmux_kills_default_server(args, tmux_env):
            return REASON
        if head == "pkill" and _pkill_targets_tmux(args, tmux_env):
            return REASON
        if head == "killall" and _killall_targets_tmux(args, tmux_env):
            return REASON
    pgrep = any(h == "pgrep" and _pkill_targets_tmux(a, tmux_env) for h, a in heads)
    if pgrep and any(h == "kill" for h, _ in heads):
        return REASON
    return None
