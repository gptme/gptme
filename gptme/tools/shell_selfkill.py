"""Refuse a Bash ``kill`` aimed at gptme itself.

In a PID namespace gptme can be PID 2 (or any small number), so a model that
means "stop job 2" and types ``kill 2`` signals its own harness. Naming the job
controls differently does not prevent that whole class, so the shell tool
refuses a ``kill`` that statically targets gptme, one of its ancestors, or PID 1.

Only literal PIDs are checked: ``kill $PID``, ``xargs kill`` and indirect forms
are not resolved. An expansion beside a literal may be empty or split into
words, so ``kill 2$X`` is checked as ``kill 2``. ``pkill`` and ``killall`` are already denylisted by
``shell_validation``.
"""

from __future__ import annotations

import fnmatch
import functools
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node

# kill options that take a value, so the value is not mistaken for a target.
_KILL_VALUE_OPTS = frozenset({"-s", "-n", "--signal"})
# Listing modes: their arguments are signal numbers or names, never targets.
_KILL_LIST_OPTS = frozenset({"-l", "-L", "--list", "--table"})
# bash's kill.def selects a signal from `-sNAME` and `-nNUM` (letter or digit
# right after the option letter) at any position, even after a signal is set.
_ATTACHED_SIGNAL_RE = re.compile(r"-(?:s[A-Za-z]|n[0-9])")
# bash's legal_number(): strtoimax() skips leading C whitespace and an optional
# sign, and bash allows trailing whitespace. int() would also strip non-ASCII
# whitespace (e.g. \x1c), so match the C set explicitly and convert only the
# digits: that keeps a bad operand from raising inside the guard.
_LEGAL_PID_RE = re.compile(r"[ \t\n\v\f\r]*([-+]?)([0-9]+)[ \t\n\v\f\r]*")


def _legal_pid(word: str) -> int | None:
    """Parse a ``kill`` target the way bash's ``legal_number()`` does."""
    match = _LEGAL_PID_RE.fullmatch(word)
    if not match:
        return None
    sign, digits = match.groups()
    # Leading zeros are free in strtoimax(): drop them so a padded `0002` still
    # parses and only a genuinely oversized value (which overflows bash too)
    # trips Python's digit limit.
    try:
        return int(sign + (digits.lstrip("0") or "0"))
    except ValueError:  # beyond sys.set_int_max_str_digits
        return None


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
        elif arg in ("-l", "-L") or (arg in _KILL_LIST_OPTS and not have_signal):
            # bash's builtin lists only with `-l`/`-L`. `--list`/`--table` are
            # procps options, so after a signal they are bad operands:
            # `kill -9 --list 2` sends SIGKILL to PID 2.
            return []
        elif arg.startswith("-") and len(arg) > 1:
            # After a signal, bash ends option parsing on every dash word except
            # `-s`/`-n` (those still re-enter). `--bogus`, `--signal`, `-KILL`
            # and `-2` are then targets: `kill -9 --bogus -s 2` sends SIGKILL
            # to PID 2. legal_number() also takes trailing whitespace, so
            # `kill -9 '-2 '` is a group target here too.
            if (
                have_signal
                and arg not in ("-s", "-n")
                and not _ATTACHED_SIGNAL_RE.match(arg)
            ):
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
    "env": frozenset(
        {"-u", "-C", "-S", "-a", "--unset", "--chdir", "--split-string", "--argv0"}
    ),
    "time": frozenset({"-f", "-o", "--format", "--output"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
}
# Flags that take no value but are also a prefix of a valued option: the exact
# spelling wins over the prefix (sudo's `--login` against `--login-class`).
_EXACT_FLAGS = frozenset({"--login"})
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


# POSIX classes and equivalence/collating elements that bash reads inside a
# bracket expression but `fnmatch` does not. Spelled as ranges; a class with no
# letters (`punct`, `space`...) becomes an arbitrary letter-free range.
_POSIX_CLASS_RE = re.compile(r"\[:(\w+):\]|\[([=.])(.)\2\]")
_POSIX_CLASSES = {
    "alpha": "a-zA-Z",
    "alnum": "a-zA-Z0-9",
    "lower": "a-z",
    "upper": "A-Z",
    "graph": '"-~',
    "print": " -~",
    "digit": "0-9",
    "xdigit": "0-9a-fA-F",
    "punct": '"-/',
    "space": "\t-\r ",
    "blank": "\t ",
    "cntrl": "\x00-\x1f",
    "word": "a-zA-Z0-9_",
}


def _bracket_to_fnmatch(pattern: str, start: int) -> tuple[str, int] | None:
    """Read the bracket expression opening at ``pattern[start]``; return its
    ``fnmatch`` spelling and the index after it, or ``None`` if it never closes
    (then ``[`` is a literal)."""
    i = start + 1
    out = "["
    if pattern[i : i + 1] in ("!", "^"):
        out += "!"
        i += 1
    first = True
    while i < len(pattern):
        if pattern[i] == "]" and not first:
            return out + "]", i + 1
        m = _POSIX_CLASS_RE.match(pattern, i)
        if m:
            out += (
                _POSIX_CLASSES.get(m.group(1), "")
                if m.group(1) is not None
                else m.group(3)
            )
            i = m.end()
        else:
            out += "[" if pattern[i] == "[" else pattern[i]
            i += 1
        first = False
    return None


def _glob_matches(name: str, pattern: str) -> bool:
    """Whether bash's glob ``pattern`` can match ``name`` (a glob character in
    the pattern may be quoted, which is read as a glob: that only refuses more).

    ``[:alpha:]`` is a class only inside a bracket expression (``[[:alpha:]]``);
    on its own, ``[:i:]`` is the set of ``:`` and ``i``.
    """
    out, i = "", 0
    while i < len(pattern):
        converted = _bracket_to_fnmatch(pattern, i) if pattern[i] == "[" else None
        if converted is None:
            out += pattern[i]
            i += 1
        else:
            text, i = converted
            out += text
    return fnmatch.fnmatchcase(name, out)


def _is_kill_word(word: str) -> bool:
    """``kill``, ``/bin/kill`` and ``/usr/bin/kill`` all run kill.

    So can a glob: ``/bin/k?ll`` and ``/bin/kil[l]`` expand to ``/bin/kill``.
    A quoted glob character stays literal in bash, but the decoded word no
    longer shows the quotes, so it is read as a glob too.
    """
    if word == "kill" or word.endswith("/kill"):
        return True
    name = word.rsplit("/", 1)[-1]
    return any(c in name for c in "*?[") and _glob_matches("kill", name)


def _wrapper_names(word: str) -> list[str]:
    """The wrappers ``word`` can run. A glob (`/usr/bin/e?v`) can expand to
    several (`e[nx]*` fits `env` and `exec`), so every reading is returned."""
    name = os.path.basename(word)
    if name in _WRAPPERS:
        return [name]
    if any(c in name for c in "*?["):
        return [w for w in _WRAPPERS if _glob_matches(w, name)]
    return []


class _Word(str):
    """A decoded word, plus the other literal words bash can make of it.

    An unresolved expansion can be empty or split into several words, so
    ``2$X`` can be ``2`` and ``$'\\x32'$X`` can too. ``alternatives`` holds
    the word with every expansion empty, and each literal run between
    expansions on its own.
    """

    alternatives: tuple[str, ...] = ()


def _spellings(word: str) -> tuple[str, ...]:
    return (word, *getattr(word, "alternatives", ()))


def _join_words(left: str, right: str) -> str:
    """Two word nodes that bash reads as one word (``k\\<newline>ill``)."""
    joined = _Word(left + right)
    if len(_spellings(left)) > 1 or len(_spellings(right)) > 1:
        # Each join multiplies the spellings (`1$X\\<NL>1$X\\<NL>...` is 2**n),
        # so the count is checked before the product is built.
        if len(_spellings(left)) * len(_spellings(right)) > _BRACE_WORD_MAX:
            raise _BraceOverflow
        joined.alternatives = tuple(
            dict.fromkeys(a + b for a in _spellings(left) for b in _spellings(right))
        )[1:]
    return joined


def _takes_next_word(option: str, valued: frozenset[str]) -> bool:
    """Whether ``option`` consumes the following word as its value.

    A grouped short option keeps its value letter last (``sudo -Ec staff``,
    ``env -iu FOO``), so the next word is the value. If any text follows the
    first value-taking letter the value is attached (``-uroot``, ``-cstaff``)
    and the next word is the command, not a value.

    ``getopt_long`` also accepts an unambiguous prefix of a long option
    (``sudo --us root``). An ambiguous prefix makes the wrapper exit with an
    error, so it runs no ``kill`` whichever way it is read here.
    """
    if option in valued:
        return True
    if option.startswith("--"):
        return (
            len(option) > 2
            and option not in _EXACT_FLAGS
            and any(v.startswith(option) for v in valued)
        )
    if not option.startswith("-"):
        return False
    for pos, letter in enumerate(option[1:], start=1):
        if f"-{letter}" in valued:
            return pos == len(option) - 1
    return False


# Escapes `env -S` turns into another character; `\_` is a space inside quotes.
_ENV_SPLIT_ESCAPES = {
    "_": " ",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}


def _env_split_string(option: str) -> tuple[bool, str | None]:
    """Whether an ``env`` option is ``-S``/``--split-string``, and its attached value.

    ``env`` splits that value into words and runs them as the command line, so
    the value is not an opaque argument. Returns ``(True, value)`` when the value
    is attached (``-Skill 2``, ``--split-string=kill 2``) and ``(True, None)``
    when it is the next word.
    """
    name, eq, value = option.partition("=")
    if len(name) > 2 and "--split-string".startswith(name):  # or a prefix: `--sp`
        return True, value if eq else None
    if not option.startswith("-") or option.startswith("--"):
        return False, None
    for pos, letter in enumerate(option[1:], start=1):
        if letter in "uCa":  # another value-taking letter came first
            return False, None
        if letter == "S":
            return True, option[pos + 1 :] or None
    return False, None


def _split_words(value: str) -> list[str]:
    """Split a string the way GNU ``env -S`` does.

    Close to shell splitting, with differences that decide which word runs:
    ``\\_`` separates words outside quotes, ``\\c`` drops the rest of the string,
    and ``#`` starts a comment only at the start of a word. ``${VAR}`` is kept as
    source text. An invalid string makes ``env`` exit with an error.
    """
    words: list[str] = []
    word: str | None = None  # None between words, so `''` is still a word
    quote = ""
    i = 0
    while i < len(value):
        ch = value[i]
        i += 1
        if ch == "\\" and i < len(value):
            escaped = value[i]
            if quote == "'" and escaped not in "\\'":
                word = (word or "") + ch  # literal backslash
                continue
            i += 1
            if not quote and escaped == "c":
                break
            if not quote and escaped == "_":
                if word is not None:
                    words.append(word)
                word = None
                continue
            word = (word or "") + _ENV_SPLIT_ESCAPES.get(escaped, escaped)
        elif quote:
            if ch == quote:
                quote = ""
            else:
                word = (word or "") + ch
        elif ch in "'\"":
            quote = ch
            word = word or ""
        elif ch in " \t\n\v\f\r":
            if word is not None:
                words.append(word)
            word = None
        elif ch == "#" and word is None:
            break
        else:
            word = (word or "") + ch
    if word is not None:
        words.append(word)
    return words


# Wrappers after which a bare `kill` is still bash's builtin. The others
# (`env`, `sudo`, `exec`, `nohup`, `nice`, `timeout`, `time`) run the `kill`
# binary from PATH. `time` is only a reserved word when it is the unquoted
# first word; `\time`, `'time'`, `/usr/bin/time` and `FOO=1 time` all run GNU
# time. Treating every `time` as the binary over-refuses
# `time kill -0 --signal 9 2` (the keyword ignores `--signal`) and closes those
# bypasses.
_BUILTIN_KEEPING_WRAPPERS = frozenset({"command", "builtin"})


def _runs_kill_binary(stripped: list[str], wrappers: list[tuple[str, str]]) -> bool:
    """Whether a command whose stripped form starts with kill runs the
    procps/util-linux ``kill`` binary rather than bash's builtin."""
    if stripped and stripped[0] != "kill":
        return True  # `/bin/kill`, `/usr/bin/kill`
    return _wrappers_force_binary(wrappers)


def _signal_long_opt(arg: str) -> tuple[bool, str | None]:
    """Whether ``arg`` is ``--signal`` or an unambiguous GNU getopt prefix of it.

    procps-ng 4.0.4's long options are ``signal``, ``queue``, ``list``,
    ``table``, ``help``, ``version``: any non-empty prefix of ``signal`` is
    unambiguous, so ``--sig 9`` and ``--si=9`` select SIGKILL. Returns
    ``(True, attached)`` for ``--sig=9`` (attached may be ``""``) and
    ``(True, None)`` for ``--sig`` (the value is the next word).
    """
    if not arg.startswith("--") or arg == "--":
        return False, None
    name, eq, value = arg.partition("=")
    if len(name) > 2 and "signal".startswith(name[2:]):
        return True, value if eq else None
    return False, None


def _binary_probe(args: list[str]) -> bool:
    """Whether the ``kill`` binary only probes, as an allowlist.

    The procps and util-linux binaries parse with GNU getopt: options may follow
    targets (unless ``POSIXLY_CORRECT`` is set, when the first target stops
    them), long options take unambiguous prefixes, and util-linux adds
    ``--timeout MS SIGNAL`` and procps ``-q VALUE``, which can swallow a later
    ``--``. Enumerating the ways to send a second signal never ends, so only a
    command made of nothing but zero-signal selections before the first target
    (``-0``, ``-s 0``, ``-s0``, ``--signal 0``, ``--sig=0``) followed by targets
    is a probe. Any other option, and any dash word after the first target and
    before ``--``, is read as a real kill.
    """
    selections = 0
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            break
        is_signal, attached = _signal_long_opt(arg)
        if arg in _KILL_VALUE_OPTS or (is_signal and attached is None):
            if i + 1 >= len(args) or _legal_pid(args[i + 1]) != 0:
                return False
            i += 2
        elif is_signal:
            if _legal_pid(attached or "") != 0:
                return False
            i += 1
        elif len(arg) > 2 and arg[:2] in ("-s", "-n") and not arg.startswith("--"):
            if _legal_pid(arg[2:]) != 0:
                return False
            i += 1
        elif i == 0 and re.fullmatch(r"-[0-9]+", arg):
            if _legal_pid(arg[1:]) != 0:
                return False
            i += 1
        elif arg.startswith("-") and arg != "-":
            return False  # `-q`, `--timeout`, `-9`, `-KILL`, an unknown option
        else:
            # The first target: a later option would be a second signal (or an
            # error), and POSIXLY_CORRECT makes the whole tail operands.
            tail = args[i:]
            tail = tail[: tail.index("--")] if "--" in tail else tail
            if any(a.startswith("-") and a != "-" for a in tail):
                return False
            break
        selections += 1
    return selections > 0


def _peel_wrappers(
    words: list[str],
) -> list[tuple[list[str], list[tuple[str, str]]]]:
    """Drop leading wrappers; return each reading as ``(remaining, [(wrapper
    word, wrapper name)] in order)``.

    ``env -S`` can replace one option with several words, so the wrappers are
    not a prefix of ``words`` of length ``len(words) - len(remaining)``. A glob
    wrapper word can name several wrappers, each parsing its options its own
    way, so there is one reading per candidate.
    """
    # Readings that leave the same words and differ only in which wrapper names
    # were picked are merged: `_runs_kill_binary` only asks whether any wrapper
    # forces the binary, so one representative per (words, flag) is enough. Without
    # this, N chained globs that each name two wrappers make 2**N readings.
    done: dict[tuple[tuple[str, ...], bool], list[tuple[str, str]]] = {}
    seen_states: set[tuple[tuple[str, ...], bool, int]] = set()
    pending: list[tuple[list[str], list[tuple[str, str]]]] = [(words, [])]
    while pending:
        current, seen = pending.pop()
        if current and "" in getattr(current[0], "alternatives", ()):
            # An unquoted expansion that can be empty vanishes from command
            # position: `SUDO=; $SUDO kill 2` runs `kill 2`.
            dropped = (tuple(current[1:]), _wrappers_force_binary(seen), 0)
            if dropped not in seen_states:
                seen_states.add(dropped)
                pending.append((current[1:], seen))
            # Not empty, it can be a wrapper (`SUDO=sudo`) that runs the `kill`
            # binary: also read the word as one that forces it.
            forced = (tuple(current[1:]), True, 0)
            if forced not in seen_states:
                seen_states.add(forced)
                pending.append((current[1:], [*seen, (current[0], "env")]))
        names = (
            sorted({n for sp in _spellings(current[0]) for n in _wrapper_names(sp)})
            if current
            else []
        )
        if not names:
            flag = _wrappers_force_binary(seen)
            done.setdefault((tuple(current), flag), seen)
            continue
        for wrapper in names:
            rest = _skip_wrapper_options(wrapper, current[1:])
            nxt = [*seen, (current[0], wrapper)]
            key = (tuple(rest), _wrappers_force_binary(nxt), 0)
            if key in seen_states:
                continue
            seen_states.add(key)
            pending.append((rest, nxt))
    return [(list(rem), seen) for (rem, _), seen in done.items()]


def _wrappers_force_binary(wrappers: list[tuple[str, str]]) -> bool:
    return any(
        "/" in word or name not in _BUILTIN_KEEPING_WRAPPERS for word, name in wrappers
    )


def _skip_wrapper_options(wrapper: str, words: list[str]) -> list[str]:
    """``words`` after the options (and positional value) of ``wrapper``."""
    valued = _WRAPPERS[wrapper]
    while words and (words[0].startswith("-") or "=" in words[0]):
        option = words[0]
        takes_value = _takes_next_word(option, valued)
        words = words[1:]
        if wrapper == "env":
            is_split, attached = _env_split_string(option)
            if is_split:
                if attached is None and words:
                    attached, words = words[0], words[1:]
                # The value is a command line: it replaces the option, and
                # its words come before whatever followed.
                words = _split_words(attached or "") + words
                continue
        if takes_value and words:
            words = words[1:]
    if wrapper in _WRAPPER_POSITIONAL and words:
        words = words[1:]
    return words


def _effective_signal(args: list[str]) -> str | None:
    """Return the last signal selection in ``args``, or ``None``.

    A bare ``-N`` only counts in the leading option slot: in ``kill -9 -0 2``
    the signal is ``-9``, so ``-0`` is a process group target. ``-s``/``-n``
    re-enter signal parsing wherever they appear, and the last one wins:
    ``kill -0 -s KILL 2`` sends KILL, while ``kill -0 -s 0 2`` still probes.
    ``--`` or the first target ends option parsing, so ``kill -0 -- -s 2`` only
    probes PID 2 and ``kill -9 2 -s 0`` still sends SIGKILL.
    """
    signal: str | None = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            break
        # bash's `kill` builtin has no long options: once a signal is selected,
        # `--signal`/`--signal=V` are bad operands that end option parsing, so
        # `kill -9 --signal=0 2` still sends SIGKILL. Only a leading one (procps
        # `/bin/kill`) selects the signal.
        if arg == "--signal" or arg.startswith("--signal="):
            if signal is not None:
                break
        # The attached forms `-sNAME` and `-nNUM` select the signal wherever they
        # appear, like `-s NAME`: `kill -0 -sKILL 2` and `kill -0 -n9 2` send KILL.
        if _ATTACHED_SIGNAL_RE.match(arg):
            signal = arg[2:]
            i += 1
            continue
        # After a selection every other dash word (`--bogus`, `-KILL`,
        # `--list`) is a bad operand that ends option parsing:
        # `kill -9 --bogus -s 0 2` and `kill -9 --list -s 0 2` send KILL.
        # Only `-l`/`-L` still list; `--list`/`--table` are procps options.
        if (
            signal is not None
            and arg.startswith("-")
            and arg not in _KILL_VALUE_OPTS
            and arg not in ("-l", "-L")
        ):
            break
        if arg in _KILL_VALUE_OPTS:
            if i + 1 >= len(args):
                break
            signal = args[i + 1]
            i += 2
            continue
        if arg.startswith("--signal="):
            signal = arg.split("=", 1)[1]
        elif i == 0 and re.fullmatch(r"-[0-9]+", arg):
            signal = arg[1:]
        elif (
            i == 0
            and re.fullmatch(r"-[A-Za-z][A-Za-z0-9+]*", arg)
            and arg not in _KILL_LIST_OPTS
        ):
            # A leading named signal (`-KILL`, `-TERM`, `-SIGKILL`) selects the
            # signal like `-9` does, so a later `--signal=0` is a bad operand.
            signal = arg[1:]
        elif not arg.startswith("-") or arg == "-" or re.fullmatch(r"-[0-9]+", arg):
            # The first target ends option parsing, like `--`: in
            # `kill -9 2 -s 0` the signal is already fixed at 9 and `-s`, `0` are
            # operands (`0` signals the whole process group).
            break
        i += 1
    return signal


def _signal_zero(args: list[str], binary: bool = False) -> bool:
    """``kill -0`` and ``kill -s 0`` only test whether a process exists."""
    if not args:
        return False
    if binary:
        return _binary_probe(args)
    signal = _effective_signal(args)
    if signal is None:
        return False
    signal_num = _legal_pid(signal)
    return signal_num == 0


def _unquote(text: str) -> str:
    """Remove shell quoting from a word, keeping the characters inside it as-is.

    Quote pairs are removed wherever they sit, so an option split by quotes
    (``-E"u"``) reads as the option it is. Whitespace and quote characters inside
    a quoted span are kept (``'-p '``, ``-p"'"``). ``$'..'`` and ``$".."`` expand
    to their plain text. Expansions inside the word stay as unresolved source.
    """
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "$" and text[i + 1 : i + 2] in ("'", '"'):
            i += 1  # `$'2'` and `$"2"` expand to the plain text `2`
            continue
        if ch == "\\" and i + 1 < n:
            out.append(text[i + 1])
            i += 2
        elif ch == "'":
            end = text.find("'", i + 1)
            if end < 0:
                out.append(text[i:])
                break
            out.append(text[i + 1 : end])
            i = end + 1
        elif ch == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and text[i + 1 : i + 2] in ('"', "\\", "$", "`"):
                    i += 1
                out.append(text[i])
                i += 1
            i += 1  # closing quote
        else:
            out.append(ch)
            i += 1
    return "".join(out)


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


# Stands in for an unresolved expansion while the literal parts are decoded.
_HOLE = "\x00"
# The same inside a double-quoted string: it never splits the word.
_QHOLE = "\x01"


def _shlex_literal(node: Node, hole: str | None) -> list[str]:
    """Split ``node``'s source the way bash reads it, as shlex words.

    ANSI-C strings are spelled out. If ``hole`` is given, each expansion is
    replaced by it; otherwise expansions must not occur. Raises ``ValueError``
    for unbalanced quotes or a ``$'..'`` we refuse to emulate.
    """
    from ..hooks._credential_words import _decode_ansi_c

    raw = node.text or b""
    edits: list[tuple[int, int, bytes]] = []
    stack = [(node, False)]
    while stack:
        n, quoted = stack.pop()
        if hole is not None and n.type in _EXPANSION_TYPES:
            edits.append(
                (n.start_byte, n.end_byte, (_QHOLE if quoted else hole).encode())
            )
        elif n.type == "ansi_c_string":
            body = (n.text or b"").decode(errors="surrogateescape")[2:-1]
            spelled = shlex.quote(_decode_ansi_c(body))
            edits.append(
                (n.start_byte, n.end_byte, spelled.encode(errors="surrogateescape"))
            )
        else:
            kids = n.children
            for i, c in enumerate(kids[:-1]):
                nxt = kids[i + 1]
                # `k$"i"ll`: a `$"..."` locale string inside a word is the plain
                # string; drop the `$` so shlex does not keep it as a character.
                if (
                    c.type == "$"
                    and nxt.type == "string"
                    and c.end_byte == nxt.start_byte
                ):
                    edits.append((c.start_byte, c.end_byte, b""))
            stack.extend((k, quoted or n.type == "string") for k in kids)
    for start, end, replacement in sorted(edits, reverse=True):
        offset = node.start_byte
        raw = raw[: start - offset] + replacement + raw[end - offset :]
    return shlex.split(raw.decode(errors="surrogateescape"))


def _decode_word(node: Node) -> str:
    """The literal word bash makes of ``node``: ``\\kill``, ``k'i'll`` and
    ``$'\\x6b'ill`` are all ``kill``.

    A word that expands (``$X``, ``$(...)``) is not resolved: it keeps its
    source text, so it still occupies an argument position. Its literal parts
    are decoded into ``_Word.alternatives``.
    """
    text = (node.text or b"").decode(errors="surrogateescape")
    if _has_expansion(node):
        word = _Word(_unquote(text))
        try:
            parts = _shlex_literal(node, _HOLE)
        except ValueError:
            return word
        if len(parts) == 1:
            # An unquoted hole can split the word, so each literal piece may be
            # a word of its own; a quoted one never does (`"1${X}23"` is 123).
            quoted_hole = _QHOLE in parts[0]
            text = parts[0].replace(_QHOLE, "")
            # An empty piece (a hole at the word's edge) is not a word that can
            # vanish: `${X}echo` is `echo` however `X` expands. Only the whole
            # joined text can be empty, and not when a quoted expansion is part
            # of it: `"$X" kill 2` runs the empty command name, it does not
            # drop to `kill 2`.
            joined = text.replace(_HOLE, "")
            word.alternatives = (
                *([] if quoted_hole and not joined else [joined]),
                *(piece for piece in text.split(_HOLE) if piece),
            )
        return word
    try:
        parts = _shlex_literal(node, None)
    except ValueError:  # unbalanced quotes, or a `$'..'` we refuse to emulate
        return _unquote(text)
    return parts[0] if len(parts) == 1 else _unquote(text)


# The protected PID set, computed on first use.
_Protected = Callable[[], set[int]]
# Unquoted characters that end a word for brace expansion.
_BRACE_BREAK = frozenset(" \t\n;&|()<>")
# A longer sequence keeps only its ends and the protected PIDs inside it.
_BRACE_SEQ_MAX = 256
# A word may expand to at most this many distinct words (`{a,b}{c,d}...` doubles
# with each group). More is refused: dropping any could drop the `kill`.
_BRACE_WORD_MAX = 4096
# All the words one command's braces expand to, so many small words add up:
# 200 words of 4096 each would be a 10 MB re-parse.
_BRACE_TOTAL_MAX = 16384


def _skip_quoted(cmd: str, i: int, in_double: bool = False) -> int:
    """Index just past the escape, quoted span, ``$(...)``, ``${...}`` or
    backtick span at ``cmd[i]``, or ``i``. Bash reads each as one unit when it
    looks for the end of a brace expression. ``in_double``: ``cmd[i]`` is inside
    a ``"..."``, where ``$'`` is two plain characters (not an ANSI-C string)
    and a ``'`` is a literal (not a quoted span)."""
    ch = cmd[i]
    if ch == "\\":
        return i + 2
    if ch == "`":
        end = cmd.find("`", i + 1)
        return i if end < 0 else end + 1
    if ch == "$" and cmd[i + 1 : i + 2] in ("(", "{"):
        opener = cmd[i + 1]
        close = ")" if opener == "(" else "}"
        depth, j = 0, i + 2
        # Count nesting: `$((1+1))` and `${X:-${Y}}` end at the matching bracket.
        while j < len(cmd) and (cmd[j] != close or depth):
            k = _skip_quoted(cmd, j)
            if k != j:
                j = k
                continue
            depth += (cmd[j] == opener) - (cmd[j] == close)
            j += 1
        return j + 1
    if in_double and ch == "'":
        return i
    ansi = ch == "$" and cmd[i + 1 : i + 2] == "'" and not in_double
    if ch in "'\"" or ansi:
        quote = "'" if ansi else ch
        escapes = ansi or quote == '"'  # a plain '...' has no escapes
        j = i + (2 if ansi else 1)
        while j < len(cmd) and cmd[j] != quote:
            # A `$(...)` inside "..." has quotes of its own: `"$(echo ")")"`.
            k = (
                _skip_quoted(cmd, j, in_double=True)
                if quote == '"' and cmd[j] in "$`"
                else j
            )
            if k != j:
                j = k
            else:
                j += 2 if escapes and cmd[j] == "\\" else 1
        # No closing quote (an apostrophe in prose): bash would not read a quoted
        # span either, so treat the character as a literal.
        return i if j >= len(cmd) else j + 1
    return i


def _brace_sequence(body: str, protected: _Protected) -> list[str] | None:
    """The words of a ``{x..y[..step]}`` sequence, or ``None`` if it is not one."""
    try:
        if m := re.fullmatch(r"([-+]?\d+)\.\.([-+]?\d+)(?:\.\.([-+]?\d+))?", body):
            lo, hi, step = int(m[1]), int(m[2]), abs(int(m[3] or 1)) or 1
            vals = range(lo, hi + 1, step) if lo <= hi else range(lo, hi - 1, -step)
            # bash pads every word to the wider endpoint when one has a leading zero.
            width = 0
            if any(re.fullmatch(r"[-+]?0\d+", e) for e in (m[1], m[2])):
                width = max(len(m[1]), len(m[2]))
            if len(vals) > _BRACE_SEQ_MAX:
                # Only which PIDs appear matters, not how many others do. A value
                # can be a middle piece of one (`kill {1..300}2` hits 42 via 4).
                # `0` stays too: a literal suffix makes it a leading-zero PID
                # (`kill {-1..300}2` signals `02`, which is PID 2).
                keep = {vals[0], vals[-1], *([0] if 0 in vals else [])}
                for q in protected():
                    digits = str(q)
                    for i in range(len(digits)):
                        for j in range(i + 1, len(digits) + 1):
                            piece = int(digits[i:j])
                            keep |= {v for v in (piece, -piece) if v in vals}
                # Keep bash's order: `kill -{300..0}` reads `-300` first.
                return [f"{v:0{width}d}" for v in sorted(keep, reverse=lo > hi)]
            return [f"{v:0{width}d}" for v in vals]
        # Bash only reads `{a..e}` as a character sequence when neither end is a digit.
        if m := re.fullmatch(r"([^\\\d])\.\.([^\\\d])(?:\.\.([-+]?\d+))?", body):
            lo, hi, step = ord(m[1]), ord(m[2]), abs(int(m[3] or 1)) or 1
            chars = range(lo, hi + 1, step) if lo <= hi else range(lo, hi - 1, -step)
            return [chr(c) for c in chars[:_BRACE_SEQ_MAX]]
    except (ValueError, OverflowError):  # past Python's int or range limits
        return None
    return None


def _brace_parts(
    cmd: str, start: int, protected: _Protected
) -> tuple[int, list[str]] | None:
    """Read the brace expression at ``cmd[start]``.

    Returns the index of its closing brace and its alternatives, or ``None``
    when bash keeps the braces literal (no top-level comma or sequence, or an
    unquoted space inside).
    """
    depth, i, commas = 0, start + 1, []
    while i < len(cmd):
        j = _skip_quoted(cmd, i)
        if j != i:
            i = j
            continue
        ch = cmd[i]
        if ch in _BRACE_BREAK:
            return None
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
        elif ch == "," and depth == 0:
            commas.append(i)
        i += 1
    else:
        return None
    if commas:
        bounds = [start, *commas, i]
        return i, [cmd[a + 1 : b] for a, b in zip(bounds, bounds[1:])]
    seq = _brace_sequence(cmd[start + 1 : i], protected)
    return (i, seq) if seq else None


class _BraceOverflow(Exception):
    """A word, or a command's words together, expand past ``_BRACE_WORD_MAX`` /
    ``_BRACE_TOTAL_MAX``."""


def _product(
    heads: list[str], mids: list[str], tails: list[str] | None = None
) -> list[str]:
    """``head + mid [+ tail]`` words, repeats kept (``kill -s {2,2}`` signals PID
    2); raises ``_BraceOverflow`` early."""
    out: list[str] = []
    for h in heads:
        for m in mids:
            for t in tails or [""]:
                out.append(h + m + t)
                if len(out) > _BRACE_WORD_MAX:
                    raise _BraceOverflow
    return out


# Brace expressions nested deeper than this stay literal (and recursion stays bounded).
_BRACE_DEPTH_MAX = 32


def _expand_word(word: str, protected: _Protected, depth: int = 0) -> list[str]:
    """The words bash makes of one word with unquoted braces: ``k{i,}ll`` is
    ``kill kll``, and ``{a,b}{c,d}`` is ``ac ad bc bd``."""
    words, done, i = [""], 0, 0
    while i < len(word):
        j = _skip_quoted(word, i)
        if j != i:
            i = j
            continue
        if (
            word[i] == "{"
            and (i == 0 or word[i - 1] != "$")
            and depth < _BRACE_DEPTH_MAX
        ):
            found = _brace_parts(word, i, protected)
            if found is not None:
                close, parts = found
                alts = [
                    w
                    for part in parts
                    for w in _expand_word(part, protected, depth + 1)
                ]
                if len(alts) > _BRACE_WORD_MAX:
                    raise _BraceOverflow
                words = _product(words, [word[done:i]], alts)
                i = done = close + 1
                continue
        i += 1
    return _product(words, [word[done:]])


def _expand_braces(cmd: str, protected: _Protected) -> str:
    """``cmd`` with its unquoted brace expressions expanded, like bash does
    before anything else: ``{kill,1}`` is ``kill 1``.

    Each word is expanded on its own, so braces in one word never use up the
    budget for another: ``echo {a,b} ... ; kill {1,2}`` still sees the kill.
    """
    out: list[str] = []
    i, n, word_start, total = 0, len(cmd), 0, 0

    def flush(end: int) -> None:
        nonlocal total
        word = cmd[word_start:end]
        if "{" not in word:
            out.append(word)
            return
        # A `#` that opens a word would read as a comment once re-parsed.
        words = [
            f"\\{w}" if w.startswith("#") else w for w in _expand_word(word, protected)
        ]
        total += len(words)
        if total > _BRACE_TOTAL_MAX:
            raise _BraceOverflow
        out.append(" ".join(words))

    while i < n:
        if i == word_start and cmd[i] == "#":  # a comment: quotes in it are text
            j = cmd.find("\n", i)
            j = n if j < 0 else j
            out.append(cmd[i:j])
            i = word_start = j
            continue
        j = _skip_quoted(cmd, i)
        if j != i:
            i = min(j, n)
            continue
        if cmd[i] in _BRACE_BREAK:
            flush(i)
            out.append(cmd[i])
            word_start = i + 1
        i += 1
    flush(n)
    return "".join(out)


# Word nodes separated only by backslash-newlines are one word in bash.
_CONTINUATION_RE = re.compile(rb"(?:\\\n)+")


def _command_words(node: Node, src: bytes) -> list[str]:
    words: list[str] = []
    prev_end: int | None = None
    for c in node.named_children:
        if c.text is None or c.type not in _WORD_NODE_TYPES:
            continue
        word = _decode_word(c)
        # tree-sitter splits `k\<newline>ill` into `k` and `ill`; bash removes
        # the backslash-newline first and runs `kill`. Comments are not
        # command words, so a backslash ending a comment is never joined.
        if (
            words
            and prev_end is not None
            and _CONTINUATION_RE.fullmatch(src[prev_end : c.start_byte])
        ):
            word = _join_words(words.pop(), word)
        words.append(word)
        prev_end = c.end_byte
    return words


# Nodes whose body is a script of its own, visited when the walk reaches them.
_SUBSTITUTION_NODE_TYPES = frozenset({"command_substitution", "process_substitution"})


def _error_substitution_body(span: str) -> str | None:
    """Script inside one ``$(...)`` or backtick span, or ``None``.

    ``$((`` is arithmetic, not a command substitution. An unterminated span
    still yields the remainder: tree-sitter recovery can drop the closer
    (``"$(echo $({kill,2}))"`` may leave an ERROR ``$({kill,2}``).
    """
    n = len(span)
    if n < 2:
        return None
    if span[0] == "`":
        end = _skip_quoted(span, 0)
        if end >= 2 and end <= n and span[end - 1] == "`":
            body = span[1 : end - 1]
        else:
            body = span[1:]
    elif span.startswith("$(") and not span.startswith("$(("):
        end = _skip_quoted(span, 0)
        if end >= 3 and end <= n and span[end - 1] == ")":
            body = span[2 : end - 1]
        else:
            body = span[2:]
    else:
        return None
    return body or None


def _expanding_span_inner(span: str) -> str | None:
    """Inner text of a ``"..."``, ``${...}`` or ``$((...))`` span, else ``None``.

    Command substitutions still run in these; not in ``'...'`` or ``$'...'``.
    """
    n = len(span)
    if n >= 2 and span[0] == '"' and span[-1] == '"':
        return span[1:-1]
    if n >= 3 and span.startswith("${") and span.endswith("}"):
        return span[2:-1]
    if n >= 5 and span.startswith("$((") and span.endswith("))"):
        # Arithmetic evaluates the substitutions inside it: `$(( $(kill 2) ))`.
        return span[3:-2]
    return None


def _error_substitution_bodies(text: str, in_double: bool = False) -> list[str]:
    """``$(...)`` / backtick bodies in an ERROR node's text.

    tree-sitter-bash recovers a brace command word as the first word of a
    substitution as ERROR. The node may be the substitution (``$({kill,2})``)
    or a larger recovered span (``echo $($({kill,2}))`` at deep nesting).
    Double-quoted strings and ``${...}`` still expand substitutions, so those
    are scanned too (``"$({kill,2})"``, ``${x:-$({kill,2})}``). Each body is
    strictly shorter than ``text``.
    """
    bodies: list[str] = []
    i, n, word_start = 0, len(text), 0
    while i < n:
        if not in_double and i == word_start and text[i] == "#":
            j = text.find("\n", i)
            i = word_start = n if j < 0 else j
            continue
        j = _skip_quoted(text, i, in_double=in_double)
        if j != i:
            span = text[i:j]
            body = _error_substitution_body(span)
            if body is not None and len(body) < len(text):
                bodies.append(body)
            elif (inner := _expanding_span_inner(span)) is not None and len(
                inner
            ) < len(text):
                # ``"..."`` puts the inner text in a double-quoted context
                # (single quotes are literal); ``${...}`` keeps the caller's.
                bodies.extend(
                    b
                    for b in _error_substitution_bodies(
                        inner, in_double=in_double or span[0] == '"'
                    )
                    if len(b) < len(text)
                )
            i = j
            continue
        if text[i] in _BRACE_BREAK:
            word_start = i + 1
        i += 1
    return bodies


def _find_self_kill_in(
    cmd: str,
    protected: _Protected,
    depth: int = 0,
    skip_substitutions: bool = False,
    seen: set[tuple[str, int, bool]] | None = None,
) -> str | None:
    """``cmd``'s self-kill refusal, or ``None``.

    ``depth > 0`` is a brace-expanded copy of one command. Its ``$(...)`` bodies
    are copied verbatim (braces are not expanded in them), and the walk of the
    text it came from already visits them, so ``skip_substitutions`` leaves them
    out: ``echo {a,b} $(echo {a,b} $(...))`` would otherwise re-parse each level
    once per enclosing level, 2^n parses. Only a well-formed ``command`` earns
    that: for an ``ERROR`` node (a leading brace) tree-sitter's recovery may not
    have read its substitutions as such, and the expanded copy parses cleanly.
    """
    from .shell import _parse_bash

    # The same substitution is reached through the tree and through the raw text.
    # Checking each text once keeps nesting linear.
    seen = set() if seen is None else seen
    if (cmd, depth, skip_substitutions) in seen:
        return None
    seen.add((cmd, depth, skip_substitutions))

    src = cmd.encode(errors="surrogateescape")
    stack = [_parse_bash(src)]
    while stack:
        node = stack.pop()
        # A leading brace (`{kill,2}`) does not parse as a command: it is an ERROR.
        if node.type in ("command", "ERROR"):
            # Braces expand per command, before the command is read: `{kill,2}`
            # is `kill 2`. Doing it per parsed command (not over the script text)
            # keeps heredoc bodies, comments and `$(...)` bodies out of the
            # quote scan: each command inside a substitution is visited below.
            text = (node.text or b"").decode(errors="surrogateescape")
            if node.type == "ERROR":
                # Re-check ``$(...)`` / backtick bodies as their own script.
                # Strict shrink so a malformed node cannot recurse on the same
                # text. Brace ``depth`` is unchanged: this is not an expansion
                # level, and consuming it would miss `{kill,2}` after a deep
                # nest of `$()`.
                for body in _error_substitution_bodies(text):
                    if len(body) < len(cmd) and (
                        found := _find_self_kill_in(body, protected, depth, seen=seen)
                    ):
                        return found
            if depth < _BRACE_DEPTH_MAX and "{" in text:
                expanded = _expand_braces(text, protected)
                if expanded != text and (
                    found := _find_self_kill_in(
                        expanded, protected, depth + 1, node.type == "command", seen
                    )
                ):
                    return found
        if node.type == "command":
            words = _command_words(node, src)
            for stripped, wrappers in _peel_wrappers(words):
                if not stripped or not any(
                    _is_kill_word(w) for w in _spellings(stripped[0])
                ):
                    continue
                args = stripped[1:]
                probe = _signal_zero(args, binary=_runs_kill_binary(stripped, wrappers))
                for target in [] if probe else _kill_targets(args):
                    # bash's kill accepts surrounding whitespace and a leading
                    # `+`, so `kill +2` and `kill ' 2'` signal PID 2.
                    for spelling in _spellings(target):
                        target_pid = _legal_pid(spelling)
                        if target_pid is not None and abs(target_pid) in protected():
                            pid = abs(target_pid)
                            what = (
                                "PID 1"
                                if pid == 1
                                else f"PID {pid} (gptme or an ancestor of it)"
                            )
                            return (
                                f"Not run: `kill {' '.join(args)}` would signal "
                                f"{what}, which would kill gptme itself. No part of "
                                f"this script was run.\n\n{_job_stop_hint()}"
                            )
        if skip_substitutions and node.type in _SUBSTITUTION_NODE_TYPES:
            continue
        # A well-parsed ``"..."`` / ``${...}`` can hide a brace command word
        # that tree-sitter recovered as a raw_string or a truncated ERROR
        # (``"${x:-'$({kill,2})'}"``, ``"$(echo $({kill,2}))"``). Scan the
        # node text; children are covered by the extracted bodies.
        if node.type in ("string", "expansion") and not skip_substitutions:
            text = (node.text or b"").decode(errors="surrogateescape")
            for body in _error_substitution_bodies(
                text, in_double=node.type == "string"
            ):
                if len(body) < len(cmd) and (
                    found := _find_self_kill_in(body, protected, depth, seen=seen)
                ):
                    return found
        stack.extend(reversed(node.children))
    return None


def find_self_kill(cmd: str) -> str | None:
    """Return a refusal message if ``cmd`` runs a ``kill`` that hits gptme."""
    # Cheap prefilter. Quotes, backslashes and backslash-newlines can split the
    # word (`k'i'll`), an ANSI-C string can spell it (`$'\\x6b'ill`), and a glob
    # or brace expression can produce it (`/bin/k?ll`, `{kill,1}`).
    plain = re.sub(r"\\\n|[\\'\"$]", "", cmd)
    if not re.search(r"kill|[*?\[{]", plain) and "$'" not in cmd:
        return None
    # Looked up only once a kill target or a long brace sequence needs it: on
    # macOS each ancestor costs a `ps` call, and the prefilter now lets every
    # glob or brace through.
    protected: _Protected = functools.cache(protected_pids)
    try:
        return _find_self_kill_in(cmd, protected)
    except (_BraceOverflow, RecursionError):
        return (
            "Not run: the brace expressions, expansions or line continuations in "
            f"this script make too many words (over {_BRACE_WORD_MAX} in one word "
            f"or {_BRACE_TOTAL_MAX} in one command) or nest too deep, too many to "
            "check for a `kill` of gptme "
            "itself. Split it into smaller expressions. No part of this script "
            "was run."
        )
