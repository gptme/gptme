"""Commands that ask for a password at the terminal, such as ``sudo``.

The persistent shell has no terminal, so :class:`gptme.tools.shell.ShellSession`
runs these in a second Bash that has one. This module decides which commands those
are, and carries the shell's state to the second Bash and back. Without the state,
``DIR=/opt/app`` followed by ``sudo rm -rf "$DIR"/cache`` deletes ``/cache``.
"""

import os
import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from ..guards._bash_parse import _parse_bash
from .shell_selfkill import _WRAPPERS, _takes_next_word

if TYPE_CHECKING:
    from tree_sitter import Node

_COMPLETE = "# gptme: complete"


def _simple_commands(node: "Node") -> Iterator[list[str]]:
    """The words of every simple command below ``node``, without assignments."""
    if node.type == "command":
        yield [
            child.text.decode("utf-8", "replace").strip("'\"")
            for child in node.children
            if child.type != "variable_assignment" and child.text
        ]
    for child in node.children:
        yield from _simple_commands(child)


def _sudo_prompts(words: list[str]) -> bool:
    """Whether this is a ``sudo`` that asks for the password at the terminal.

    Only sudo's own options count: the ``-n`` of ``sudo tail -n 50`` is tail's.
    """
    if not words or words[0] != "sudo":
        return False
    valued = _WRAPPERS["sudo"]
    rest = iter(words[1:])
    for word in rest:
        if word == "--" or not word.startswith("-"):
            break
        if word in ("--stdin", "--non-interactive"):
            return False
        if not word.startswith("--"):
            for letter in word[1:]:
                if letter in "Sn":
                    return False
                if f"-{letter}" in valued:
                    break  # the rest of the word is this option's value
        if _takes_next_word(word, valued):
            next(rest, None)
    return True


def asks_for_password(command: str) -> bool:
    """Whether any part of ``command`` is a ``sudo`` that may ask for a password."""
    if "sudo" not in command:
        return False
    root = _parse_bash(command.encode("utf-8"))
    return any(_sudo_prompts(words) for words in _simple_commands(root))


def save_state(path: str, *, removals: bool = False) -> str:
    """Bash that writes all state of the shell that a command can depend on to ``path``.

    Every variable is in there, secrets too, so the file must stay private: the
    caller puts it in a directory for its owner only and deletes it after the command.
    If the command deleted that directory, nothing is written, not even if another
    user has made a new one of the same name.
    """
    gone = "builtin printf '%s\\n' \"$__gptme_gone\"; builtin unset -v __gptme_gone; "
    return (
        f"builtin test -O {shlex.quote(str(Path(path).parent))} && "
        f"{{ {gone if removals else ''}"
        "builtin printf 'builtin cd -- %q\\n' \"$(builtin pwd -P)\"; "
        "builtin printf 'builtin set --'; "
        "if [ $# -gt 0 ]; then builtin printf ' %q' \"$@\"; fi; builtin echo; "
        "builtin umask -p; "
        "builtin declare -p; builtin declare -f; builtin shopt -p; builtin set +o; "
        f"builtin echo '{_COMPLETE}'; }} >| {shlex.quote(path)} 2>/dev/null"
    )


def load_state(path: str) -> str:
    """Bash that reads what :func:`save_state` wrote.

    Bash's own readonly variables (``UID``, ``PPID``) are in there too. Setting them
    fails, which changes nothing and isn't worth a message.
    """
    return f"{{ . {shlex.quote(path)} || builtin :; }} 2>/dev/null"


def is_complete(path: str) -> bool:
    """Whether :func:`save_state` got to the end, e.g. without filling the disk.

    The command itself can have deleted the file, as ``sudo rm -rf /tmp/*`` does.
    """
    try:
        if Path(path).stat().st_uid != os.geteuid():
            return False
        return Path(path).read_bytes().endswith(_COMPLETE.encode() + b"\n")
    except OSError:
        return False


# Sets __gptme_d to the attributes of variable $__gptme_n, such as ``-ax``, with a
# ``=`` if it has a value. Fails if there is no such variable.
_ATTRIBUTES = (
    '__gptme_d=$(builtin declare -p "$__gptme_n" 2>/dev/null) && '
    "{ __gptme_d=${__gptme_d#declare }; "
    'case "$__gptme_d" in *=*) __gptme_d="${__gptme_d%% *}=";; '
    '*) __gptme_d="${__gptme_d%% *}";; esac; }'
)

# All variables (v), with their attributes, and functions (f) that are set.
_NAMES = (
    "$(builtin compgen -v | while IFS= read -r __gptme_n; do "
    f"if {_ATTRIBUTES}; then "
    'builtin echo "v $__gptme_n $__gptme_d"; fi; done; '
    "builtin compgen -A function | while IFS= read -r __gptme_n; do "
    'builtin echo "f $__gptme_n"; done; builtin :)'
)

# Removes each name in $__gptme_before that is gone or has other attributes now.
# ``declare -p`` can add attributes, but not take one away, nor turn a list into an
# associative array, so such a variable is made anew. The others stay: Bash's own,
# like FUNCNAME, would lose their meaning.
_REMOVALS = (
    'while IFS=" " read -r __gptme_k __gptme_n __gptme_a; do '
    'if [ "$__gptme_k" = f ]; then '
    'builtin declare -F "$__gptme_n" >/dev/null || '
    "builtin printf 'builtin unset -f %q\\n' \"$__gptme_n\"; "
    'elif [ "$__gptme_n" != _ ] && '
    f'! {{ {_ATTRIBUTES} && [ "$__gptme_d" = "$__gptme_a" ]; }}; then '
    'case "$__gptme_a" in *n*) __gptme_k=n;; esac; '
    'builtin printf \'builtin unset -%s %q\\n\' "$__gptme_k" "$__gptme_n"; fi; '
    'done <<< "$__gptme_before"'
)


def with_state(command: str, path: str) -> str:
    """``command`` with the state in ``path``, which it updates unless it exits.

    All on one line but for ``command``: after ``set -v``, Bash prints each line that
    it reads. ``set -x`` is paused too, or it would show the ``eval``.
    """
    traced = (
        '{ builtin test -z "$__gptme_trace" || builtin set "-$__gptme_trace"; '
        f'builtin : "${{__gptme_last_arg:-}}"; }} 2>/dev/null\n{command}'
    )
    return (
        # Bash keeps its whole ``-c`` text in this variable. The shell has no such one.
        "{ builtin unset -v BASH_EXECUTION_STRING; "
        f"{load_state(path)}; __gptme_trace=${{-//[!vx]/}}; builtin set +vx; "
        f"__gptme_before={_NAMES}; }} 2>/dev/null; "
        f"builtin eval -- {shlex.quote(traced)}; "
        f"{{ __gptme_rc=$?; __gptme_gone=$({_REMOVALS}); "
        "builtin unset -v __gptme_before __gptme_k __gptme_n; "
        f"{save_state(path, removals=True)}; "
        "builtin exit $__gptme_rc; } 2>/dev/null"
    )
