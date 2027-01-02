"""Commands that ask for a password at the terminal, such as ``sudo``.

The persistent shell has no terminal, so :class:`gptme.tools.shell.ShellSession`
runs these in a second Bash that has one. This module decides which commands those
are, and carries the shell's state to the second Bash and back. Without the state,
``DIR=/opt/app`` followed by ``sudo rm -rf "$DIR"/cache`` deletes ``/cache``.
"""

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
    """Bash that writes folder, variables, functions and options to ``path``.

    Every variable is in there, secrets too, so the file must stay private: the
    caller makes it readable for its owner only and deletes it after the command.
    """
    gone = "builtin printf '%s\\n' \"$__gptme_gone\"; builtin unset -v __gptme_gone; "
    return (
        f"{{ {gone if removals else ''}"
        "builtin printf 'builtin cd -- %q\\n' \"$(builtin pwd -P)\"; "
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
    """Whether :func:`save_state` got to the end, e.g. without filling the disk."""
    return Path(path).read_bytes().endswith(_COMPLETE.encode() + b"\n")


# The names of all variables (v) and functions (f) that are set.
_NAMES = (
    "$(builtin compgen -v | while IFS= read -r __gptme_n; do "
    'if builtin declare -p "$__gptme_n" >/dev/null 2>&1; then '
    'builtin echo "v $__gptme_n"; fi; done; '
    "builtin compgen -A function | while IFS= read -r __gptme_n; do "
    'builtin echo "f $__gptme_n"; done; builtin :)'
)

# For each name in $__gptme_before: what removes it if it is gone, or else its
# export mark, which ``declare -p`` can set but not take away.
_REMOVALS = (
    'while IFS=" " read -r __gptme_k __gptme_n; do '
    'if [ "$__gptme_k" = f ]; then '
    'builtin declare -F "$__gptme_n" >/dev/null || '
    "builtin printf 'builtin unset -f %q\\n' \"$__gptme_n\"; "
    'elif builtin declare -p "$__gptme_n" >/dev/null 2>&1; then '
    "builtin printf 'builtin export -n %q\\n' \"$__gptme_n\"; "
    "else builtin printf 'builtin unset -v %q\\n' \"$__gptme_n\"; fi; "
    'done <<< "$__gptme_before"'
)


def with_state(command: str, path: str) -> str:
    """``command`` with the state in ``path``, which it updates unless it exits."""
    return (
        f"{{ {load_state(path)}; __gptme_before={_NAMES}; "
        'builtin : "${__gptme_last_arg:-}"; } 2>/dev/null\n'
        f"{command}\n"
        f"{{ __gptme_rc=$?; __gptme_gone=$({_REMOVALS}); "
        "builtin unset -v __gptme_before __gptme_k __gptme_n; "
        f"{save_state(path, removals=True)}; "
        "builtin exit $__gptme_rc; } 2>/dev/null"
    )
