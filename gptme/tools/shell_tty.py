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

# gptme's own commands run between two lines of a script and overwrite PIPESTATUS.
# Bash ignores assignments to it, so only a pipeline of the same length, with the
# saved exit codes, brings it back.
_PIPELINE = (
    "{ case ${#__gptme_pipe[@]} in "
    + " ".join(
        f"{n}) "
        + " | ".join(f"(builtin exit ${{__gptme_pipe[{i}]}})" for i in range(n))
        + " ;;"
        for n in range(1, 17)
    )
    + " esac; }"
)
# `$?` can differ from the pipeline's own status, as after `! false`. If it does, the
# pipeline runs again with `!`, which leaves PIPESTATUS alone. On the left side of `||`
# or `&&`, a failure neither ends the shell under `set -e` nor runs an ERR trap. That is
# all the `|| :` is for: up to Bash 5.0, `!` alone doesn't stop the trap.
RESTORE_PIPESTATUS = (
    f"{{ case $__gptme_rc in 0) {_PIPELINE} || ! {_PIPELINE} || : ;; "
    f"*) {_PIPELINE} && ! {_PIPELINE} ;; esac; }} 2>/dev/null"
)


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


def needs_background_pid(command: str) -> bool:
    """Whether ``command`` uses the ``$!`` of an earlier line, which can't be set."""
    if "!" not in command:
        return False
    nodes = [_parse_bash(command.encode("utf-8"))]
    found = False
    while nodes:
        node = nodes.pop()
        if node.type == "&":
            return False  # a job of its own
        if node.type in ("simple_expansion", "expansion"):
            found = found or node.text in (b"$!", b"${!}")
        nodes.extend(node.children)
    return found


def save_state(path: str, *, removals: bool = False) -> str:
    """Bash that writes all state of the shell that a command can depend on to ``path``.

    Every variable is in there, secrets too, so the file must stay private: the
    caller puts it in a directory for its owner only and deletes it after the command.
    If the command deleted that directory, nothing is written, not even if there is
    something else of the same name now: another user's directory, or a link.
    """
    folder, file = shlex.quote(str(Path(path).parent)), shlex.quote(path)
    gone = "builtin printf '%s\\n' \"$__gptme_gone\"; builtin unset -v __gptme_gone; "
    return (
        f"builtin test ! -L {folder} && builtin test -O {folder} && "
        # Made here, as the umask of the command may let others read it.
        f"( builtin umask 077; builtin : >| {file} ) 2>/dev/null && "
        f"{{ {gone if removals else ''}"
        # After `set -a`, each variable that is read would be exported. And `cd` sets
        # OLDPWD, which comes back below if there is one.
        "builtin printf 'builtin set +a; builtin cd -- %q; builtin unset -v OLDPWD\\n' "
        '"$(builtin pwd -P)"; '
        "builtin printf 'builtin set --'; "
        "if [ $# -gt 0 ]; then builtin printf ' %q' \"$@\"; fi; builtin echo; "
        "builtin umask -p; "
        "builtin declare -p; builtin declare -f; "
        # ``-f`` leaves out which functions are exported.
        "builtin declare -Fx; builtin shopt -p; builtin set +o; "
        f"builtin echo '{_COMPLETE}'; }} >| {file} 2>/dev/null"
    )


def load_state(path: str) -> str:
    """Bash that reads what :func:`save_state` wrote.

    Bash's own readonly variables (``UID``, ``PPID``) are in there too. Setting them
    fails, which changes nothing and isn't worth a message.
    """
    return f"{{ . {shlex.quote(path)} || builtin :; }} 2>/dev/null"


def is_complete(path: str) -> bool:
    """Whether :func:`save_state` got to the end, e.g. without filling the disk.

    The command can have been stopped before that, or have deleted the file itself,
    as ``sudo rm -rf /tmp/*`` does.
    """
    try:
        if Path(path).parent.is_symlink() or Path(path).stat().st_uid != os.geteuid():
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
    'if builtin declare -F "$__gptme_n" >/dev/null; '
    # Those that are still exported become so again with the new state.
    "then builtin printf 'builtin export -fn %q\\n' \"$__gptme_n\"; "
    "else builtin printf 'builtin unset -f %q\\n' \"$__gptme_n\"; fi; "
    'elif [ "$__gptme_n" != _ ] && '
    f'! {{ {_ATTRIBUTES} && [ "$__gptme_d" = "$__gptme_a" ]; }}; then '
    'case "$__gptme_a" in *n*) __gptme_k=n;; esac; '
    'builtin printf \'builtin unset -%s %q\\n\' "$__gptme_k" "$__gptme_n"; fi; '
    'done <<< "$__gptme_before"'
)


def write_script(command: str, path: str, script: str) -> str | None:
    """Write ``command`` to ``script``, to run with the state in ``path``.

    Returns the Bash that runs it, or None if the file can't be written. It is a file
    because Linux limits an argument to 128 KiB. Afterwards ``path`` has the state that
    the command left. It is emptied in between, so if the command is stopped,
    :func:`is_complete` doesn't take the old state for the new one.

    What comes before ``command`` is on one line: after ``set -v``, Bash prints each
    line that it reads. The one after ``command`` does show then, but PIPESTATUS is
    gone once the ``eval`` ends. ``set -x`` is paused around the command.
    """
    result = '__gptme_rc=$? __gptme_pipe=("${PIPESTATUS[@]}")'
    save = (
        f"__gptme_gone=$({_REMOVALS}); "
        "builtin unset -v __gptme_before __gptme_k __gptme_n __gptme_done; "
        # Under ``set -e``, a failure here must not replace the command's status.
        f"{{ {save_state(path, removals=True)}; }} || builtin :; "
        "builtin exit $__gptme_rc"
    )
    # ``exit``, or a failure under ``set -e``, ends this Bash within the ``eval``. In a
    # function, its arguments and local variables would pass for the shell's own.
    on_exit = (
        f"{{ {result}; builtin trap - EXIT; "
        f'if [ "${{#FUNCNAME[@]}}" -eq 0 ]; then {save}; fi; '
        "builtin exit $__gptme_rc; } 2>/dev/null"
    )
    # A backslash at the end would join the next line to the command.
    end = "\n\n" if command.endswith("\\") else "\n"
    text = (
        # Bash keeps its whole ``-c`` text in this variable. The shell has no such one.
        "{ builtin unset -v BASH_EXECUTION_STRING; "
        f"{load_state(path)}; __gptme_trace=${{-//[!vx]/}}; builtin set +vx; "
        f"builtin : >| {shlex.quote(path)} || builtin :; "
        f"__gptme_before={_NAMES}; builtin trap {shlex.quote(on_exit)} EXIT; "
        # Not for the programs that the command starts, whatever ``set -a`` says.
        "builtin export -n __gptme_before __gptme_trace; "
        'builtin test -z "$__gptme_trace" || builtin set "-$__gptme_trace"; '
        f'builtin : "${{__gptme_last_arg:-}}"; }} 2>/dev/null; '
        f"{RESTORE_PIPESTATUS}\n{command}{end}"
        f"{{ {result} __gptme_done=1; }} 2>/dev/null"
    )
    try:
        Path(script).write_bytes(os.fsencode(text))
    except OSError:
        return None
    return (
        f'builtin eval -- "$(<{shlex.quote(script)})"; '
        # After a syntax error, the line that keeps the result didn't run.
        '{ __gptme_n=$?; builtin test -n "${__gptme_done:-}" || '
        "{ __gptme_rc=$__gptme_n; __gptme_pipe=($__gptme_n); }; "
        # The command may have set a trap of its own, which then runs after this.
        'case "$(builtin trap -p EXIT)" in *__gptme_rc*) builtin trap - EXIT;; esac; '
        f"{save}; }} 2>/dev/null"
    )
