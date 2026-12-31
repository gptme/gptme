"""Where the command starts after the settings that ``env`` and ``sudo`` take."""

import re
from collections.abc import Callable

from ._credential_words import SplitWord

_ENV_VALUE_OPTIONS = {"-u", "--unset", "-C", "--chdir"}
_ENV_FLAGS = {"-i", "--ignore-environment", "-0", "--null"}
# sudo takes any word with a `=` that doesn't start with a slash. `$X=a/tool` and
# `{/x,y}=a/tool` may expand to a path, which sudo runs. A glob can match a file called
# `NAME=value`.
_SUDO_SETTING = re.compile(
    r"[^-/=$`~{][^=$`{]*=|[^-/=~][^/=]*=[^/]*\Z|(?!-)[^/~]*[*?][^/]*\Z"
    # `A${x}=a/tool` starts with a letter, so it can't be such a path. A `=` inside of
    # the expansion doesn't count: `a${x:=b}/tool`.
    r"|[^-/=$`~{](?:[^=$`{]|\$[\w@*#?!$-]|\$\{[^{}]*\}|\$\([^()]*\)|`[^`]*`)*=",
    re.DOTALL,
)

# Further options of env, which count behind an expansion: `env $x -v tool`. Any other
# option there belongs to the program that the expansion names, since env has no such one.
_ENV_SPLIT = re.compile(r"-[i0v]*S.*|--s.*", re.DOTALL)
_ENV_MORE_FLAGS = re.compile(
    r"-[i0v]+|-[i0v]*[uCaP].+|--(?:ig|nu|de|bl|li|un.*=|ch.*=|ar.*=).*", re.DOTALL
)
_ENV_MORE_VALUES = re.compile(r"-[i0v]*[uCaP]|--(?:un|ch|ar)[^=]*")

# `A=${x:-1 tool}`: what stands before, inside and behind such an expansion.
# Each one costs a pass over the words before it, so there is a limit.
_MAX_DEFAULT_WORDS = 20
_DEFAULT_WORDS = re.compile(r"([^$`]*)\$\{[^-+=:}]+:?[-+=]\s*(.*)\}([^}]*)", re.DOTALL)

# `A=$(echo x tool)`: echo and printf print the words that stand there. What any other
# command prints, or what comes out of a pipe, isn't known.
_PRINTED_WORDS = re.compile(
    r"(.*?)(?:\$\(|`)\s*(?:\S*/)?(echo|printf)\s+((?:(?!\$\()[^`|])*)[)`]([^)`]*)",
    re.DOTALL,
)


def _printed(program: str, text: str) -> str:
    """The words that `echo` or `printf` prints, given the text of its arguments."""
    text = re.split(r"\s\d*[<>]|[;&]", text)[0]
    if program == "echo":
        return re.sub(r"\A(?:-[neE]+\s+)+", "", text)
    text = re.sub(r"\A--\s+", "", text)
    return re.sub(r"%[-+ #0-9.*]*\w|\\[nt]", " ", text)


def _expansion_parts(word: str) -> tuple[str, str, str] | None:
    """What stands before, inside and behind an expansion whose words are known."""
    if match := _DEFAULT_WORDS.fullmatch(word):
        before, inner, after = match.groups()
    elif match := _PRINTED_WORDS.fullmatch(word):
        before, program, text, after = match.groups()
        inner = _printed(program, text).strip()
    else:
        return None
    return before, inner, after


def _word_end(args: list[str], index: int) -> int:
    """Index behind a word, whose unquoted ``$(cat a.txt)`` was split at its spaces."""
    if index >= len(args):
        return len(args)
    word = args[index]
    return min(index + (word.span if isinstance(word, SplitWord) else 1), len(args))


def _is_only_expanded(word: str) -> bool:
    """Whether an expansion gives the whole word, not just a folder in front of a name.

    ``$x`` can be nothing at all or ``NAME=value``. ``$HOME/bin/tool`` is a program.
    """
    start = re.search(r"[$`]", word)
    if start is None:
        return False
    before, after = word[: start.start()], re.split(r"[)}`]", word)[-1]
    return "/" not in before and "/" not in after


def _is_env_option(arg: str) -> bool:
    return (
        arg == "--"
        or arg in _ENV_FLAGS | _ENV_VALUE_OPTIONS
        or arg.startswith(("--unset=", "--chdir=", "-u", "-C"))
    )


def env_command_index(args: list[str]) -> int:
    """Index of the program that ``env`` starts, ``len(args)`` if there is none.

    At an option that isn't known here, the index is that of the option.
    """
    index = 0
    options = True
    expanded = None
    while index < len(args):
        end = _word_end(args, index)
        split = index + 1 < end < len(args)
        if split and "=" in args[index] and args[index + 1].startswith("-"):
            # What `A=$(echo -n x printenv)` prints can name a program. An option in it
            # that env doesn't know is refused as one of env's own. With only options
            # that env knows, it is a setting: `A=$(date -u +%F)`.
            unknown = [
                i
                for i in range(index + 1, end)
                if args[i].startswith("-") and not _is_env_option(args[i])
            ]
            if unknown:
                index = unknown[0]
                break
        arg = " ".join(args[index:end])
        if options and arg == "--":
            options = False
        elif options and arg in _ENV_VALUE_OPTIONS:
            end = _word_end(args, end)
        elif options and arg.startswith("-"):
            if not _is_env_option(arg):
                if expanded is None:
                    break
                if _ENV_SPLIT.fullmatch(arg):
                    return index
                if _ENV_MORE_VALUES.fullmatch(arg):
                    end = _word_end(args, end)
                elif not _ENV_MORE_FLAGS.fullmatch(arg):
                    break
        elif arg != "[" and set("=*?[") & set(arg):
            # env takes any word with a `=`, such as `a-b=1`, and a glob can match a
            # file with such a name.
            pass
        elif _is_only_expanded(arg):
            expanded = index
        else:
            return index
        index = end
    # `env "$PYTHON" -m pytest`: with nothing else to start, the expansion is the program.
    return min(index, len(args)) if expanded is None else expanded


def sudo_command_index(
    args: list[str], option_end: Callable[[str, list[str], int], int | None]
) -> int | None:
    """Index of the command that ``sudo`` runs, None if there is none or it is unclear.

    ``option_end`` finds the end of the options, which sudo reads again after each
    setting.
    """
    start = 0
    expanded = None
    while True:
        index = option_end("sudo", args, start)
        if index is None or not 0 <= index < len(args):
            # `sudo "$PYTHON" -m pytest`: the expansion is the program.
            return expanded
        # After `--` a word with a `=` is the command, unless the `--` is the value of
        # an option: `sudo -p -- A=1 tool`.
        options = args[start : index - 1] if index > start else []
        ended = index > start and args[index - 1] == "--"
        ended = ended and option_end("sudo", options, 0) == len(options)
        while True:
            start = _word_end(args, index)
            word = " ".join(args[index:start])
            if not _is_only_expanded(word):
                break
            # `$x` can be nothing at all.
            expanded = index
            if not ended or start >= len(args):
                break
            index = start
        if expanded == index:
            if ended:
                return expanded
        elif ended or not _SUDO_SETTING.match(word):
            return index


def is_only_a_setting(args: list[str], index: int) -> bool:
    """Whether the last word, at `index`, is a setting whose value may name a program.

    Without a command sudo has no use for `A=$x`, but `$x` can be `1 printenv`. In
    `${x:-A=1 tool}` the setting and the program are both in the expansion.
    """
    word = " ".join(args[index : _word_end(args, index)])
    if re.match(r"\$\{\w+:?[-+=]\s*\w[^/=$`]*=.*\s", word, re.DOTALL):
        return True
    return re.match(r"\w[^/=$`]*=", word) is not None and _is_only_expanded(word)


def starts_in_expansion(
    args: list[str], index: int, command_index: Callable[[list[str]], int | None]
) -> bool:
    """Whether a word before the program at `index` can name another program itself.

    In `env ${x:-A=1 tool} file` the expansion holds a setting and the program, and
    `file` is only its operand, as in `env A=$(echo x tool) file`. `command_index` finds
    the program among given words.
    """
    at = seen = 0
    while at < min(index, len(args)):
        end = _word_end(args, at)
        parts = _expansion_parts(" ".join(args[at:end])) if end > at + 1 else None
        if parts:
            seen += 1
            if seen > _MAX_DEFAULT_WORDS:
                return True  # nobody writes that many: refuse it instead of reading on
            before, inner, after = parts
            words = [*args[:at], *(before + inner + after).split()]
            found = command_index(words)
            # `${PYTHON:-uv run python}` starts with the program: that is no setting.
            if found is not None and at < found < len(words):
                return True
        at = end
    return False
