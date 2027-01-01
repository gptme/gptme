"""grep's options, and the variables that change how it reads them."""

import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from ._command_start import (
    _ENV_FLAGS,
    _ENV_VALUE_OPTIONS,
    env_command_index,
    sudo_command_index,
)
from ._credential_captured_stdin import _REDIRECT_TYPES, hoisted_operands
from ._credential_output import _wrapper_command_index
from ._credential_words import _decode_ansi_c, _UnsplittableWord

# With POSIXLY_CORRECT set, the options end at the first other word. GREP_OPTIONS holds
# further options (GNU grep before 3.6). In gptme's shell neither can be set, so a
# command can only set them for a program or another shell that it starts.
GREP_VARIABLES = ("POSIXLY_CORRECT", "GREP_OPTIONS")

# The short options of GNU grep. Its undocumented `-X` takes a value and that of BSD grep
# takes none, so it is left out: which words are options is unclear after it.
GREP_SHORT_OPTIONS = frozenset("0123456789ABCDEFGHILPRTUVZabcdefhilmnoqrsuvwxyz")
BSD_GREP_SHORT_OPTIONS = GREP_SHORT_OPTIONS | set("JMOSp")

# GNU grep's long options, all of them: which short forms are unique depends on it.
GREP_LONG_OPTIONS = frozenset(
    f"--{name}"
    for name in (
        "after-context basic-regexp before-context binary binary-files byte-offset "
        "color colour context count dereference-recursive devices directories "
        "exclude exclude-dir exclude-from extended-regexp file files-with-matches "
        "files-without-match fixed-regexp fixed-strings group-separator help "
        "ignore-case include initial-tab invert-match label line-buffered "
        "line-number line-regexp max-count no-filename no-group-separator "
        "no-ignore-case no-messages null null-data only-matching perl-regexp quiet "
        "recursive regexp silent text unix-byte-offsets version with-filename "
        "word-regexp"
    ).split()
)
GREP_DIRECTORY_ACTIONS = frozenset({"read", "recurse", "skip"})
GREP_SAME_OPTION = {"--fixed-regexp": "--fixed-strings", "--colour": "--color"}

# Commands that set variables or options of the shell by a name in their arguments.
_SETTERS = frozenset(
    "declare env eval export local readonly set shopt sudo typeset".split()
)
_SHELLS = frozenset("bash dash ksh sh zsh".split())
_ALL_EXPORTED = re.compile(r"-[A-Za-z]*a[A-Za-z]*|allexport")
# With `declare -n`, the name that is set stands in the value of another variable.
_NAME_REFERENCE = re.compile(r"-[A-Za-z]*n[A-Za-z]*")
# What can put a name together. After `set -a` any arithmetic can assign to it (`((`,
# `let`, a subscript, `[[ n -eq 1 ]]`, also through the value of n), as can `read`,
# which takes the name from a pipe or a file.
_PUTS_TOGETHER = re.compile(
    rb"[$`]|\+=|\{[^\s}]|<\(|printf|\b(?:read|mapfile|readarray)\b"
)
# After `set -k`, `grep x NAME=value` sets the variable instead of reading a file.
_KEYWORD = re.compile(rb"\b(?:set|shopt)\b[^;\n]*?(?:\s-[A-Za-z]*k|keyword)")
_ANSI_C_STRING = re.compile(r"\$'((?:[^'\\]|\\.)*)'", re.DOTALL)
_EXPANSION = re.compile(r"\$\{[^{}]*\}|\$\([^()]*\)|`[^`]*`|\$\w+|\$[@*#?!$-]")


def full_long_option(
    name: str, options: frozenset[str], same: dict[str, str] | None = None
) -> str:
    """Complete a long option the way getopt_long does: any unique start counts.

    An ambiguous or unknown name is returned as it is; the program refuses it.
    ``same`` maps second names of an option to the first one.
    """
    same = same or {}
    if name in options:
        return same.get(name, name)
    found = {same.get(option, option) for option in options if option.startswith(name)}
    return found.pop() if len(found) == 1 else name


def full_grep_option(name: str, *, bsd: bool) -> str:
    """Complete a long option of grep, with ``bsd`` also as the one of macOS does."""
    name = full_long_option(name, GREP_LONG_OPTIONS, GREP_SAME_OPTION)
    # GNU grep has no --include-dir, and finds `--exclude-` ambiguous.
    if bsd and name.startswith(("--include-", "--exclude-")):
        name = full_long_option(name, frozenset({"--include-dir", "--exclude-dir"}))
    return name


def raw_option_value(raw: str, prefix_length: int) -> str:
    """Remove a decoded option prefix while retaining the value's shell quoting."""
    quote = ""
    index = 0
    consumed = 0
    while index < len(raw) and consumed < prefix_length:
        char = raw[index]
        if char == quote:
            quote = ""
        elif char in "\"'" and not quote:
            quote = char
        else:
            if char == "\\" and quote != "'":
                following = raw[index + 1 : index + 2]
                if following == "\n":
                    index += 2
                    continue
                if not quote or following in {"$", "`", '"', "\\"}:
                    index += 1
            consumed += 1
        index += 1
    # If the option prefix ended inside quotes, reopen them for the suffix.
    return quote + raw[index:]


def _commands(root: Any) -> Iterator[Any]:
    pending = [root]
    while pending:
        node = pending.pop()
        pending.extend(node.named_children)
        if node.type in {"command", "declaration_command"}:
            yield node


def _outside_searches(root: Any, readers: Iterable[str]) -> str:
    """The script without its quotes and the literal words given to a reader.

    `grep -r GREP_OPTIONS .` searches for the name, it doesn't set the variable.
    """
    source = root.text or b""
    if _KEYWORD.search(re.sub(rb"[\"'\\]", b"", source)):
        readers = ()
    cuts: list[tuple[int, int]] = []
    for node in _commands(root):
        name = node.child_by_field_name("name")
        if name is None or Path(os.fsdecode(name.text or b"")).name not in readers:
            continue
        cuts.extend(
            (child.start_byte, child.end_byte)
            for child in node.children_by_field_name("argument")
            if not set(b"$`(") & set(child.text or b"")
        )
    kept = bytearray()
    position = root.start_byte
    for start, end in sorted(cuts):
        if start >= position:
            kept += source[position - root.start_byte : start - root.start_byte]
            position = end
    kept += source[position - root.start_byte :]

    def decode(match: re.Match[str]) -> str:
        try:
            return _decode_ansi_c(match[1])
        except _UnsplittableWord:
            return match[1]

    text = _ANSI_C_STRING.sub(decode, kept.decode(errors="replace"))
    return re.sub(r"[\"'\\\n]", "", text.replace('$"', '"'))


def _settings(name: str, words: list[str]) -> list[str]:
    """The words that can set a variable: not those for the program env or sudo starts."""
    if name == "sudo":
        return words[: sudo_command_index(words, _wrapper_command_index)]
    if name == "env":
        index = env_command_index(words)
        if words[index : index + 1] == ["["] or not words[index:]:
            return words[:index]
        # Behind an option that isn't known here, such as -S, any word can be one.
        return words if words[index].startswith("-") else words[: index + 1]
    return words


def _stays_one_word(node: Any) -> bool:
    """Whether the shell makes exactly one word of it. `"$@"` and `"${!x}"` can be more."""
    parts = node.children if node.type == "concatenation" else [node]
    return all(
        part.type == "raw_string"
        or not set(b"@!" if part.type == "string" else b"$`{*?[")
        & set(part.text or b"")
        for part in parts
    )


def _option_words(name: str, words: list[str]) -> set[int]:
    """Indexes of the options that env or sudo surely reads as such, and their values.

    Behind the first word that isn't one, only the settings are of interest.
    """
    index = 0
    while index < len(words) and words[index].startswith("-") and words[index] != "--":
        if name == "sudo":
            end = _wrapper_command_index(name, words[index : index + 1])
            if end is None or end < 1:  # unknown, or `-`, which is no option
                break
        elif name == "env" and (
            words[index] in _ENV_VALUE_OPTIONS | _ENV_FLAGS
            or words[index].startswith(("-u", "-C", "--unset=", "--chdir="))
        ):
            end = 2 if words[index] in _ENV_VALUE_OPTIONS else 1
        else:
            break
        index += end
    return set(range(min(index, len(words))))


def _without_redirects(node: Any) -> Iterator[Any]:
    """The words of a command, with those that the parser put into a redirect."""
    for child in node.children:
        if child.type in _REDIRECT_TYPES:
            yield from hoisted_operands([child])
        else:
            yield child


def _exports_a_computed_name(root: Any) -> bool:
    """Whether a command may export something whose name the shell has yet to fill in."""
    exports_all = False
    for node in _commands(root):
        nodes = list(_without_redirects(node))
        words = [re.sub(r"[\"'\\]", "", os.fsdecode(n.text or b"")) for n in nodes]
        for index, word in enumerate(words):
            name, following = Path(word).name, words[index + 1 :]
            if name in {"set", "shopt"} or name in _SHELLS:
                exports_all |= any(_ALL_EXPORTED.fullmatch(w) for w in following)
                if exports_all and name in _SHELLS:
                    return True  # its script is read on its own, without this option
            if name not in _SETTERS:
                continue
            if word == "set" and following[:1] == ["--"]:
                break  # `set -- $words` sets the positional parameters only
            # The user in `sudo -u "$USER"` is no name of a variable.
            values = _option_words(name, following)
            following = _settings(name, following)
            names = [
                w.partition("=")[0].replace("{}", "")
                for i, w in enumerate(following)
                if i not in values or not _stays_one_word(nodes[index + 1 + i])
            ]
            if any(set("$`{*?[") & set(w) for w in names):
                return True
            if name in {"declare", "local", "typeset"} and any(
                _NAME_REFERENCE.fullmatch(w) for w in following
            ):
                return True
    source = root.text or b""
    unquoted = re.sub(rb"[\"'\\]", b"", source)
    return exports_all and any(map(_PUTS_TOGETHER.search, (source, unquoted)))


def grep_environment(roots: Iterable[Any], readers: Iterable[str]) -> tuple[bool, bool]:
    """Whether a script may turn POSIX mode on, and whether it may set GREP_OPTIONS.

    `set -a; set -o posix` exports POSIXLY_CORRECT without naming it. A computed name
    counts for POSIX mode only: that costs a second reading, GREP_OPTIONS a refusal, and
    `eval "$(brew shellenv)"; grep ...` must not be refused. So a script that puts the
    name GREP_OPTIONS together from variables is not noticed.
    """
    posix = "POSIXLY_CORRECT" in os.environ
    sets_options = False
    for root in roots:
        text = _outside_searches(root, readers)
        # `POSI${x}XLY_CORRECT` is the name if x is empty.
        for reading in (text, _EXPANSION.sub("", text)):
            posix |= "posix" in reading.lower()
            sets_options |= "GREP_OPTIONS" in reading
        posix = posix or _exports_a_computed_name(root)
    return posix, sets_options
