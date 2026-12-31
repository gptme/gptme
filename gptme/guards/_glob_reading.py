"""Read a glob as bash and grep do, not as Python's fnmatch does."""

import fnmatch
import glob
import os
import re
from collections.abc import Sequence

# `[[:lower:]]` and the like, as ranges of ASCII. No range starts with `!`, which would
# negate the brackets, and none holds a `]` of its own, which would end them.
_CHARACTER_CLASSES = {
    "alnum": "a-zA-Z0-9",
    "alpha": "a-zA-Z",
    "ascii": "\0-\x7f",
    "blank": " \t",
    "cntrl": "\0-\x1f\x7f",
    "digit": "0-9",
    "graph": '"-~!',
    "lower": "a-z",
    "print": " -~",
    "punct": ":-@[-`{-~!-/",
    "space": " \t-\r",
    "upper": "A-Z",
    "word": "a-zA-Z0-9_",
    "xdigit": "0-9a-fA-F",
}
# In a UTF-8 locale the other classes also hold letters and signs beyond ASCII.
_ASCII_ONLY = {"ascii", "digit", "xdigit"}
_BEYOND_ASCII = "\x80-\U0010ffff"
_CLASS_IN_BRACKETS = r"\[:\w+:\]|\[=.=\]|\[\.(?:.|[\w-]+)\.\]"
# A `]` right after `[` or `[!` is a member and never ends the brackets. The lookaheads
# keep the search from trying it as the end when no other `]` follows.
_NEGATION = r"[!^]|(?![!^])"
_FIRST_MEMBER = r"(?:\]|(?!\]))"
_BRACKETS = re.compile(
    rf"\[({_NEGATION})({_FIRST_MEMBER}(?:{_CLASS_IN_BRACKETS}|[^\]])*)\]", re.DOTALL
)
_KNOWN_CLASS = re.compile(rf"\[:({'|'.join(_CHARACTER_CLASSES)}):\]")
# Bash ends a range up to a class at its `[`, and the brackets at the next `]`:
# `[o-[:alpha:]*[v]` is `[o-[:alpha:]`, then `*`, then `[v]`. It has more such rules for
# `[=a=]`, `[.a.]` and for a class that doesn't exist or doesn't end.
_UNCLEAR_END = re.compile(rf"-\[[:=]|(?!{_KNOWN_CLASS.pattern})\[[:.=]")
_DASH_AFTER_CLASS = re.compile(r"[:=]\]-.", re.DOTALL)
_PLAIN_BRACKETS = re.compile(rf"\[(?:{_NEGATION}){_FIRST_MEMBER}[^\]]*\]")
# grep has no `[:word:]` or `[:ascii:]`, and `[=a=]`, `[.a.]` and a range up to a class
# have rules of their own. `[^]` ends only where `^` is no negation, and for Python a
# range that runs backwards vanishes, so that a `!` after it negates. A `-` after a
# class is itself for grep, but would make a range once the class is written out.
_UNCLEAR_IN_GREP = re.compile(
    r"\[[.=](?!\])|\[[!^]?\]?[^\]\[]*\[[.=]|-\[:|:\]-(?!\])|\[\^\]|-.!"
    r"|\[:(?!(?:alnum|alpha|blank|cntrl|digit|graph|lower|print|punct|space|upper|xdigit):\])"
)
# In brackets with a class and after it a range, such as `[[:upper:]a-z]`, the C library
# of macOS doesn't find every character that is in the range.
_UNCLEAR_IN_BSD_GREP = re.compile(r":\][^\]]*[^\]]-[^\]]")


# Brackets that `bash_glob_pattern` turns into `*`, and `is_unclear_in_grep` finds.
_UNCLEAR_BRACKETS = "[[=x]"


def _escaped(chars: Sequence[tuple[str, bool]]) -> str:
    return "".join(glob.escape(char) if quoted else char for char, quoted in chars)


def _quoted_component(chars: Sequence[tuple[str, bool]]) -> str:
    masked = "".join("\0" if quoted else char for char, quoted in chars)
    if "[" not in masked or "\0" not in masked:
        return _escaped(chars)
    first = masked.index("[")
    if "\0" in masked[first:] and is_unclear_in_grep(masked):
        return _escaped(chars[:first]) + _UNCLEAR_BRACKETS
    # After the last `]` nothing ends a bracket, as in `bash_glob_pattern`.
    after = 0
    for match in _BRACKETS.finditer(masked, 0, masked.rfind("]") + 1):
        if "\0" in match[0]:
            return _escaped(chars[: match.start()]) + _UNCLEAR_BRACKETS
        after = match.end()
    unended = masked.find("[", after)
    if unended >= 0 and "\0" in masked[unended:]:
        return _escaped(chars[:unended]) + _UNCLEAR_BRACKETS
    return _escaped(chars)


def glob_with_quotes(chars: Sequence[tuple[str, bool]]) -> str:
    """Write characters, each with whether it was quoted, as one glob.

    A quoted character stands for itself. fnmatch can't say that inside brackets: in
    `[[":"lower:]]` there is no class, and in `[a"]"b]` the first `]` ends nothing. From
    such brackets on, the part of the path counts as unclear and matches everything.
    """
    components: list[list[tuple[str, bool]]] = [[]]
    for char, quoted in chars:
        if char == "/":
            components.append([])
        else:
            components[-1].append((char, quoted))
    return "/".join(map(_quoted_component, components))


def is_unclear_in_grep(pattern: str) -> bool:
    """Whether grep may read a file name filter differently from `bash_glob_pattern`."""
    if "\\" in pattern:
        return True
    if "[" not in pattern:
        return False
    if _UNCLEAR_IN_GREP.search(pattern):
        return True
    if "[:" not in pattern:
        return False
    # `[[:lower:]*` never ends its first bracket, so grep takes that one literally.
    rest = re.sub(r"\[:\w+:\]", "a", pattern)
    if _UNCLEAR_IN_GREP.search(rest):
        return True
    end = rest.rfind("]") + 1
    return "[" in _PLAIN_BRACKETS.sub("", rest[:end]) + rest[end:]


def bash_glob_pattern(pattern: str, *, caret_negates: bool = True) -> str:
    """Write the brackets of a glob the way Python's fnmatch reads them.

    It knows neither `[^a]` for "not a" nor classes such as `[[:lower:]]`. Where it isn't
    clear which `]` ends the brackets, they and all that follows become `*`, which matches
    more. The locale isn't known here, so a character beyond ASCII is in `[[:alpha:]]` and
    in `[![:alpha:]]`.
    """

    def brackets(match: re.Match[str]) -> str:
        # A `-` after a class makes no range, but would once the class is written out.
        if _DASH_AFTER_CLASS.search(match[2]):
            return "?"
        negation = "!" if match[1] == "^" and caret_negates else match[1]

        def written(found: re.Match[str]) -> str:
            wide = not negation and found[1] not in _ASCII_ONLY
            return (_BEYOND_ASCII if wide else "") + _CHARACTER_CLASSES[found[1]]

        return f"[{negation}{_KNOWN_CLASS.sub(written, match[2])}]"

    # After the last `]` nothing ends a bracket. Looking there for each `[` is slow.
    end = pattern.rfind("]") + 1
    for match in _BRACKETS.finditer(pattern, 0, end):
        if _UNCLEAR_END.search(match[2]):
            return _BRACKETS.sub(brackets, pattern[: match.start()]) + "*"
    return _BRACKETS.sub(brackets, pattern[:end]) + pattern[end:]


def glob_matches(name: str, component: str, *, widest: bool = False) -> bool:
    """Whether the shell's glob ``component`` matches the entry ``name``.

    ``widest`` is for a bash that finds the most: with nocaseglob and dotglob set.
    """
    if widest:
        return fnmatch.fnmatchcase(name.lower(), component.lower())
    if name.startswith(".") and not component.startswith("."):
        return False
    return fnmatch.fnmatchcase(name, component)


def filter_matches(name: str, pattern: str, *, include: bool, bsd: bool) -> bool:
    """Whether a file name filter of grep counts for *name*.

    `[^a]` is "not a", but with POSIXLY_CORRECT set, which can't be seen here, it is
    "^ or a". An include counts in either reading, an exclude only in both. So it is
    with what is not read here, such as a backslash: `\\p*` is `p*` for grep. The locale
    says whether `é` is a letter, and whether it is one character or two.

    ``bsd`` is for a grep that may be the one of macOS or the BSDs.
    """
    if bsd and not include and _UNCLEAR_IN_BSD_GREP.search(pattern):
        return False
    if is_unclear_in_grep(pattern) or (
        not name.isascii() and any(char in pattern for char in "[?")
    ):
        return include
    readings = {bash_glob_pattern(pattern, caret_negates=c) for c in (True, False)}
    matches = [fnmatch.fnmatchcase(name, reading) for reading in readings]
    return any(matches) if include else all(matches)


def operand_spellings(path: str, operand: str) -> list[str]:
    """How grep may see the operand that led to *path*.

    That is as typed, with the names a glob matched. *path* alone won't do: it has
    lost a leading `./` and has the folders of the workspace, which grep never sees.
    """
    parts = operand.split("/")
    # The shell puts something else there, so grep may see the whole path.
    unclear = operand.startswith("~") or bool(set("$`") & set(operand))
    if glob.has_magic(operand):
        unclear |= ".." in parts
        names = path.split("/")
        for i in reversed(range(len(parts))):
            if parts[i] not in ("", ".") and names:
                parts[i] = names.pop()
    return ["/".join(parts), *([operand, path] if unclear else [])]


def _dot_folders(component: str) -> list[str]:
    """The folders a glob such as `.*` or `.?` stands for in bash before 5.2.

    `..` holds the current folder, but is only looked at a few levels down. So
    `.` is given with it.
    """
    if not component.startswith(".") or not glob.has_magic(component):
        return []
    component = bash_glob_pattern(component)
    return [".", ".."] if fnmatch.fnmatchcase("..", component) else []


def _via_dot_folder(path: str) -> bool:
    """Whether a match is, or is below, the `.` or `..` that `.*` stands for.

    The first part is the folder that `_expand` starts in, which can be `.` too.
    """
    return not {".", ".."}.isdisjoint(path.split(os.sep)[1:])
