"""Read a glob as bash and grep do, not as Python's fnmatch does."""

import fnmatch
import re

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

    It knows neither `[^a]` for "not a" nor classes such as `[[:lower:]]`. Brackets
    that can't be written for it become `?`, which matches more. The locale isn't known
    here, so a character beyond ASCII is in `[[:alpha:]]` and in `[![:alpha:]]`.
    """

    def members(match: re.Match[str]) -> str | None:
        text = match[0]
        inside = text[2:-2]
        if text[1] == ":":
            return _CHARACTER_CLASSES.get(inside)
        # Bare, these would negate the brackets, make a range or end them.
        return None if len(inside) > 1 or inside in "!-^]" else inside

    def brackets(match: re.Match[str]) -> str:
        negation = "!" if match[1] == "^" and caret_negates else match[1]
        # A range up to a class has rules of its own, and a `-` after one makes no range.
        if (
            "-[:" in match[2]
            or _DASH_AFTER_CLASS.search(match[2])
            or any(
                members(found) is None
                for found in re.finditer(_CLASS_IN_BRACKETS, match[2], re.DOTALL)
            )
        ):
            return "?"

        def written(found: re.Match[str]) -> str:
            wide = not negation and found[0][1] == ":"
            wide = wide and found[0][2:-2] not in _ASCII_ONLY
            return (_BEYOND_ASCII if wide else "") + (members(found) or "")

        inside = re.sub(_CLASS_IN_BRACKETS, written, match[2], flags=re.DOTALL)
        return f"[{negation}{inside}]"

    # After the last `]` nothing ends a bracket. Looking there for each `[` is slow.
    end = pattern.rfind("]") + 1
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
