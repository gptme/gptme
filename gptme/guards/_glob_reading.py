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
_CLASS_IN_BRACKETS = r"\[:\w+:\]|\[=.=\]|\[\..\.\]"
_BRACKETS = re.compile(rf"\[([!^]?)(\]?(?:{_CLASS_IN_BRACKETS}|[^\]])*)\]", re.DOTALL)


def bash_glob_pattern(pattern: str, *, caret_negates: bool = True) -> str:
    """Write the brackets of a glob the way Python's fnmatch reads them.

    It knows neither `[^a]` for "not a" nor classes such as `[[:lower:]]`.
    """

    def members(match: re.Match[str]) -> str:
        text = match[0]
        if text[1] == ":":
            return _CHARACTER_CLASSES.get(text[2:-2], "")
        return text[2]

    def brackets(match: re.Match[str]) -> str:
        negation = "!" if match[1] == "^" and caret_negates else match[1]
        inside = re.sub(_CLASS_IN_BRACKETS, members, match[2], flags=re.DOTALL)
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
