"""Write out one-level brace expansions so the secret-path scan can read them.

Bash expands braces first and purely as text: ``~/.{aws,x}/config`` becomes
``~/.aws/config ~/.x/config`` before quotes, ``$VAR`` or globs are looked at.
So the command is rewritten the same way and the normal scan runs on the
result; nothing here decides what is secret.

Not a shell parser: comments and heredocs are treated like any other text.
Nested or unbalanced brace lists, and expansions over the budget, are not
written out. A path-shaped word like that is reported as unverifiable.
"""

import re

# Per command, across all its words. Each written-out word costs the scan a few
# path lookups, and long words are bounded by the text they would produce.
MAX_BRACE_WORDS = 1024
MAX_BRACE_CHARS = 262_144

# A command substitution is one atom: bash expands the braces of its body when
# it runs, so the body is scanned separately, but it cannot open or close a
# brace list of the word around it.
_SUBST = r"\$\((?:[^()]|\([^()]*\))*\)|`[^`]*`"

# Text bash does not look for braces in: an escape, a quoted string, `${...}`.
_OPAQUE = (
    r"\\[\s\S]"
    r"|\$'(?:\\[\s\S]|[^'\\])*'"
    r"|'[^']*'"
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|\$\{[^{}]*\}"
)
_ATOM = re.compile(rf"{_OPAQUE}|{_SUBST}|[\s\S]")
# Bash separates words on space, tab and newline only; `\s` would also split at
# \v, \f, \r, NBSP and NEL, which bash keeps inside the word.
_WORD = re.compile(rf"(?:{_OPAQUE}|{_SUBST}|[^ \t\n;&|<>()])+")

_RANGE = re.compile(
    r"(?:([-+]?\d+)\.\.([-+]?\d+)|([A-Za-z])\.\.([A-Za-z]))(?:\.\.([-+]?\d+))?",
    re.ASCII,
)
# Longer numbers overflow bash's integers.
_MAX_DIGITS = 18

# `/` or `~` anywhere, or a dot starting the word, an alternative, or following a
# closing brace (`{,{a,b}}.env` expands to `.env` through the empty alternative).
_PATH_SHAPED = re.compile(r"[/~]|\$HOME|\$\{HOME\}|(?:^|[{,}])['\"\\]*\.(?!\.)")


# Stands in for substitution syntax in the flattened scan (see secret_path.py),
# so a list that runs through a substitution stays one word.
SUBSTITUTION_MARK = "\x01"


class _Unverifiable(Exception):
    """The word has a brace list that is not written out."""


def _has_open_alternation(word: str) -> bool:
    """True if ``word`` ends inside a brace list that already has a comma."""
    depth = 0
    comma = False
    for atom in _ATOM.findall(word):
        if atom == "{":
            depth += 1
        elif atom == "}" and depth:
            depth -= 1
            comma = comma and depth > 0
        elif atom == "," and depth:
            comma = True
    return depth > 0 and comma


def _expand_range(body: str, limit: int) -> list[str] | None:
    """Expand ``x..y[..step]``, or return None if ``body`` is literal text."""
    match = _RANGE.fullmatch(body)
    if not match:
        return None
    low, high, first, last, by = match.groups()
    if any(len(number or "") > _MAX_DIGITS for number in (low, high, by)):
        raise _Unverifiable
    start, end = (int(low), int(high)) if low else (ord(first), ord(last))
    step = abs(int(by or 1)) or 1
    if abs(end - start) // step >= limit:
        raise _Unverifiable
    values = (
        range(start, end + 1, step) if end >= start else range(start, end - 1, -step)
    )
    if not low:
        # `{Z..a}` passes through punctuation. A raw backslash or backtick would
        # change how the rest of the rewritten command reads.
        special = {"\\": "", "`": "\\`"}
        return [special.get(chr(value), chr(value)) for value in values]
    padded = any(re.match(r"-?0\d", number) for number in (low, high))
    width = max(len(low), len(high)) if padded else 0
    return [f"{value:0{width}d}" for value in values]


def _expand_word(word: str, limit: int = MAX_BRACE_WORDS) -> list[str]:
    """Return the words bash makes of ``word``; just ``[word]`` if none."""
    variants = [""]
    group: list[str] | None = None  # alternatives of the open brace, if any
    has_list = unbalanced = False
    for atom in _ATOM.findall(word):
        if atom == "{":
            unbalanced = unbalanced or group is not None
            group = [""]
        elif atom == "}" and group is not None:
            alternatives = group if len(group) > 1 else _expand_range(group[0], limit)
            if alternatives is None and ".." in group[0] and "," in group[0]:
                # Bash 5.2.21 counts the quoted comma in `{..'x,y'}` and drops the
                # braces; other versions keep them, as in the unexpanded scan.
                alternatives = group
            if alternatives is None:
                alternatives = ["{" + group[0] + "}"]
            else:
                has_list = True
            group = None
            size = len(variants) * len(alternatives)
            if size > limit or size * len(word) > MAX_BRACE_CHARS:
                raise _Unverifiable
            variants = [head + tail for head in variants for tail in alternatives]
        elif group is not None:
            if atom == ",":
                has_list = True
                group.append("")
            else:
                group[-1] += atom
        else:
            unbalanced = unbalanced or atom == "}"
            # `{a},b}` is one list in bash, so this comma can matter too.
            has_list = has_list or (atom == "," and "{" in word)
            variants = [head + atom for head in variants]
    unbalanced = unbalanced or group is not None
    if not has_list:
        return [word]
    if unbalanced:
        raise _Unverifiable
    return variants


def expand_braces(cmd: str) -> tuple[str, str | None]:
    """Return ``cmd`` with its brace lists written out, and an unverifiable word.

    The second value is the first path-shaped word whose expansion could not be
    written out, or None. A word that only fails because earlier ones spent the
    budget is reported whatever its shape, so padding cannot switch the check off.
    Such words stay as they are in the returned command.
    """
    if "{" not in cmd or "}" not in cmd:
        return cmd, None

    remaining = MAX_BRACE_WORDS
    unverifiable: str | None = None

    def write_out(match: re.Match[str]) -> str:
        nonlocal remaining, unverifiable
        word = match.group()
        if unverifiable or "{" not in word:
            return word
        if "}" not in word:
            # Bash reads a list through a whole `$(...)`, but the word ends early
            # here when the substitution has parens or quotes the pattern cannot
            # follow (`$((1+(2*3)))`, `$(echo ")")`, a case pattern). An open
            # list cut short by one is not written out, so refuse it if path-shaped.
            if (
                _PATH_SHAPED.search(word)
                and _has_open_alternation(word)
                and (
                    "$(" in word
                    or "`" in word
                    or SUBSTITUTION_MARK in word
                    or cmd[match.end() : match.end() + 1] in ("(", ")")
                )
            ):
                unverifiable = word
            return word
        try:
            variants = _expand_word(word)
        except _Unverifiable:
            if _PATH_SHAPED.search(word):
                unverifiable = word
            return word
        if len(variants) > 1:
            if len(variants) > remaining:
                unverifiable = word
                return word
            remaining -= len(variants)
        return " ".join(variants)

    return _WORD.sub(write_out, cmd), unverifiable
