"""Narrow one-level brace expander for shell guardrail secret-path checks (#6573).

Intentionally does NOT emulate bash (no quote-masker, comment scanner, or
heredoc parser). Only one level of ``{a,b}`` lists and ``{x..y}`` ranges in
path-shaped words is expanded; unquoted brace words carrying ``$``, quotes,
backslashes, wildcards, nested braces, or over-budget expansions fail closed as
unverifiable.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

MAX_BRACE_EXPANSIONS = 64

_INT_RANGE_RE = re.compile(r"^(-?\d+)\.\.(-?\d+)(?:\.\.(-?\d+))?\Z")
_CHAR_RANGE_RE = re.compile(r"^([A-Za-z])\.\.([A-Za-z])(?:\.\.(-?\d+))?\Z")


def _extract_raw_words(cmd: str) -> list[str]:
    """Keep adjacent quoted/unquoted fragments together, retaining their quotes.

    This only groups raw words; it does not interpret expansions, comments or
    heredocs. Non-POSIX shlex splits a quoted prefix off its adjacent suffix and
    splits spaces inside an attached quoted option value.
    """
    return re.findall(
        r"""(?:[^\s;&|<>()'"\\]|\\[\s\S]|'[^']*'|"(?:\\[\s\S]|[^"\\])*"|['"\\])+""",
        cmd,
    )


def _is_whole_word_quoted(word: str) -> bool:
    """Return True if the entire word is a single- or double-quoted string."""
    if len(word) < 2:
        return False
    if word[0] == "'" and word[-1] == "'":
        return "'" not in word[1:-1]
    if word[0] == '"' and word[-1] == '"':
        escaped = False
        for ch in word[1:-1]:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                return False
        return not escaped
    return False


def _has_unquoted_brace_list(word: str) -> bool:
    """Return True if ``word`` contains a non-``${`` brace group with ``,``, ``..``, or nested ``{``."""
    i = 0
    n = len(word)
    while i < n:
        idx = word.find("{", i)
        if idx == -1:
            return False
        if idx > 0 and word[idx - 1] == "$":
            i = idx + 1
            continue
        close = word.find("}", idx + 1)
        if close == -1:
            return False
        body = word[idx + 1 : close]
        if "," in body or ".." in body or "{" in body:
            return True
        i = close + 1
    return False


def _is_path_shaped(word: str) -> bool:
    """Return True if ``word`` looks like a filesystem path."""
    if (
        "/" in word
        or "~" in word
        or "$HOME" in word
        or "${HOME}" in word
        or word.startswith(".")
    ):
        return True
    if word.startswith("{"):
        close = word.find("}")
        if close != -1:
            body = word[1:close]
            if any(alt.startswith((".", "~", "/")) for alt in body.split(",")):
                return True
    return False


def _expand_range(body: str, budget: int) -> tuple[list[str] | None, bool]:
    """Expand a single ``{x..y}`` or ``{x..y..step}`` range within ``budget``.

    Returns ``(variants, over_budget)``. ``(None, False)`` means ``body`` is
    not a valid bash sequence expression and should be treated as literal.
    """
    m = _INT_RANGE_RE.match(body)
    if m:
        start_s, end_s, step_s = m.group(1), m.group(2), m.group(3)
        start, end = int(start_s), int(end_s)
        step = abs(int(step_s)) if step_s is not None else 1
        if step == 0:
            step = 1
        direction = 1 if end >= start else -1
        count = abs(end - start) // step + 1
        if count > budget:
            return None, True
        width = 0
        if (len(start_s) > 1 and start_s.startswith(("0", "-0"))) or (
            len(end_s) > 1 and end_s.startswith(("0", "-0"))
        ):
            width = max(len(start_s), len(end_s))
        vals = range(start, end + direction, direction * step)
        if width:
            return [f"{v:0{width}d}" for v in vals], False
        return [str(v) for v in vals], False

    m = _CHAR_RANGE_RE.match(body)
    if m:
        start_c, end_c, step_s = ord(m.group(1)), ord(m.group(2)), m.group(3)
        step = abs(int(step_s)) if step_s is not None else 1
        if step == 0:
            step = 1
        direction = 1 if end_c >= start_c else -1
        count = abs(end_c - start_c) // step + 1
        if count > budget:
            return None, True
        return [
            chr(c) for c in range(start_c, end_c + direction, direction * step)
        ], False

    return None, False


def expand_brace_word(
    word: str, max_expansions: int = MAX_BRACE_EXPANSIONS
) -> tuple[list[str], bool]:
    """Expand one level of braces, including bare filenames that may be links.

    Returns ``(variants, unverifiable)``. When ``unverifiable`` is True, the
    caller must fail closed and refuse the command.
    """
    if _is_whole_word_quoted(word):
        return [], False

    target = word
    if target.startswith("-") and "=" in target:
        target = target.split("=", 1)[1]
        if _is_whole_word_quoted(target):
            return [], False

    if not _has_unquoted_brace_list(target):
        return [], False
    path_shaped = _is_path_shaped(target)

    # Keep the existing non-path-shaped unverifiable-expression exemption;
    # bounded bare variants still need link checks, just like bare operands.
    # Fail closed on shell metacharacters that make static expansion unverifiable.
    # Brace expansion precedes globbing. Literal path checks cannot verify a
    # glob's matches (including links), so do not pass these variants through.
    if any(ch in target for ch in ("$", "'", '"', "\\", "*", "?", "[")):
        return [], path_shaped

    variants = [""]
    i = 0
    n = len(target)
    while i < n:
        idx = target.find("{", i)
        if idx == -1:
            suffix = target[i:]
            variants = [v + suffix for v in variants]
            break
        prefix = target[i:idx]
        if prefix:
            variants = [v + prefix for v in variants]

        close = target.find("}", idx + 1)
        if close == -1:
            rest = target[idx:]
            variants = [v + rest for v in variants]
            break

        body = target[idx + 1 : close]
        if "{" in body:
            # Nested brace -> unverifiable.
            return [], path_shaped

        alts: list[str] | None = None
        if "," in body:
            alts = body.split(",")
        elif ".." in body:
            alts, over_budget = _expand_range(body, max_expansions)
            if over_budget:
                return [], path_shaped

        if alts is None:
            literal = target[idx : close + 1]
            variants = [v + literal for v in variants]
        else:
            if len(variants) * len(alts) > max_expansions:
                return [], path_shaped
            variants = [v + alt for v in variants for alt in alts]

        i = close + 1

    return variants, False


def find_brace_secret_in_cmd(
    cmd: str,
    is_secret_path: Callable[[str, Path | None], bool],
    links_to_secret: Callable[[str, Path | None], bool],
    workspace: Path | None = None,
) -> str | None:
    """Check path-shaped brace words in ``cmd`` for secret paths or unverifiable syntax."""
    if "{" not in cmd or "}" not in cmd:
        return None

    for word in _extract_raw_words(cmd):
        variants, unverifiable = expand_brace_word(word)
        if unverifiable:
            return word
        for variant in variants:
            if is_secret_path(variant, workspace) or links_to_secret(
                variant, workspace
            ):
                return variant
    return None
