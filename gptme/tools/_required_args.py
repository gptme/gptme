"""Find the required arguments a native tool call left out.

A native call without a required argument must not run and look like a
success (a shell call with save's arguments said "No output").
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from .base import Parameter

_OPTIONAL = re.compile(r"(typing\.)?Optional\[")
_UNION = re.compile(r"(typing\.)?Union\[")
_LITERAL = re.compile(r"(typing\.)?Literal\[")


def _top_level_union_members(text: str, separators: str = "|") -> list[str]:
    """Split ``str | None`` at the ``|`` outside brackets (``dict[str, int | None]`` stays whole)."""
    members, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        elif char in separators and depth == 0:
            members.append(text[start:i].strip())
            start = i + 1
    members.append(text[start:].strip())
    return members


def _type_text_accepts_null(text: str) -> bool:
    """Whether a type written as text allows None.

    ``derive_type`` gives ``Union[str, None]`` for a real annotation, but the
    source text (``str | None``, ``Optional[str]``) under
    ``from __future__ import annotations``.
    """
    text = text.strip().strip("'\"")
    if text.lower() in {
        "any",
        "none",
        "nonetype",
        "null",
        "types.nonetype",
        "typing.any",
    }:
        return True
    members = _top_level_union_members(text)
    if len(members) > 1:  # ``Union[str, None] | int``: look inside each member
        return any(_type_text_accepts_null(m) for m in members)
    if _OPTIONAL.match(text):
        return True
    if (match := _LITERAL.match(text)) and text.endswith("]"):
        inner = _top_level_union_members(text[match.end() : -1], separators=",")
        return any(m.strip() == "None" for m in inner)
    if (match := _UNION.match(text)) and text.endswith("]"):
        # ``Union[list[None], str]`` is not nullable: look at the top-level members only.
        inner = _top_level_union_members(text[match.end() : -1], separators=",|")
        return any(_type_text_accepts_null(m) for m in inner)
    return False


def accepts_null(param: Parameter) -> bool:
    """Whether the parameter's type allows an explicit null.

    MCP schemas can say ``"type": ["string", "null"]`` or omit ``type`` (anyOf);
    for those a null is a value. Function-derived types (``derive_type``) count too.
    """
    ptype: Any = param.type
    if ptype is None:
        return True
    if isinstance(ptype, list | tuple):
        return "null" in ptype
    return isinstance(ptype, str) and _type_text_accepts_null(ptype)


def missing_required(
    parameters: Iterable[Parameter], kwargs: Mapping[str, Any]
) -> list[Parameter]:
    """The required parameters that are absent, or null where null is not allowed."""
    return [
        p
        for p in parameters
        if p.required
        and (p.name not in kwargs or (kwargs[p.name] is None and not accepts_null(p)))
    ]


def missing_required_error(
    tool: str, missing: list[Parameter], kwargs: Mapping[str, Any]
) -> str:
    """Say what is missing, what the call did send, and what each missing argument is."""
    got = ", ".join(sorted(k for k, v in kwargs.items() if v is not None)) or "nothing"
    names = ", ".join(p.name for p in missing)
    error = (
        f"Error: the `{tool}` call is missing required argument(s) {names} "
        f"(it got {got}), so it was not run."
    )
    hints = [f"- `{p.name}`: {p.description}" for p in missing if p.description]
    return "\n".join([error, *hints])
