"""Derive tool hints from MCP tool annotations."""

from __future__ import annotations

from typing import Any


def annotation_hints(ann: Any) -> frozenset[str]:
    """Map MCP ``ToolAnnotations`` to the hint names gptme shows for a tool."""
    hints: set[str] = set()
    if not ann:
        return frozenset()
    if ann.readOnlyHint:
        hints.add("read-only")
    if ann.destructiveHint is not False and not ann.readOnlyHint:
        hints.add("destructive")
    if ann.idempotentHint:
        hints.add("idempotent")
    if ann.openWorldHint is False:
        hints.add("closed-world")
    return frozenset(hints)
