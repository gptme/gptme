"""Lazy tree-sitter bash parser for ``gptme.guards`` and ``gptme.tools``.

Kept in ``gptme.guards`` so guard rules can parse bash without importing
``gptme.tools``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node


def _parse_bash(source: bytes) -> Node:
    """Parse lazily so shell grammar loading does not affect CLI startup."""
    import tree_sitter_bash
    from tree_sitter import Language, Parser

    return Parser(Language(tree_sitter_bash.language())).parse(source).root_node
