"""A second reading of ``sudo VAR=value command`` for the credential-output guard."""

from __future__ import annotations

import shlex
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ._credential_captured_stdin import hoisted_operands
from ._credential_words import _glued_descriptors

if TYPE_CHECKING:
    from tree_sitter import Node


def _word(node: Node) -> str:
    text = (node.text or b"").decode()
    try:
        split = shlex.split(text)
    except ValueError:
        return text
    return split[0] if len(split) == 1 else text


def without_sudo_assignments(root: Node, source: bytes) -> bytes:
    """``source`` without the words sudo may take as ``VAR=value`` operands.

    The unwrap code reads such a word as the command (``sudo FOO=1 env``). The
    caller checks both sources, so this can only add refusals.

    Every word that can read as an assignment is dropped, so the guard never
    models sudo's option parser: options may resume after an assignment
    (``sudo FOO=1 -u root env``), and ``--`` may itself be an option's value
    (``sudo -p -- FOO=1 env``), which a position-based rule gets wrong. A word
    sudo really runs as the command is still judged by the caller's reading of
    the original source.

    The shell may expand a word like ``$X/a=b/env`` to a path, which sudo runs.
    One such word is dropped per reading: the caller's recursion then judges
    the source in which the next one comes first, as the command.
    """
    spans: set[tuple[int, int]] = set()
    pending = [root]
    while pending:
        node = pending.pop()
        pending.extend(node.children)
        if node.type not in {"command", "redirected_statement"}:
            continue
        command = node
        while command.type != "command" and command.named_children:
            # A redirect follows the last command of the statement it is on.
            command = command.child_by_field_name("body") or command.named_children[-1]
        redirects = [c for c in node.named_children if c.type.endswith("_redirect")]
        glued = set(_glued_descriptors(command))
        operands = [
            *(
                c
                for c in command.named_children
                if not c.type.endswith("_redirect")
                and (c.start_byte, c.end_byte) not in glued
            ),
            *hoisted_operands(redirects),
        ]
        words = [_word(c) for c in operands]
        for at, name in enumerate(words, start=1):
            if PurePosixPath(name).name != "sudo":
                continue
            dropped_expansion = False
            # Stop before the last word: an assignment with no word after it
            # is the command sudo runs (and fails to exec), not an operand.
            for index in range(at, len(words) - 1):
                word = words[index]
                if "=" not in word or word.startswith(("/", "~/")):
                    continue
                expands = word[0] in "~$`{" and "/" in word
                if expands and dropped_expansion:
                    continue
                operand = operands[index]
                spans.add((operand.start_byte, operand.end_byte))
                dropped_expansion = dropped_expansion or expands
    kept, end = [], 0
    for start, stop in sorted(spans):
        kept.append(source[end:start])
        end = max(end, stop)
    return b"".join([*kept, source[end:]])
