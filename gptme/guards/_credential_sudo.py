"""A second reading of ``sudo VAR=value command`` for the credential-output guard."""

from __future__ import annotations

import shlex
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ._credential_captured_stdin import hoisted_operands
from ._credential_words import _glued_descriptors

if TYPE_CHECKING:
    from collections.abc import Callable

    from tree_sitter import Node


def _word(node: Node) -> str:
    text = (node.text or b"").decode()
    try:
        split = shlex.split(text)
    except ValueError:
        return text
    return split[0] if len(split) == 1 else text


def _expands_to_path(word: str, operand: Node) -> bool:
    """Whether the shell may expand this operand into an absolute path.

    Inspect expansion nodes rather than the first source character: empty
    quoted prefixes do not quote a following expansion. Tilde expansion still
    requires an unquoted leading tilde, unlike parameter/command expansion.
    """
    if "/" not in word:
        return False
    lead = (operand.text or b"")[:1]
    if word[0] == "~":
        return lead == b"~"
    if word[0] in "$`":
        pending = [operand]
        while pending:
            node = pending.pop()
            if node.type in {"simple_expansion", "expansion", "command_substitution"}:
                return True
            pending.extend(node.named_children)
        return False
    if word[0] == "{":
        return lead == b"{"
    return False


def without_sudo_assignments(
    root: Node,
    source: bytes,
    command_index: Callable[[str, list[str], int], int | None],
) -> bytes:
    """``source`` without the ``VAR=value`` operands sudo takes before a command.

    The unwrap code reads such a word as the command (``sudo FOO=1 env``). The
    caller checks both sources, so this can only add refusals.

    The shell may expand a word like ``$X/a=b/env`` to a path, which sudo runs.
    Such a word is dropped on its own: the caller's recursion then also judges
    the source in which it comes first, as the command.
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
            dropped = False
            while True:
                # sudo resumes its options after each assignment. Scan the shared
                # word list from `at` rather than copying its suffix each time.
                index = command_index("sudo", words, at)
                if index is None or index < 0:
                    break
                # The words this scan consumed, without a trailing `--`.
                skip = index - at
                consumed = words[at : index - 1]
                at = index
                if at >= len(words):
                    break
                if skip and words[at - 1] == "--":
                    # `--` ends sudo's options only when it is not itself an
                    # option's value: `sudo -p -- FOO=1 printenv` reads `--` as
                    # the prompt and then runs printenv.
                    if command_index("sudo", consumed, 0) == len(consumed):
                        break
                word = words[at]
                if "=" not in word or word.startswith("/"):
                    break
                expands = _expands_to_path(word, operands[at])
                if expands and (dropped or word.startswith("~/")):
                    # A bare `~/x=1` is a path sudo runs, which the original
                    # reading already judges as the command; an expanded word is
                    # dropped on its own so the recursion judges it first.
                    break
                spans.add((operands[at].start_byte, operands[at].end_byte))
                dropped = True
                at += 1
                if expands:
                    break
    kept, end = [], 0
    for start, stop in sorted(spans):
        kept.append(source[end:start])
        end = max(end, stop)
    return b"".join([*kept, source[end:]])
