"""Shell code a heredoc or here-string feeds to a shell that is not the command.

`bash <<< env` names the stdin-reading shell; `sh -c bash <<< env`,
`{ bash; } <<< env` and `find . -exec sh -c bash \\; <<< env` hand the same
stdin to a shell further in. The statement decides only whether its stdin is
read as code; the fed text is then checked like any other shell code.
"""

import re
import shlex
from collections.abc import Callable
from typing import TYPE_CHECKING

from ._credential_captured_stdin import _herestring_offsets, _names_new_descriptor
from ._credential_words import _decode_ansi_c, _UnsplittableWord

if TYPE_CHECKING:
    from tree_sitter import Node

# `$'…'` as an operand word: `\\'` is an escaped quote, not the terminator.
_ANSI_C_WORD = re.compile(r"\$'((?:[^'\\]|\\.)*)'", re.DOTALL)


def _decoded_ansi_c(text: str) -> str:
    """`text` with each `$'…'` spelled as the plain word bash makes of it."""

    def one(match: "re.Match[str]") -> str:
        return shlex.quote(_decode_ansi_c(match.group(1)))

    try:
        return _ANSI_C_WORD.sub(one, text)
    except _UnsplittableWord:
        return text


def stdin_code_readings(text: str) -> list[str]:
    """The shell code a here-string operand hands its reader.

    shlex reads `$'env'` as `$env`, where bash decodes it to `env`, so both the
    plain and the ANSI-C decoded readings are returned. Checking every reading
    can only add a refusal.
    """
    readings: list[str] = []
    for candidate in (text, _decoded_ansi_c(text)):
        try:
            code = " ".join(shlex.split(candidate))
        except ValueError:
            code = candidate
        if code not in readings:
            readings.append(code)
    return readings


def _feeds_stdin(redirect: "Node") -> bool:
    """False for `3<<< x` and `{fd}<<EOF`, which leave stdin as it was."""
    descriptor = next(
        (c.text for c in redirect.children if c.type == "file_descriptor"), None
    )
    if descriptor is not None:
        return not descriptor.strip(b"0")
    return not _names_new_descriptor(redirect)


def _replaced_after(
    statement: "Node", fed_at: int, operators: list[int], hoisted: list["Node"]
) -> bool:
    """Whether a `< file` after the last fed redirect gives stdin a file instead.

    `{ bash; } <<< env < /dev/null` reads only /dev/null. tree-sitter can nest
    that redirect inside a heredoc_redirect, or misread a `<<<` as an ERROR and
    a `< operand` file_redirect; the latter is the here-string, not a file.
    """
    from ._credential_output import _stdin_after

    later, pending = [], [*statement.named_children, *hoisted]
    while pending:
        node = pending.pop()
        if node.type == "heredoc_redirect":
            pending.extend(node.named_children)
        elif node.type == "file_redirect" and node.start_byte > fed_at:
            if not any(at < node.start_byte <= at + 3 for at in operators):
                later.append(node)
    later.sort(key=lambda node: node.start_byte)
    return bool(later) and not _stdin_after(later, True)


def fed_texts(
    statement: "Node", body: "Node | None" = None, hoisted: list["Node"] | None = None
) -> list[str]:
    """Readings of the text a statement's heredocs and here-strings feed stdin.

    tree-sitter-bash drops the `<<<` of `{ bash; } <<< env` and of a here-string
    after another redirect, so the raw operators are read as well. With a
    `body`, only operators after it count: a `<<<` inside `{ cat <<< x; }`
    feeds `cat`, not the statement. `hoisted` redirects (held by the parent
    statement) can still replace stdin afterwards.
    """
    texts: list[str] = []
    fed_at = -1
    for redirect in statement.named_children:
        if not _feeds_stdin(redirect):
            continue
        if redirect.type == "heredoc_redirect":
            texts.extend(
                (child.text or b"").decode()
                for child in redirect.named_children
                if child.type == "heredoc_body"
            )
        elif redirect.type == "herestring_redirect":
            for value in redirect.named_children:
                texts.extend(stdin_code_readings((value.text or b"").decode()))
        else:
            continue
        fed_at = max(fed_at, redirect.start_byte)
    after = 0 if body is None else body.end_byte - statement.start_byte
    offsets = [(t, i) for t, i in _herestring_offsets(statement) if i >= after]
    operators = [statement.start_byte + i for _, i in offsets]
    if offsets:
        # Bash applies the last stdin redirection; earlier operands are covered
        # by the parsed redirects above when tree-sitter kept them.
        text, index = offsets[-1]
        texts.extend(stdin_code_readings(text[index + 3 :].decode().strip()))
        fed_at = max(fed_at, operators[-1])
    if texts and _replaced_after(statement, fed_at, operators, hoisted or []):
        return []
    return list(dict.fromkeys(texts))


def fed_stdin_reason(
    statement: "Node",
    depth: int,
    shell: str,
    words: list[str],
    reads_code: Callable[[], object],
    body: "Node | None" = None,
    hoisted: list["Node"] | None = None,
) -> str | None:
    """REASON when fed stdin reaches a shell that runs it and the text dumps.

    `reads_code` says whether the statement, given an unknown pipe, would run
    it as shell code (`sh -c bash`, `{ bash; }`); it is only asked when the
    statement has a heredoc or here-string. Which nested shell reads the text
    is not tracked, so it is checked as bash, as `shell` and as every shell
    named in `words`.
    """
    texts = fed_texts(statement, body, hoisted)
    if not texts or not reads_code():
        return None
    from ._credential_output import _SHELLS, _names, credential_output_reason

    shells = sorted({shell, "bash"} | (_SHELLS & _names(" ".join(words))))
    for text in texts:
        for reader in shells:
            if reason := credential_output_reason(text, depth + 1, shell=reader):
                return reason
    return None


def herestring_raw_reason(node: "Node", depth: int, shell: str) -> str | None:
    """Detect here-string shell code when the parser dropped the `<<<` operator.

    Only called for a redirected_statement whose body is a shell reading stdin,
    so a real `<<<` in the statement text feeds that shell. Recover the operand
    from the raw text because tree-sitter-bash loses it after another redirect.

    Bash applies the last stdin redirection when a statement has several, so the
    operand that actually feeds the shell is the one after the LAST `<<<` outside
    a quoted word, comment or heredoc body. Using the first let
    `bash <<< : 2>&1 <<< printenv` parse as `:` with a here-string argument, so
    `printenv` never reached command position and the dump passed.
    """
    offsets = _herestring_offsets(node)
    if not offsets:
        return None
    from ._credential_output import credential_output_reason

    text, index = offsets[-1]
    for code in stdin_code_readings(text[index + 3 :].decode().strip()):
        if reason := credential_output_reason(code, depth + 1, shell=shell):
            return reason
    return None
