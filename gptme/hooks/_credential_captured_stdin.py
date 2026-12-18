"""Piped stdin captured by a substitution and then run as shell code.

``echo env | eval "$(cat)"`` is ``echo env | sh`` with extra steps. The
substitutions that copy the stdin a command inherited through ``cat``/``tac``/
``head``/``tail``/``tee`` are swapped for a marker, then the usual runner-input
check decides whether the marker became code.
"""

import re
import shlex
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Node

REASON = (
    "Credential output blocked: piped input captured with a substitution "
    "(`$(cat)`, `<(cat)`) would run as shell code that cannot be checked. "
    "Pass the command with -c or use a script file."
)
# Utilities that copy their standard input to their output. `tee` always does.
_COPIERS = frozenset({"cat", "tac", "head", "tail", "tee"})
# Per-reader getopt tables: cat -n is a flag, but head/tail -n take a value.
_COPIER_OPTIONS = {
    "cat": (
        "AbBenstTuvET",
        "",
        "show-all number-nonblank show-ends number squeeze-blank show-tabs show-nonprinting",
        "",
    ),
    "tac": ("br", "s", "before regex", "separator"),
    "head": ("qvz", "cn", "quiet silent verbose zero-terminated", "bytes lines"),
    "tail": (
        "Ffqvz",
        "cns",
        "retry quiet silent verbose zero-terminated",
        "bytes lines pid sleep-interval max-unchanged-stats",
    ),
}
# A command substitution is replaced by text; `<(cat)` by the name of a file
# whose content is the piped text.
_TEXT = b"GPTME_RUNNER_INPUT"
_FILE = b"GPTME_STDIN_FILE"
_TAIL_OBSOLETE = re.compile(r"\+\d*[bcl]?f?")


def _copies_stdin(words: list[str]) -> bool:
    """True for `cat`, `head -n1`, `tail -`... that print the stdin they were given."""
    from ._credential_output import _is_stdin_operand, _parse_options, _unwrap

    words = _unwrap(words)
    if not words or PurePosixPath(words[0]).name not in _COPIERS:
        return False
    name = PurePosixPath(words[0]).name
    if name == "tee":
        return True  # file operands only add copies
    args = words[1:]
    if name == "tail" and args and _TAIL_OBSOLETE.fullmatch(args[0]):
        args = args[1:]  # GNU `tail +N[bcl][f]` is an offset, not a file.
    flags, values, long_flags, long_values = _COPIER_OPTIONS[name]
    parsed = _parse_options(
        args,
        short_flags=flags,
        short_values=values,
        long_flags=frozenset(f"--{flag}" for flag in long_flags.split())
        | {"--help", "--version"},
        long_values=frozenset(f"--{value}" for value in long_values.split()),
        short_optional="f" if name == "tail" else "",
        long_optional=frozenset({"--follow"}) if name == "tail" else frozenset(),
        abbreviate=True,
        permute=True,
    )
    if parsed is None:
        return True  # Unknown options may consume a word: do not guess a file.
    options, operands = parsed
    if any(option in {"--help", "--version"} for option, _ in options):
        return False
    return not operands or any(a == "-" or _is_stdin_operand(a) for a in operands)


def _script_copies_stdin(script: str) -> bool:
    """Whether a shell script run as a command prints the inherited stdin."""
    from ..tools.shell import _parse_bash

    return _statements_copy_stdin(_parse_bash(script.encode()))


def _statements_copy_stdin(parent: "Node") -> bool:
    """Whether any statement under ``parent`` prints the inherited stdin."""
    for child in parent.named_children:
        if child.type == "function_definition":
            # Only a function that may be called runs its body.
            if _may_be_called(child) and _statements_copy_stdin(child):
                return True
        elif _statement_copies_stdin(child):
            return True
    return False


_REDIRECT_WORDS = frozenset(
    {"<<<", "<<", "<<-", "<", ">", ">>", "<>", ">|", "&>", "&>>", ">&", "<&"}
)


def _scan_groups(word: str, depth: int, tick: bool) -> tuple[int, bool]:
    """Open `$(`/`${` depth and backtick state after ``word``."""
    depth += word.count("$(") + word.count("${") - word.count(")") - word.count("}")
    return max(depth, 0), tick != (word.count("`") % 2 == 1)


def _command_words_only(words: list[str]) -> list[str]:
    """Drop redirection operators and their operands from a command's words.

    `_words` shlex-splits the whole node, so `bash <<< :` yields `["bash",
    "<<<", ":"]` and the here-string operand looks like a script operand. A
    shell only reads stdin when nothing after its options is a script, so the
    redirect tokens must not count as one. Only the operator and its operand
    go: the shell expands command substitutions before it applies redirects,
    so `eval <<< x "$(cat)"` still evals what follows the redirect. shlex
    splits `${x:-a b}` at the space, so an operand that leaves a `$(`, `${` or
    backtick group open takes the following words up to where it closes (or
    the rest, which keeps the shell reading stdin: the safe side).
    """
    kept: list[str] = []
    operand = False  # the previous word was a redirect operator
    depth, tick = 0, False  # groups the current operand has left open
    for word in words:
        if depth or tick:
            depth, tick = _scan_groups(word, depth, tick)
            continue
        if operand:
            operand = False
            depth, tick = _scan_groups(word, 0, False)
            continue
        if word in _REDIRECT_WORDS:
            operand = True
        else:
            kept.append(word)
    return kept


def last_command_piped(body: "Node") -> bool:
    """Whether a redirect hoisted over ``body`` lands on a command that reads a pipe.

    tree-sitter attaches a heredoc to a whole pipeline or list, but the
    redirect belongs to the last command; it reads a pipe when the walk down
    to it passes through a pipeline (`true && echo env | bash <<EOF`).
    """
    while body.type in {"pipeline", "list"} and body.named_children:
        if body.type == "pipeline":
            return True
        body = body.named_children[-1]
    return False


def _reads_copying_substitution(node: "Node") -> bool:
    """Whether `<(cat)`, a file holding the inherited stdin, is under ``node``."""
    pending = [node]
    while pending:
        child = pending.pop()
        if (
            child.type == "process_substitution"
            and child.children[0].type == "<("
            and _statements_copy_stdin(child)
        ):
            return True
        pending.extend(child.named_children)
    return False


def _statement_copies_stdin(node: "Node") -> bool:
    """Whether a statement in a substitution prints the stdin it inherited."""
    from ._credential_output import (
        _SHELLS,
        _is_stdin_operand,
        _shell_options,
        _stdin_after,
        _unquoted,
        _unwrap,
        _words,
    )

    if node.type == "command":
        words = _unwrap(_command_words_only(_words(node)))
        if _copies_stdin(words):
            return True
        if (
            words
            and PurePosixPath(words[0]).name in _COPIERS
            and _reads_copying_substitution(node)
        ):
            return True
        if words and PurePosixPath(words[0]).name == "eval":
            # `eval cat` runs its remaining words as a command, so a copier
            # reached through eval still reads the inherited stdin.
            script = " ".join(words[1:])
            if script:
                return _script_copies_stdin(script)
        if words and PurePosixPath(words[0]).name in _SHELLS:
            _, scripts, _ = _shell_options(PurePosixPath(words[0]).name, words[1:])
            return any(_script_copies_stdin(script) for script in scripts)
        return False
    if node.type == "file_redirect":  # `$(</dev/stdin)`
        targets = [c for c in node.named_children if c.type != "file_descriptor"]
        return (
            any(c.type == "<" for c in node.children)
            and bool(targets)
            and (
                _is_stdin_operand(_unquoted(targets[0]))
                or _reads_copying_substitution(targets[0])
            )
        )
    if node.type == "redirected_statement":
        body = node.child_by_field_name("body")
        redirects = [c for c in node.named_children if c.type.endswith("_redirect")]
        return (
            body is not None
            and _stdin_after(redirects, True)
            and _statement_copies_stdin(body)
        )
    if node.type == "pipeline":  # later stages read the earlier ones
        return bool(node.named_children) and _statement_copies_stdin(
            node.named_children[0]
        )
    if node.type in {
        "negated_command",  # `! cat`
        "list",
        "subshell",
        "compound_statement",
        "if_statement",
        "elif_clause",
        "else_clause",
        "for_statement",
        "c_style_for_statement",
        "while_statement",
        "do_group",
        "case_statement",
        "case_item",
    }:
        return _statements_copy_stdin(node)
    return False


def _captured(node: "Node") -> list[tuple[int, int, bytes]]:
    """Substitutions in a command that capture the stdin the command inherited."""
    found: list[tuple[int, int, bytes]] = []
    pending = list(node.named_children)
    while pending:
        child = pending.pop()
        if child.type == "function_definition":
            # Defining a function does not execute its substitutions, but
            # calling it does: inspect the body of any function that is called.
            if not _may_be_called(child):
                continue
            pending.extend(child.named_children)
            continue
        is_text = child.type == "command_substitution"
        if (
            is_text
            or (child.type == "process_substitution" and child.children[0].type == "<(")
        ) and _statements_copy_stdin(child):
            found.append(
                (child.start_byte, child.end_byte, _TEXT if is_text else _FILE)
            )
            continue
        pending.extend(child.named_children)
    return found


def _may_be_called(definition: "Node") -> bool:
    """Whether a function's name is mentioned outside its definition.

    Matching command names misses `'f'`, `\\f`, `eval f` and `$g`, so any
    mention counts.
    """
    name = definition.child_by_field_name("name")
    if name is None:
        return False
    scope = definition
    while scope.parent is not None:
        scope = scope.parent
    text = scope.text or b""
    rest = (
        text[: definition.start_byte - scope.start_byte]
        + b" "
        + text[definition.end_byte - scope.start_byte :]
    )
    pattern = rb"(?<![\w-])" + re.escape(name.text or b"") + rb"(?![\w-])"
    return re.search(pattern, re.sub(rb"""['"\\]""", b"", rest)) is not None


def _ansi_c_strings(
    node: "Node", captured: list[tuple[int, int, bytes]]
) -> list[tuple[int, int, bytes]]:
    """Edits that hide bash's ``$'...'`` strings, which shlex cannot split.

    Taken from the parse tree: inside quotes ``$'`` is literal text, and a
    substitution next to it still expands.
    """
    spans = {(start, end) for start, end, _ in captured}
    found: list[tuple[int, int, bytes]] = []
    pending = list(node.named_children)
    while pending:
        child = pending.pop()
        if (child.start_byte, child.end_byte) in spans:
            continue  # replaced as a whole; a second edit would overlap
        if child.type == "ansi_c_string":
            found.append((child.start_byte, child.end_byte, b"ANSI"))
        pending.extend(child.named_children)
    return found


def _words_with_markers(
    node: "Node", captured: list[tuple[int, int, bytes]]
) -> list[str] | None:
    """`_words` with the captured substitutions replaced by their markers."""
    from ._credential_output import _glued_descriptors

    name = node.child_by_field_name("name")
    name_start = name.start_byte if name is not None else node.start_byte
    edits = [(start, end, b"") for start, end in _glued_descriptors(node)]
    replaced = captured + _ansi_c_strings(node, captured)
    edits += [edit for edit in replaced if edit[0] >= name_start]
    text = node.text or b""
    # Last first, so earlier offsets stay valid.
    for start, end, replacement in sorted(edits, reverse=True):
        text = (
            text[: start - node.start_byte]
            + replacement
            + text[end - node.start_byte :]
        )
    if name is not None:
        text = text[name.start_byte - node.start_byte :]
    try:
        # What still will not split is refused.
        return _command_words_only(shlex.split(text.decode()))
    except ValueError:
        return None


def _is_code(words: list[str]) -> bool:
    """Whether words built from a captured stdin run it as shell code."""
    from ._credential_output import (
        _RUNNER_INPUT_PATTERN,
        _SHELLS,
        _runner_input_is_code,
        _shell_options,
        _unwrap,
    )

    if _runner_input_is_code(words, _RUNNER_INPUT_PATTERN):
        return True
    words = _unwrap(words)
    if not words:
        return False
    name, args = PurePosixPath(words[0]).name, words[1:]
    file_marker = _FILE.decode()
    if words[0] in {"source", "."}:
        if args[:1] == ["--"]:
            args = args[1:]
        return bool(args) and args[0] == file_marker
    if name in _SHELLS and file_marker in args:
        # Reuse the shell's operand parser: only replacing the actual script
        # operand with /dev/stdin changes it to a stdin-code invocation. A
        # positional argument or option value must not be mistaken for code.
        _, scripts, stdin_code = _shell_options(name, args)
        replaced = ["/dev/stdin" if arg == file_marker else arg for arg in args]
        return (
            not scripts
            and stdin_code is False
            and _shell_options(name, replaced)[2] is True
        )
    return False


def _tab_stripped_heredoc_captures(redirect: "Node") -> bool:
    """Whether a `<<-` heredoc body holds a captured substitution.

    tree-sitter-bash leaves the body of a `<<-` heredoc unparsed, so reparse
    it the way bash reads it: leading tabs removed, as a plain `<<` heredoc.
    """
    from ..tools.shell import _parse_bash

    text = redirect.text or b""
    if not text.startswith(b"<<-"):
        return False
    lines = [line.lstrip(b"\t") for line in text[len(b"<<-") :].split(b"\n")]
    root = _parse_bash(b": <<" + b"\n".join(lines) + b"\n")
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "heredoc_redirect" and _captured(node):
            return True
        pending.extend(node.named_children)
    return False


def captured_into_shell_stdin(redirects: "list[Node]", words: list[str]) -> bool:
    """Whether a here-string or heredoc feeds piped, captured text to a shell.

    `echo env | bash <<< "$(cat)"` expands `$(cat)` against the piped stdin,
    then hands the result to `bash` on its own stdin, where it runs as code.
    ``words`` are the command's words with redirects removed; ``redirects``
    are its redirect nodes. A quoted heredoc delimiter has no substitutions,
    so nothing is captured there.
    """
    from ._credential_output import _SHELLS, _shell_options, _unwrap

    feeds = [
        r
        for r in redirects
        if r.type in {"herestring_redirect", "heredoc_redirect"}
        and (_captured(r) or _tab_stripped_heredoc_captures(r))
    ]
    if not feeds:
        return False
    words = _unwrap(words)
    if not words or PurePosixPath(words[0]).name not in _SHELLS:
        return False
    _, _, stdin_code = _shell_options(PurePosixPath(words[0]).name, words[1:])
    return stdin_code is True


def captured_redirect_reason(node: "Node", words: list[str], piped: bool) -> str | None:
    """REASON when a statement's here-string/heredoc feeds captured stdin to a shell."""
    redirects = [c for c in node.named_children if c.type.endswith("_redirect")]
    return REASON if piped and captured_into_shell_stdin(redirects, words) else None


def captured_stdin_reason(node: "Node") -> str | None:
    """Refuse `eval "$(cat)"`, `sh -c "$(cat)"` and `source <(cat)` on a pipe."""
    captured = _captured(node)
    if not captured:
        return None
    words = _words_with_markers(node, captured)
    if words is None or _is_code(words):
        return REASON
    if captured_into_shell_stdin(
        [c for c in node.named_children if c.type.endswith("_redirect")], words
    ):
        return REASON
    return None
