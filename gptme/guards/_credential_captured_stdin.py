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
    from ._bash_parse import _parse_bash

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


# Redirects that belong to a command. Their operands are not argv, and their
# boundaries are only reliable from the parse tree: shlex-splitting cannot tell
# where `<<< '${'` ends, and character counting mistakes literal data for an
# unfinished expansion (`eval <<< '${' env` must still see `env`).
_REDIRECT_TYPES = frozenset(
    {"file_redirect", "herestring_redirect", "heredoc_redirect"}
)


def _redirect_spans(node: "Node") -> list[tuple[int, int]]:
    """Byte spans of the redirect nodes attached to this command."""
    return [
        (child.start_byte, child.end_byte)
        for child in node.children
        if child.type in _REDIRECT_TYPES
    ]


def hoisted_operands(redirects: "list[Node]") -> "list[Node]":
    """Argv words tree-sitter folded into a redirect, in source order.

    `bash 2>&1 -c env` parses as the command `bash` plus a file redirect with
    destinations `1`, `-c`, `env`: every destination after the first is an
    argument of the command. A heredoc likewise keeps the words after its
    delimiter (`bash <<EOF -c env`).
    """
    found: list[Node] = []
    for redirect in redirects:
        if redirect.type == "file_redirect":
            # `>&-` / `<&-` close a descriptor and take no operand, so a word
            # after them is argv (`eval 2>&- "$(cat)"`), unlike `2>&1 -c env`.
            # tree-sitter reads the `-c` of `2>&- -c env` as an ERROR node.
            closes = _redirect_operator(redirect) in {">&-", "<&-"}
            skipped = {"file_descriptor"} if closes else {"file_descriptor", "ERROR"}
            targets = [c for c in redirect.named_children if c.type not in skipped]
            found += targets if closes else targets[1:]
        elif redirect.type == "heredoc_redirect":
            found += redirect.children_by_field_name("argument")
    return sorted(found, key=lambda c: c.start_byte)


def _redirect_operator(redirect: "Node") -> str:
    """The redirect operator: `<<<`, `<&`, `<`, `>&-`... without any descriptor."""
    return next((c.type for c in redirect.children if c.type != "file_descriptor"), "")


def _redirect_target(redirect: "Node", operator: str) -> int:
    """The descriptor a redirect rewrites: its prefix, else 0 for `<` and 1 for `>`."""
    descriptor = next(
        (c for c in redirect.children if c.type == "file_descriptor"), None
    )
    digits = (descriptor.text or b"") if descriptor is not None else b""
    if digits.isdigit():
        return int(digits)
    if descriptor is None and _names_new_descriptor(redirect):
        # `{fd}<file` opens a fresh descriptor (>= 10) and leaves 0, 1 and 2
        # alone. Keyed by position so two of them never share a table slot.
        return -1 - redirect.start_byte
    return 1 if operator.startswith((">", "&>")) else 0


def _names_new_descriptor(redirect: "Node") -> bool:
    """Whether a `{name}` word is glued to the front of this redirect.

    tree-sitter does not see `{fd}` as a descriptor: it parses it as a word of
    the command, or as the tail of the statement the redirect is attached to.
    """
    from ._credential_words import _FD_NAME

    previous = redirect.prev_sibling
    if previous is None or previous.end_byte != redirect.start_byte:
        return False
    words = (previous.text or b"").split()
    return bool(words) and bool(_FD_NAME.fullmatch(words[-1]))


def _stdin_path_source(redirect: "Node") -> int | None:
    """The descriptor a `< path` redirect reopens, -1 if unknown, None for a file.

    `/dev/stdin`, `/dev/fd/N` and `/proc/self/fd/N` name a descriptor this
    process already holds; a path that expands or globs may name one too.
    """
    import posixpath

    from ._credential_output import _DYNAMIC_PATH, _STDIN_PATHS, _unquoted

    target = next(
        (
            c
            for c in redirect.named_children
            if c.type not in {"file_descriptor", "ERROR"}
        ),
        None,
    )
    if target is None:
        return None
    path = _unquoted(target)
    previous = redirect.prev_sibling
    if (
        ("$(" in path or "`" in path)
        and previous is not None
        and previous.type == "ERROR"
        and previous.end_byte == redirect.start_byte
    ):
        # tree-sitter reads `bash 2>&1 <<< "$(cat)"` as an `ERROR <<` followed
        # by a `<` file redirect whose operand is the here-string text, so it
        # is the feed itself. A real `< "$(echo /dev/stdin)"` has no such
        # neighbour and falls through to the dynamic-path rule below.
        return None
    if _DYNAMIC_PATH.search(path):
        return -1
    if not path.startswith("/"):
        return None
    path = posixpath.normpath("/" + path.lstrip("/"))
    if path in _STDIN_PATHS:
        return 0
    match = re.fullmatch(r"/(?:dev|proc/self)/fd/(\d+)", path)
    return int(match.group(1)) if match else None


def _last_stdin_redirect(redirects: "list[Node]") -> "Node | None":
    """The redirect that supplies stdin after all of them ran, in source order.

    Later redirects override earlier ones, so `bash <<< "$(cat)" 2>&1 <<< :`
    runs only `:` and its earlier captured operand never reaches the shell.
    Descriptor copies carry a feed with them: in
    `bash <<< "$(cat)" 3<&0 <&3` fd 3 saves the here-string and `<&3` puts it
    back, so the table below tracks what each descriptor holds.
    """
    table: dict[int, Node | None] = {}
    for redirect in sorted(redirects, key=lambda r: r.start_byte):
        operator = _redirect_operator(redirect)
        target = _redirect_target(redirect, operator)
        if operator in {"<&", ">&"}:
            # The word after the operator is the source: `3`, `3-`, `-`, and
            # also `"3"` or `\\3`, which bash unquotes before use.
            source = next(
                (
                    re.sub(rb"""["'\\]""", b"", c.text or b"")
                    for c in redirect.children
                    if c.type not in {"file_descriptor", operator}
                ),
                b"",
            )
            digits = source.rstrip(b"-")
            if not digits.isdigit() and source != b"-":
                # `<&$fd` or `<&"$x"`: the source is unknown, so keep the
                # feed we have rather than guess that it was replaced.
                continue
            # `<&N` copies whatever fd N holds now; `<&-` closes.
            table[target] = table.get(int(digits)) if digits else None
            if source.endswith(b"-") and digits:
                table[int(digits)] = None  # `<&3-` moves: the source closes
        elif operator in {"<&-", ">&-"}:
            table[target] = None
        elif operator == "<" and (path_fd := _stdin_path_source(redirect)) is not None:
            # `< /dev/stdin` reopens what stdin already is, so the feed
            # survives; `< /dev/fd/3` copies fd 3. An unknown path keeps it.
            table[target] = table.get(path_fd if path_fd >= 0 else target)
        elif operator in {"<<<", "<<", "<<-", "<"}:
            table[target] = redirect
        else:  # `>`, `>>`, `<>`...: stdin (if it is fd 0) is no longer a capture
            table[target] = None
    return table.get(0)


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


def stdin_consumers(node: "Node") -> list["Node"]:
    """Commands a redirect over ``node`` feeds: the last of a list, all of a group.

    `{ bash; }` is one compound_statement, so a heredoc on the group reaches
    `bash`. A nested redirected command (`bash < /dev/null`) is returned as
    that redirected_statement so its own stdin can be inspected.
    """
    while node.type in {"pipeline", "list"} and node.named_children:
        node = node.named_children[-1]
    if node.type in _GROUPS or node.type in _COMPOUND_COMMANDS:
        return _group_commands(node)
    if node.type == "command":
        # `f() { bash; }; f <<EOF`: the call hands its redirect to the body.
        return [node, *_function_body_commands(node, set())]
    return [node]


# Every statement inside these inherits the redirect on the whole.
_GROUPS = {"pipeline", "list", "compound_statement", "subshell", "do_group"}
# Compound commands whose conditions and bodies run under their redirect
# (gptme/gptme#7045): `if true; then bash; fi <<EOF` runs the heredoc.
# `until` parses as a while_statement and `select` as a for_statement.
_COMPOUND_COMMANDS = {
    "if_statement",
    "elif_clause",
    "else_clause",
    "while_statement",
    "for_statement",
    "c_style_for_statement",
    "case_statement",
    "case_item",
    "negated_command",
}
# Parts of a compound command that are expanded rather than run: a `for`
# list, a `case` word or pattern, an arithmetic `for` header. They read the
# feed only through a command substitution (`for i in $(bash); ...`).
_EXPANDED_FIELDS = {
    "for_statement": {"variable", "value"},
    "case_statement": {"value"},
    "case_item": {"value"},
    "c_style_for_statement": {"initializer", "condition", "update"},
}


def _group_commands(
    node: "Node", seen: set[tuple[int, int, str]] | None = None
) -> list["Node"]:
    """Every command a redirect on an enclosing compound feeds, ``node`` down.

    ``seen`` holds the function definitions already expanded, shared across
    the walk: each body is expanded once, so neither recursion (`f() { f; }`)
    nor a call chain that doubles at each level can blow up.
    """
    if seen is None:
        seen = set()
    if node.type in _GROUPS:
        return [
            c for child in node.named_children for c in _group_commands(child, seen)
        ]
    if node.type in _COMPOUND_COMMANDS:
        expanded = _EXPANDED_FIELDS.get(node.type, set())
        members: list[Node] = []
        for i, child in enumerate(node.children):
            if not child.is_named:
                continue
            if node.field_name_for_child(i) in expanded:
                members.extend(_substitution_commands(child, seen))
            else:
                members.extend(_group_commands(child, seen))
        return members
    if node.type == "function_definition":
        # Defining a function runs nothing; a call resolves the body below.
        return []
    if node.type == "redirected_statement":
        body = node.child_by_field_name("body")
        # A nested compound that keeps the inherited stdin hands it on:
        # `{ while :; do bash; done 2>&1; } <<EOF`.
        # One that replaces it (`< /dev/null`) is checked as its own statement.
        # Either way its redirect operands expand under the outer feed:
        # `{ { :; } > "$(bash)"; } <<EOF` runs the heredoc.
        if body is not None and (
            body.type in _GROUPS or body.type in _COMPOUND_COMMANDS
        ):
            operands = [
                c
                for redirect in node.named_children
                if redirect.type.endswith("_redirect")
                for c in _substitution_commands(redirect, seen)
            ]
            members = (
                _group_commands(body, seen)
                if consumes_inherited_stdin(node)
                else [node]
            )
            return [*members, *operands]
        call = body if body is not None and body.type == "command" else None
        return [
            node,
            *(
                _function_body_commands(call, seen)
                if call is not None and consumes_inherited_stdin(node)
                else []
            ),
            *_substitution_commands(node, seen),
        ]
    if node.type == "command":
        return [
            node,
            *_function_body_commands(node, seen),
            *_substitution_commands(node, seen),
        ]
    return [node, *_substitution_commands(node, seen)]


def _substitution_commands(
    node: "Node", seen: set[tuple[int, int, str]]
) -> list["Node"]:
    """Commands in `$(...)` / `<(...)` under ``node``: both inherit its stdin.

    Expansion comes before a simple command's own redirects, so
    `{ echo $(bash) < /dev/null; } <<EOF` still runs the heredoc.
    """
    found: list[Node] = []
    pending = [node]
    while pending:
        child = pending.pop()
        if child.type == "command_substitution" or (
            child.type == "process_substitution"
            and child.children
            and child.children[0].type == "<("
        ):
            found.extend(
                c
                for inner in child.named_children
                for c in _group_commands(inner, seen)
            )
            continue
        pending.extend(child.named_children)
    return found


def _function_body_commands(
    call: "Node", seen: set[tuple[int, int, str]]
) -> list["Node"]:
    """Commands in the body of a same-script function ``call`` invokes.

    A function defined outside the checked text cannot be resolved; a plain
    command name falls through to the caller's shell-name check.
    """
    from ._credential_output import _unwrap
    from ._credential_words import _split_words

    # Resolve the name as bash does: `$'f'`, `"f"` and `time f` all call `f`.
    words = _split_words(call, decode_ansi_c=True)
    unwrapped = _unwrap(words) if words else []
    if not unwrapped:
        return []
    name = unwrapped[0].encode()
    root = call
    while root.parent is not None:
        root = root.parent
    found: list[Node] = []
    pending = [root]
    while pending:
        node = pending.pop()
        pending.extend(node.named_children)
        if node.type != "function_definition" or _span(node) in seen:
            continue
        defined = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if defined is None or body is None or defined.text != name:
            continue
        seen.add(_span(node))
        # `f() { bash; } < /dev/null` reads /dev/null on every call.
        if not consumes_inherited_stdin(node):
            continue
        found.extend(_group_commands(body, seen))
    return found


def _command_redirects(node: "Node") -> list["Node"]:
    """Stdin-relevant redirects attached to this command or its wrapper."""
    redirects = [c for c in node.named_children if c.type.endswith("_redirect")]
    if node.type == "redirected_statement":
        inner = node.child_by_field_name("body")
        if inner is not None:
            redirects = [
                *redirects,
                *[c for c in inner.named_children if c.type.endswith("_redirect")],
            ]
    return redirects


def _last_of(node: "Node") -> "Node":
    """The last command of a list or pipeline: the one a trailing redirect binds."""
    while node.type in {"pipeline", "list"} and node.named_children:
        node = node.named_children[-1]
    return node


def _span(node: "Node") -> tuple[int, int, str]:
    return (node.start_byte, node.end_byte, node.type)


def _closes_stdin(redirects: list["Node"]) -> bool:
    """True when a redirect closes fd 0 (`<&-`, `<>`) without supplying a feed."""
    for redirect in redirects:
        operator = _redirect_operator(redirect)
        if _redirect_target(redirect, operator) != 0:
            continue
        if operator in {"<>", "<&-", ">&-"}:
            return True
        if operator in {"<&", ">&"}:
            source = next(
                (
                    re.sub(rb"""["'\\]""", b"", c.text or b"")
                    for c in redirect.children
                    if c.type not in {"file_descriptor", operator}
                ),
                b"",
            )
            if source == b"-":
                return True
    return False


def consumes_inherited_stdin(node: "Node") -> bool:
    """False when ``node`` replaces inherited stdin with its own redirect.

    `{ bash < /dev/null; } <<EOF` must not treat the outer heredoc as bash's
    script: bash reads `/dev/null`. `< /dev/stdin` reopens the inherited feed.
    """
    redirects = _command_redirects(node)
    if _last_stdin_redirect(redirects) is not None:
        return False
    return not _closes_stdin(redirects)


def consumes_outer_stdin(
    statement: "Node", body: "Node", outer_redirects: list["Node"]
) -> bool:
    """Whether ``body`` still reads ``statement``'s redirect after its own apply.

    Redirects on the statement body and on the statement itself are one
    command (`bash <<< : 2>&1 <<< printenv`): last stdin redirect wins, in
    source order. A nested group member inherits the group's feed first, then
    applies its own (`{ bash < /dev/null; } <<EOF` reads `/dev/null`).
    """
    top = statement.child_by_field_name("body")
    last = top
    while (
        last is not None and last.type in {"pipeline", "list"} and last.named_children
    ):
        last = last.named_children[-1]
    own = _command_redirects(body)
    if last is not None and _span(body) == _span(last):
        feed = _last_stdin_redirect([*own, *outer_redirects])
        if feed is None:
            return not _closes_stdin([*own, *outer_redirects])
        return _span(feed) in {_span(redirect) for redirect in outer_redirects}
    return consumes_inherited_stdin(body)


def compound_consumer_reason(
    statement: "Node",
    body: "Node",
    outer_redirects: list["Node"],
    body_piped: bool,
    depth: int,
    herestring_overridden: set[tuple[int, int, str]],
) -> str | None:
    """Refuse if ``body`` would run ``statement``'s heredoc/here-string as code."""
    from ._credential_output import (
        _SHELLS,
        _herestring_raw_reason,
        _shell_options,
        _unwrap,
        credential_output_reason,
    )
    from ._credential_words import _hoisted_words, _split_words

    command = (
        body.child_by_field_name("body")
        if body.type == "redirected_statement"
        else body
    )
    body_words = (
        _split_words(command, decode_ansi_c=True) if command is not None else []
    )
    if body_words is None:
        # Fail closed: a body that will not split cannot be told from a shell.
        body_words = ["bash"]
    # Words after the statement's redirect (`f <<EOF -c true`) are arguments
    # of the statement's own command, never of a group member or of a
    # command in a called function's body.
    top = statement.child_by_field_name("body")
    own_command = top is not None and _span(body) == _span(_last_of(top))
    raw_words = [
        *body_words,
        *_hoisted_words(_command_redirects(body)),
        *(_hoisted_words(outer_redirects) if own_command else []),
    ]
    words = _unwrap(raw_words)
    reads_outer = consumes_outer_stdin(statement, body, outer_redirects)
    if (
        body_piped
        and reads_outer
        and (reason := captured_redirect_reason(statement, raw_words, body_piped))
    ):
        return reason
    if not reads_outer or not words:
        return None
    if PurePosixPath(words[0]).name not in _SHELLS:
        return None
    child_shell = PurePosixPath(words[0]).name
    _, _, stdin_code = _shell_options(child_shell, words[1:])
    if not stdin_code:
        return None
    if reason := captured_redirect_reason(statement, words, body_piped):
        return reason
    # A child shell only governs its own code. Reassigning the enclosing
    # `shell` would re-check earlier siblings under the wrong shell:
    # `zsh -c 'typeset TOKEN; bash <<EOF...'` must still apply zsh's
    # named-value printing rule.
    for redirect in statement.named_children:
        for child in redirect.named_children:
            if child.type == "heredoc_body":
                if reason := credential_output_reason(
                    (child.text or b"").decode(),
                    depth + 1,
                    shell=child_shell,
                ):
                    return reason
    # Several here-strings feeding one shell: bash applies the last, so an
    # earlier operand the parser did surface is overridden and must not
    # decide on its own. Let the raw recovery below judge the last operand.
    marked = command if command is not None else body
    if len(_herestring_offsets(statement)) > 1:
        herestring_overridden.add((marked.start_byte, marked.end_byte, marked.type))
    # tree-sitter-bash drops the `<<<` operator when it follows another
    # redirect: `bash 2>&1 <<< env` parses as an ERROR plus a plain
    # file_redirect, so the here-string never appears as a
    # herestring_redirect node. Recover the operand from the raw statement.
    return _herestring_raw_reason(statement, depth, shell=child_shell)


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
        _split_words,
        _stdin_after,
        _unquoted,
        _unwrap,
    )

    if node.type == "command":
        split = _split_words(node)
        if split is None:
            return True  # cannot tell what it runs: assume it copies stdin
        words = _unwrap(split)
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


def _captured(
    node: "Node", extra: "list[Node] | None" = None
) -> list[tuple[int, int, bytes]]:
    """Substitutions in a command that capture the stdin the command inherited.

    ``extra`` are operands tree-sitter folded into a hoisted redirect.
    """
    found: list[tuple[int, int, bytes]] = []
    pending = [*node.named_children, *(extra or [])]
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
    node: "Node",
    captured: list[tuple[int, int, bytes]],
    operands: "list[Node] | None" = None,
) -> list[str] | None:
    """`_words` with the captured substitutions replaced by their markers.

    ``operands`` are argv words folded into a hoisted redirect; they follow the
    command's own words.
    """
    from ._credential_words import _glued_descriptors

    name = node.child_by_field_name("name")
    start = name.start_byte if name is not None else node.start_byte
    redirects = _redirect_spans(node)
    edits = [(s, e, b"") for s, e in _glued_descriptors(node) + redirects]

    def in_redirect(edit: tuple[int, int, bytes]) -> bool:
        return any(s <= edit[0] and edit[1] <= e for s, e in redirects)

    replaced = captured + _ansi_c_strings(node, captured)
    edits += [edit for edit in replaced if edit[1] > start and not in_redirect(edit)]
    # Slice from the command name first: offsets shift once a span is removed.
    text = (node.text or b"")[start - node.start_byte :]
    # Last first, so earlier offsets stay valid.
    for edit_start, edit_end, replacement in sorted(edits, reverse=True):
        if edit_end <= start:
            continue
        text = text[: edit_start - start] + replacement + text[edit_end - start :]
    for operand in operands or []:
        piece = operand.text or b""
        for edit_start, edit_end, replacement in sorted(captured, reverse=True):
            if operand.start_byte <= edit_start and edit_end <= operand.end_byte:
                piece = (
                    piece[: edit_start - operand.start_byte]
                    + replacement
                    + piece[edit_end - operand.start_byte :]
                )
        text += b" " + piece
    try:
        # What still will not split is refused.
        return shlex.split(text.decode())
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
    from ._bash_parse import _parse_bash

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
    """Whether a here-string or heredoc feeds piped, captured text to a command
    that runs its stdin as code.

    `echo env | bash <<< "$(cat)"` expands `$(cat)` against the piped stdin,
    then hands the result to `bash` on its own stdin, where it runs as code.
    ``words`` are the command's words with redirects removed; ``redirects``
    are its redirect nodes. A quoted heredoc delimiter has no substitutions,
    so nothing is captured there. What counts as running stdin is the same
    question as for a plain pipe, so ask it: `source /dev/stdin`, `sudo -s`
    and `bash -c bash` all qualify.
    """
    from ._credential_output import credential_output_reason

    feed = _last_stdin_redirect(redirects)
    if feed is None or not (_captured(feed) or _tab_stripped_heredoc_captures(feed)):
        return False
    return (
        bool(words)
        and credential_output_reason(shlex.join(words), 1, piped=True) is not None
    )


def captured_redirect_reason(node: "Node", words: list[str], piped: bool) -> str | None:
    """REASON when a statement's here-string/heredoc feeds captured stdin to a shell."""
    redirects = [c for c in node.named_children if c.type.endswith("_redirect")]
    return REASON if piped and captured_into_shell_stdin(redirects, words) else None


def captured_stdin_reason(
    node: "Node", hoisted: "list[Node] | None" = None
) -> str | None:
    """Refuse `eval "$(cat)"`, `sh -c "$(cat)"` and `source <(cat)` on a pipe.

    ``hoisted`` are redirects tree-sitter attached to the enclosing statement
    instead of this command; they still apply to it in source order, so a
    later stdin redirect there can override this command's own here-string.
    """
    operands = hoisted_operands(hoisted or [])
    captured = _captured(node, operands)
    if not captured:
        return None
    words = _words_with_markers(node, captured, operands)
    if words is None or _is_code(words):
        return REASON
    redirects = [c for c in node.named_children if c.type.endswith("_redirect")]
    if captured_into_shell_stdin([*redirects, *(hoisted or [])], words):
        return REASON
    return None


# A `<<<` inside `$(...)`, backticks or `<(...)` belongs to a nested command,
# not to the statement's own stdin: `bash <<< "$(cat)"$(: <<< x)` has one.
_QUOTED_WORD_NODES = frozenset(
    {
        "heredoc_body",
        "comment",
        "string",
        "raw_string",
        "ansi_c_string",
        "command_substitution",
        "process_substitution",
    }
)


def _herestring_offsets(node: "Node") -> list[tuple[bytes, int]]:
    """Return (text, offset) for every `<<<` that is real redirect syntax.

    A `<<<` inside a comment, a heredoc body or a quoted word is not redirect
    syntax: `bash <<'EOF'\\n# <<< bash -x\\nEOF` runs only a comment, and in
    `bash --rcfile 'a<<<b' 2>&1 <<< env` the first `<<<` is part of a quoted
    argument, not the operator that feeds `env`.
    """
    text = node.text or b""
    excluded: list[tuple[int, int]] = []
    pending = list(node.named_children)
    while pending:
        child = pending.pop()
        # Any quoted-word node can contain a literal `<<<` that is not the
        # redirect operator: `string`/`raw_string` (`"…"`, `'…'`) and
        # `ansi_c_string` (`$'…'`). Missing the ANSI-C spelling let
        # `bash --rcfile $'a<<<b' 2>&1 <<< printenv` hide the real operator.
        # Match the node types explicitly: a substring test also matches
        # `herestring_redirect`, which hid the first real operator in
        # `bash <<< printenv 2>&1 <<< 'echo MARKER'`.
        if child.type in _QUOTED_WORD_NODES:
            excluded.append(
                (child.start_byte - node.start_byte, child.end_byte - node.start_byte)
            )
        pending.extend(child.named_children)
    offsets: list[tuple[bytes, int]] = []
    search_from = 0
    while True:
        index = text.find(b"<<<", search_from)
        if index < 0:
            return offsets
        # `3<<< x` feeds fd 3; only a stdin descriptor (or none) counts.
        # The `&` of `2>&1` or `>&2` belongs to the copy, not to a separator,
        # so `bash 2>&1<<< env` still has a stdin here-string.
        descriptor = re.search(rb"(?:^|[\s;|()]|(?<![<>])&)(\d+)$", text[:index])
        # `{fd}<<< x` opens a new descriptor, so stdin keeps what it had.
        named = re.search(rb"(?:^|[\s;|()&])\{[A-Za-z_]\w*\}$", text[:index])
        if (
            not any(start <= index < end for start, end in excluded)
            and not (descriptor and descriptor.group(1).strip(b"0"))
            and not named
        ):
            offsets.append((text, index))
        search_from = index + 3
