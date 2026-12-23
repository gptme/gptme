"""Refuse secrets that a shell script reads back through positional parameters.

`sh -c 'echo "$1"' _ "$API_KEY"` prints the secret as `$1`, which the
name-based rules never see. Substituting operand text for `$N` and re-scanning
does not converge: expansion modifiers, `shift`, `set`, functions and zsh's
`argv` each reopen it. So this fails closed instead. When a shell operand
expands a secret-named variable, the command is refused unless the parsed
script provably never reads its positional parameters. Only counts and lengths
(`$#`, `${#1}`) are treated as reads that print nothing.
"""

import re
from typing import TYPE_CHECKING

from ._bash_parse import _parse_bash
from ._credential_shells import CSH_SHELLS
from ._credential_words import _split_words

if TYPE_CHECKING:
    from tree_sitter import Node

_SECRET_NAME = re.compile(
    r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)",
    re.IGNORECASE,
)
# A `$NAME` or `${NAME...}` left in an unquoted argv word. `${#NAME}` is a
# length, not the value.
_EXPANDED_NAME = re.compile(r"\$(?:\{(?!#)!?)?([A-Za-z_]\w*)")
# zsh keeps the positional parameters in `argv` too; bash mirrors them in
# BASH_ARGV under extdebug.
_POSITIONAL_ARRAYS = frozenset({"@", "*", "argv", "BASH_ARGV"})
# Builtins that rebind the positional parameters, read them without naming
# them, or run a string as code that can name them.
_CONSUMERS = frozenset(
    {"shift", "set", "getopts", "eval", "trap", "alias", "source", "."}
    | {"mapfile", "readarray"}  # `-C CALLBACK` is code
)
_POSITIONAL_REASON = (
    "Credential output blocked: a secret is passed to a shell script as a "
    "positional parameter, and the script reads its positional parameters. "
    "Reference the variable by name inside the script instead."
)


def _expands_secret(word: str) -> bool:
    return any(_SECRET_NAME.search(m) for m in _EXPANDED_NAME.findall(word))


def _reads_positional(node: "Node") -> bool:
    """True when a `$...`/`${...}` node may expand a positional parameter."""
    types = [child.type for child in node.children]
    if "!" in types:
        return True  # `${!x}` with x=1 reads `$1`; `${!#}` is the last operand.
    param = next(
        (
            child
            for child in node.named_children
            if child.type in {"variable_name", "special_variable_name", "subscript"}
        ),
        None,
    )
    if param is None:
        # `${#}` is the count; any other shape is not understood here.
        return types != ["${", "#", "}"]
    if param.type == "subscript":
        param = param.child_by_field_name("name") or param.named_children[0]
    text = (param.text or b"").decode()
    if not (text.isdigit() or text in _POSITIONAL_ARRAYS):
        return False
    # `${#1}` is a length and `${#@}` a count; neither prints a value.
    return not (node.type == "expansion" and types == ["${", "#", param.type, "}"])


def _consumes_positionals(node: "Node") -> bool:
    words = _split_words(node)
    if words is None:
        return True
    while words and words[0] in {"command", "builtin"}:
        words = words[1:]
        while words and words[0].startswith("-"):
            words = words[1:]
    if not words:
        return False
    name = words[0]
    # A computed name (`$cmd`, `$(echo shift)`) may be any of the consumers.
    return name in _CONSUMERS or "$" in name or "`" in name


def _script_reads_positionals(script: str) -> bool:
    root = _parse_bash(script.encode())
    if root.has_error:
        return True  # `${(P)x}`, `$argv[1]`-style zsh forms do not parse
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type == "function_definition":
            return True  # its own `$1` hides what a caller passes it
        if node.type == "for_statement" and node.child_by_field_name("value") is None:
            return True  # `for x; do` and `select x; do` iterate "$@"
        if node.type in {"simple_expansion", "expansion"} and _reads_positional(node):
            return True
        if node.type == "command" and _consumes_positionals(node):
            return True
        pending.extend(node.children)
    return False


def positional_secret_reason(
    name: str, args: list[str], scripts: list[str], stdin_code: bool | None
) -> str | None:
    """Refuse a shell that may read a secret operand as `$1`, `$@`, `argv`...

    ``args`` follow the shell name, ``scripts`` are its literal `-c` scripts and
    ``stdin_code`` says it reads its code from stdin. Every argument other than
    the scripts counts as an operand: a superset of the real positional
    parameters, so a misread option can only add refusals.
    """
    operands = list(args)
    for script in scripts:
        if script in operands:
            operands.remove(script)
    if not any(_expands_secret(word) for word in operands):
        return None
    if stdin_code or (scripts and (name == "fish" or name in CSH_SHELLS)):
        # Code from stdin is not visible here, and fish/csh syntax is not bash's.
        return _POSITIONAL_REASON
    if any(_script_reads_positionals(script) for script in scripts):
        return _POSITIONAL_REASON
    return None
