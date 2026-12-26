"""Secret-named expansions in argv, including ones a script reads back as `$1`.

`sh -c 'echo "$1"' _ "$API_KEY"` prints the secret as `$1`, which the
name-based rules never see. Substituting operand text for `$N` and re-scanning
does not converge (#6756), and neither does listing the ways a script can
read its positional parameters: bash re-evaluates quoted text in prompt
expansion (`${x@P}`), compound and arithmetic assignments, subscripts of the
names given to `read`, `printf -v`, `unset`, `test -v` and more. So this is an
allowlist. When a shell operand expands a secret-named variable, the script
must parse into plain commands, quoting, `${NAME}` and `${#...}` expansions,
redirects and simple control flow, with no builtin outside a small inert set.
Anything else is refused. Counts and lengths (`$#`, `${#1}`) print no value.
"""

import re
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ._bash_parse import _parse_bash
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
# Shells whose language tree-sitter-bash reads faithfully enough to allowlist.
# zsh (flags, glob qualifiers, `argv`), ksh, fish and csh are refused outright.
_CHECKED_SHELLS = frozenset({"bash", "sh", "dash", "ash", "rbash", "posh"})
# Names that hold positional parameters or `$0` without being spelled `$N`.
_POSITIONAL_NAMES = frozenset({"argv", "BASH_ARGV", "BASH_ARGV0", "ZSH_ARGZERO"})
_SAFE_NODES = frozenset(
    {"program", "comment", "command", "command_name", "word", "number"}
    | {"string", "string_content", "raw_string", "ansi_c_string", "concatenation"}
    | {"translated_string", "simple_expansion", "expansion", "variable_name"}
    | {"special_variable_name", "command_substitution", "process_substitution"}
    | {"pipeline", "list", "redirected_statement", "file_redirect", "file_descriptor"}
    | {"herestring_redirect", "heredoc_redirect", "heredoc_start", "heredoc_body"}
    | {"heredoc_content", "heredoc_end", "subshell", "compound_statement"}
    | {"if_statement", "elif_clause", "else_clause", "negated_command"}
    | {"while_statement", "do_group", "for_statement", "variable_assignment"}
    # `[ ... ]` only: the `test` builtin does no arithmetic evaluation.
    | {"test_command", "unary_expression", "binary_expression", "test_operator"}
)
# Every bash/dash builtin may rebind, read or re-evaluate positional
# parameters (`shift`, `getopts`, `eval`, `read 'a[$(...)]'`...) except these.
_SAFE_BUILTINS = frozenset({":", "true", "false", "echo", "printf", "test", "["})
# Builtins whose `-v NAME` option evaluates a subscript of NAME, so an argument
# that can expand to an option word is as dangerous as a literal `-v`.
_OPTION_BUILTINS = frozenset({"printf", "test", "["})
_SAFE_BUILTINS |= {"cd", "pwd", "exit", "return", "break", "continue"}
_BUILTINS = frozenset(
    ". : [ alias bg bind break builtin caller cd command compgen complete compopt "
    "continue coproc declare dirs disown echo enable eval exec exit export false "
    "fc fg getopts hash help history jobs kill let local logout mapfile popd "
    "printf pushd pwd read readarray readonly return select set shift shopt "
    "source suspend test times trap true type typeset ulimit umask unalias unset "
    "wait chdir".split()
)
# Bash gives some uppercase names the integer attribute (`RANDOM`, `SRANDOM`,
# `OPTIND`, `HISTCMD`), so assigning to one evaluates the value as arithmetic
# and runs the command substitution in an `a[$(...)]` subscript. Only
# `declare -i` and friends add the attribute elsewhere, and those are refused.
_PLAIN_VARIABLE = re.compile(r"(?=[A-Za-z_]*[a-z])[A-Za-z_]\w*\Z")
_POSITIONAL_REASON = (
    "Credential output blocked: a secret is passed to a shell script as a "
    "positional parameter, and the script may read its positional parameters. "
    "Reference the variable by name inside the script instead."
)


def _prints_secret_expansion(arguments: list["Node"]) -> bool:
    pending = list(arguments)
    while pending:
        child = pending.pop()
        # Substitutions execute their own commands; the main traversal checks
        # those separately. Assignments and redirects are not printed argv.
        if child.type == "command_substitution":
            continue
        if child.type == "variable_name" and _SECRET_NAME.search(
            (child.text or b"").decode()
        ):
            parent_text = (child.parent.text or b"") if child.parent else b""
            # Length/presence diagnostics do not print the value. Continue
            # visiting children so ${TOKEN:+$OTHER_TOKEN} still gets checked.
            suffix = parent_text[len(child.text or b"") + 2 :]
            if not parent_text.startswith(b"${#") and not suffix.startswith(
                (b":+", b"+")
            ):
                return True
        pending.extend(child.named_children)
    return False


def _expands_secret(word: str) -> bool:
    return any(_SECRET_NAME.search(m) for m in _EXPANDED_NAME.findall(word))


def _inert_expansion(node: "Node") -> bool:
    """`$NAME`, `${NAME}`, `${#ANY}`, `$#`, `$?`...: no positional value."""
    types = [child.type for child in node.children]
    names = [c for c in node.named_children if c.type.endswith("variable_name")]
    if types in (["${", "#", "}"], ["$", "special_variable_name"]):
        # `${#}` and `$#`, `$?`, `$$`, `$!`, `$-`, `$_`; not `$@`/`$*`.
        return not names or (names[0].text or b"") not in {b"@", b"*"}
    if len(names) != 1:
        return False
    if types[:2] == ["${", "#"] and len(types) == 4:
        return True  # `${#1}` is a length, `${#@}` a count.
    text = (names[0].text or b"").decode()
    if text.isdigit() or text in _POSITIONAL_NAMES or names[0].type != "variable_name":
        return False
    return types in (["$", "variable_name"], ["${", "variable_name", "}"])


# Brace and glob characters: a word holding one can expand into any name.
_GLOB_OR_BRACE = re.compile(r"[{*?\[]")


def _expands_to_option_word(node: "Node") -> bool:
    """True when an argument holds an expansion whose value could be an option.

    `x=-v; printf $x 'a[$(echo $1 >&2)]' y` splits `$x` into `-v` at runtime,
    so a literal-`-v` check on the split words misses it. Counts and lengths
    (`${#1}`, `$#`) are numbers and cannot be options.
    """
    pending = [node]
    while pending:
        child = pending.pop()
        if child.type in {"simple_expansion", "expansion"}:
            if not _inert_expansion(child):
                return True
            names = [
                c for c in child.named_children if c.type.endswith("variable_name")
            ]
            if names and names[0].type == "variable_name":
                text = (names[0].text or b"").decode()
                if not text.isdigit() and text not in _POSITIONAL_NAMES:
                    return True  # its value could be `-v`
            continue
        pending.extend(child.named_children)
    return False


def _inert_command(node: "Node") -> bool:
    words = _split_words(node)
    if words is None:
        return False
    while words:
        name = words[0]
        if "$" in name or "`" in name:
            return False  # a computed name may be any builtin
        if name != "[" and _GLOB_OR_BRACE.search(name):
            return False  # `{eval,}` and `ev*` expand to a builtin at runtime
        if name in {"command", "builtin", "exec", "time"}:
            # `time` is a reserved word that tree-sitter reads as a command: it
            # times a builtin in the current shell (`time eval 'echo $1'`).
            words = words[1:]
            while words and words[0].startswith("-"):
                words = words[2:] if words[0] == "-a" else words[1:]
            continue
        if name not in _BUILTINS:
            return True
        if name not in _SAFE_BUILTINS:
            return False
        # `printf -v NAME` and `test -v NAME` evaluate subscripts of NAME.
        if name in _OPTION_BUILTINS and any(
            _expands_to_option_word(arg)
            for arg in node.children_by_field_name("argument")
        ):
            return False
        if name in _OPTION_BUILTINS and any(
            _GLOB_OR_BRACE.search(w) for w in words[1:]
        ):
            return False  # `printf {-v,} 'a[$(...)]'` expands to `-v`
        flags = {"-v"} if name == "printf" else {"-v", "-R"}
        return not any(w.startswith("-v") or w in flags for w in words[1:])
    return True


def _script_is_inert(script: str) -> bool:
    root = _parse_bash(script.encode())
    if root.has_error:
        return False
    pending = [root]
    while pending:
        node = pending.pop()
        if node.is_named and node.type not in _SAFE_NODES:
            return False
        if node.type in {"simple_expansion", "expansion"}:
            if not _inert_expansion(node):
                return False
            continue
        if node.type == "test_command" and node.children[0].type != "[":
            return False  # `[[ ]]` evaluates arithmetic operands
        if node.type == "test_command" and any(
            _expands_to_option_word(child) for child in node.named_children
        ):
            return False  # `[ $x ]` becomes `[ -v NAME ]` when x=-v
        if node.type == "test_operator" and node.text in {b"-v", b"-R"}:
            return False  # `[ -v 'a[$(...)]' ]` evaluates the subscript
        if node.type == "for_statement" and (
            node.child_by_field_name("value") is None
            or any(child.type == "select" for child in node.children)
        ):
            return False  # `for x; do` and `select` read "$@"
        if node.type in {"variable_assignment", "for_statement"}:
            # `a[$(...)]=1` evaluates the subscript; `OPTIND='a[$(...)]'` and
            # `for RANDOM in ...` evaluate the value as arithmetic.
            name = node.child_by_field_name(
                "name" if node.type == "variable_assignment" else "variable"
            )
            if name is None or name.type != "variable_name":
                return False
            if not _PLAIN_VARIABLE.match((name.text or b"").decode()):
                return False
        if node.type == "command" and not _inert_command(node):
            return False
        pending.extend(node.children)
    return True


# An option spelling with its script attached: `--command=SCRIPT`, `-cSCRIPT`.
_ATTACHED_OPTION = re.compile(r"-[A-Za-z]+|--[a-z-]+=")


def _without_scripts(words: list[str], scripts: list[str]) -> list[str]:
    """Drop one spelling of each script: it is read as code, not as an operand."""
    rest = list(words)
    for script in scripts:
        spellings = [word for word in rest if word == script] or [
            word
            for word in rest
            if script
            and word.endswith(script)
            and _ATTACHED_OPTION.fullmatch(word[: -len(script)])
        ]
        if spellings:
            rest.remove(spellings[0])
    return rest


def positional_secret_reason(
    name: str, args: list[str], scripts: list[str], stdin_code: bool | None
) -> str | None:
    """Refuse a shell that may read a secret operand as `$1`, `$@`, `argv`...

    ``args`` follow the shell name, ``scripts`` are its literal `-c` scripts and
    ``stdin_code`` says it reads its code from stdin. Every argument other than
    the scripts counts as an operand: a superset of the real positional
    parameters, so a misread option can only add refusals.
    """
    operands = _without_scripts(args, scripts)
    if not any(_expands_secret(word) for word in operands):
        return None
    if stdin_code or (scripts and name not in _CHECKED_SHELLS):
        # Code from stdin is not visible here, and fish/csh/zsh/ksh syntax is
        # not bash's.
        return _POSITIONAL_REASON
    if not all(_script_is_inert(script) for script in scripts):
        return _POSITIONAL_REASON
    return None


_ASSIGNMENT_WORD = re.compile(r"[A-Za-z_]\w*=")


def _takes_argv0(option: str) -> bool:
    """`exec -a`, `-ca`, `bwrap --argv0`: the next word becomes argv[0]."""
    if option == "--argv0":
        return True
    return (
        option.startswith("-") and not option.startswith("--") and option.endswith("a")
    )


# Wrappers that can hand one of their own words to the command they run: as
# argv[0] (`exec -a`), as an input (`find DIR -exec sh -c ... {}`, `xargs -a`,
# `parallel ::: X`, `watch`) or as a trailing argument (`su USER -c ... X`).
# bwrap does so only through `--argv0`. The options and operands of every other
# wrapper (`flock FILE`, `sudo -u USER`) stay with the wrapper.
ARGV_CARRIERS = frozenset({"exec", "find", "xargs", "parallel", "watch"})
ARGV_CARRIERS |= {"su", "runuser"}


def wrapper_secret_words(
    raw_words: list[str], words: list[str], shells: set[str]
) -> list[str]:
    """Secret words a wrapper may give the shell it runs, as argv[0] or operand.

    `exec -a "$API_KEY" bash -c 'echo $0'` sets the shell's argv[0], which is
    `$0` when no operand follows the script. Unwrapping drops that value, so
    return it to be checked as a trailing operand. `env`/`sudo` also drop
    `NAME=VALUE` assignments, which are environment variables, not positional
    parameters.
    """
    if not words or PurePosixPath(words[0]).name not in shells:
        return []
    cut = len(raw_words) - len(words)
    rewritten = raw_words[cut:] != words
    dropped = raw_words if rewritten else raw_words[:cut]
    if "--argv0" not in dropped and not any(
        PurePosixPath(word).name in ARGV_CARRIERS for word in dropped
    ):
        return []
    if rewritten:
        # `su -c SCRIPT USER` became `sh -c SCRIPT`: the script is still code.
        scripts = words[2:3] if words[1:2] == ["-c"] else []
        return [w for w in _without_scripts(raw_words, scripts) if _expands_secret(w)]
    # Clustered (`-ca`) and attached (`-a"$KEY"`) spellings hide the option from
    # an exact match, so keep every secret word except an `env`/`sudo`
    # `NAME=VALUE` assignment (an environment variable, not argv[0]).
    return [
        word
        for prev, word in zip([""] + dropped, dropped)
        if _expands_secret(word)
        and not (_ASSIGNMENT_WORD.match(word) and not _takes_argv0(prev))
    ]
