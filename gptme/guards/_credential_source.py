"""Shell code fed to ``source`` / ``.`` or to a shell by a here-string.

``source`` runs its input in the *current* shell, so what it reads is judged
under the enclosing shell, not a child's (gptme/gptme#6696).
"""

import re
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ._credential_words import _glued_descriptors, _split_words, split_node_text

if TYPE_CHECKING:
    from collections.abc import Callable

    from tree_sitter import Node


def source_operand_index(args: list[str]) -> int:
    """Index of the file operand of `source`/`.`, past `--` and bash 5.3's `-p PATH`."""
    i = 0
    while i < len(args):
        if args[i] == "--":
            return i + 1
        if args[i] == "-p":
            i += 2  # the next word is the search PATH, not the file
        elif args[i].startswith("-p"):
            i += 1  # `-p/tmp` glues the PATH to the option
        else:
            break
    return i


def herestring_reason(
    node: "Node", words: list[str], depth: int, shell: str = "bash"
) -> str | None:
    """Check shell code fed to a shell through a here-string (`bash <<< 'env'`).

    `source`/`.` runs the code in the enclosing `shell`, so that is the shell
    whose rules judge a here-string fed to it (`source /dev/stdin <<< env`).
    """
    from ._credential_output import (
        _SHELLS,
        _runs_stdin_as_code,
        _shell_options,
        _unwrap,
        credential_output_reason,
    )

    if not words:
        return None
    is_source = words[0] in {"source", "."}
    if not is_source and PurePosixPath(words[0]).name not in _SHELLS:
        return None
    if not is_source:
        shell = PurePosixPath(words[0]).name
    # Rebuild argv from the name and argument fields (node.text also carries
    # the redirect), then unwrap wrappers so `sudo bash -s <<< env` is read as
    # bash's own options rather than sudo's.
    raw: list[str] = []
    name = node.child_by_field_name("name")
    if name is not None:
        try:
            raw.extend(split_node_text(name))
        except ValueError:
            return _UNREADABLE_SOURCE_REASON
    glued = _glued_descriptors(node)
    for child in node.children_by_field_name("argument"):
        if (child.start_byte, child.end_byte) in glued:
            continue
        try:
            raw.extend(split_node_text(child))
        except ValueError:
            # A word the guard cannot decode may hide the here-string's reader
            # (`source /dev/stdin $'\cé' <<< printenv`), so fail closed.
            return _UNREADABLE_SOURCE_REASON
    unwrapped = _unwrap(raw)
    if is_source:
        if not unwrapped or unwrapped[0] != words[0]:
            return None
    elif not unwrapped or PurePosixPath(unwrapped[0]).name != shell:
        return None
    # A here-string is shell code only when stdin supplies the code. With `-c`
    # or a script operand it is ordinary stdin data, like a heredoc there.
    reads_stdin = (
        _runs_stdin_as_code(unwrapped)
        if is_source
        else _shell_options(shell, unwrapped[1:])[2]
    )
    if not reads_stdin:
        return None
    for child in node.named_children:
        if child.type != "herestring_redirect":
            continue
        for value in child.named_children:
            try:
                code = " ".join(split_node_text(value))
            except ValueError:
                code = (value.text or b"").decode()
            # `source` runs the text in the enclosing shell, so it is not one
            # level deeper: top-level text keeps the zsh `typeset NAME` rule.
            # The text is strictly shorter than the command, so this ends.
            inner_depth = depth if is_source else depth + 1
            if reason := credential_output_reason(code, inner_depth, shell=shell):
                return reason
    return None


def source_procsub_reason(
    node: "Node", words: list[str], depth: int, shell: str
) -> str | None:
    """Judge static text a process substitution feeds to `source`.

    `source <(echo printenv)` runs what the substitution prints in the current
    shell. Only literal `echo`/`printf` output can be read statically; other
    producers (`source <(direnv hook bash)`) are data this guard cannot see,
    like `source ./file`, and stay allowed.
    """
    from ._credential_output import _unwrap, credential_output_reason

    if not words or words[0] not in {"source", "."}:
        return None
    try:
        substitution = _source_operand_substitution(node, _unwrap)
    except _UnreadableOperandError:
        # `source <(echo printenv) $'\cé'`: a word the guard cannot decode may
        # be the operand (or shift it), so the code `source` reads is unknown.
        return _UNREADABLE_SOURCE_REASON
    if substitution is None:
        return None
    commands: list[Node] = []
    stack = list(substitution.named_children)
    while stack:
        inner = stack.pop()
        stack.extend(inner.named_children)
        if inner.type == "command":
            commands.append(inner)
    commands.sort(key=lambda command: command.start_byte)
    # Every producer's output joins into the one script `source` reads, so
    # judge that whole text: `printf pri; printf ntenv` prints `printenv`.
    # With only literal producers the whole script is also the only reading;
    # judging fragments alone refuses `printf 'export '; printf 'A=1\\n'`.
    combined: list[str] = []
    # Top-level text may run under bash or zsh, which print `echo` differently.
    # `bash_combined` is the bash reading when it differs from `combined`.
    bash_combined: list[str] = []
    bash_differs = False
    readable = True
    fragments: list[str] = []
    for inner in commands:
        # Unwrap the producer as the outer command is: `command echo x`,
        # `builtin printf x` and `exec echo x` print the same as `echo x`.
        # Decode `$'...'` words as bash does: `echo $'printenv'` prints
        # `printenv`. A word that cannot be decoded may be any text.
        producer_words = _split_words(inner, ansi_c=True)
        if producer_words is None:
            return _UNREADABLE_SOURCE_REASON
        inner_words = _unwrap(producer_words)
        if not inner_words:
            readable = False
            continue
        if not _reaches_source_stdout(inner, substitution):
            # Piped or redirected output may never reach `source`, so the
            # joined text is not the script: `printf '#' | echo printenv`
            # sources only `printenv`. Judge each fragment as well.
            readable = False
        producer = PurePosixPath(inner_words[0]).name
        if producer not in {"echo", "printf"}:
            readable = False
            continue
        printed = inner_words[1:]
        if producer == "echo":
            # zsh's echo decodes escapes without `-e`. Top-level text may run
            # under a zsh login shell (`_command_reason` assumes so for
            # `typeset`), so read it that way too.
            output, stopped = _echo_output(
                printed, default_escapes=shell == "zsh" or depth == 0
            )
            if not stopped and not _echo_no_newline(printed):
                output += "\n"
            combined.append(output)
            fragments.append(output)
            if depth == 0 and shell != "zsh":
                # bash's echo prints `\c` literally, so `echo '#\c'` is a
                # comment line under zsh but not under bash.
                bash_output, bash_stopped = _echo_output(printed, default_escapes=False)
                if not bash_stopped and not _echo_no_newline(printed):
                    bash_output += "\n"
                bash_combined.append(bash_output)
                if bash_output != output:
                    bash_differs = True
                    fragments.append(bash_output)
            else:
                bash_combined.append(output)
            continue
        try:
            rendered = _printf_string_output(printed) if printed else None
        except _OutputTooLargeError:
            # Rendering it would cost more than the guard will read.
            return (
                "Credential output blocked: `source <(printf ...)` output is "
                "too large to read statically, so its code cannot be judged"
            )
        except _UnrenderableOutputError:
            # `printf '%c' p; echo rintenv` prints `printenv`: a producer whose
            # output the guard cannot render breaks the join, so refuse it.
            return (
                "Credential output blocked: `source <(printf ...)` prints text "
                "the guard cannot read statically, so its code cannot be judged"
            )
        if rendered is not None:
            combined.append(rendered)
            bash_combined.append(rendered)
            fragments.append(rendered)
            continue
        # Keep conservative readings for printf formats we cannot render.
        # Bash decodes the format's escapes before printing, so decode
        # them here too, and check the literal text around conversions.
        readable = False
        bash_combined.append("")
        joined = " ".join(printed)
        decoded, _ = _decode_escapes(
            joined, octal_after_zero=False, stop_at_c=False, in_format=True
        )
        fragments += [joined, *printed, decoded]
        literals = _PRINTF_CONVERSION.sub(" ", decoded)
        if literals != decoded:
            fragments.append(literals)
    whole = "".join(combined)
    readings = [whole] if readable else [whole, *fragments]
    if bash_differs:
        readings.append("".join(bash_combined))
    for code in readings:
        if code and (reason := credential_output_reason(code, depth, shell=shell)):
            return reason
    return None


def _reaches_source_stdout(command: "Node", substitution: "Node") -> bool:
    """True when `command`'s stdout is unconditionally part of the substitution's output.

    Only plain statements qualify. A pipeline stage, a redirected statement
    or an `&&`/`||` list operand may be diverted or never run
    (`echo -n printenv || echo -n ' PATH'` prints only `printenv`).
    """
    return command.parent == substitution


def _source_operand_substitution(
    node: "Node", unwrap: "Callable[[list[str]], list[str]]"
) -> "Node | None":
    """The `<(...)` node `source` reads, or None when its operand is anything else.

    Locates the operand in the *unwrapped, unquoted* argv, so `command source
    <(...)` and `source '--' <(...)` find the same operand `source` does.
    """
    tokens: list[str] = []
    substitutions: list[Node] = []
    name = node.child_by_field_name("name")
    glued = _glued_descriptors(node)
    nodes = ([name] if name is not None else []) + [
        c
        for c in node.children_by_field_name("argument")
        if (c.start_byte, c.end_byte) not in glued
    ]
    # Nodes with no gap between them are one shell word (`''<(echo x)` parses
    # as two): a `<(...)` anywhere in such a word makes it the substitution's
    # /dev/fd path, so fail closed on it.
    groups: list[list[Node]] = []
    for child in nodes:
        if groups and groups[-1][-1].end_byte == child.start_byte:
            groups[-1].append(child)
        else:
            groups.append([child])
    for group in groups:
        glued_subs = [
            part
            for child in group
            for part in (
                [child] if child.type == "process_substitution" else child.children
            )
            if part.type == "process_substitution"
        ]
        input_subs = [part for part in glued_subs if part.children[0].type == "<("]
        if input_subs:
            substitutions.append(input_subs[0])
            tokens.append(_PROCSUB)
            continue
        if glued_subs:
            tokens.append("")  # `>(...)` is no readable file
            continue
        for child in group:
            try:
                tokens.extend(split_node_text(child))
            except ValueError as exc:
                # Failing open here skipped the substitution entirely:
                # `source <(echo printenv) $'\cé'` was allowed because the
                # extra argument could not be decoded.
                raise _UnreadableOperandError from exc
    unwrapped = unwrap(tokens)
    if not unwrapped or unwrapped != tokens[len(tokens) - len(unwrapped) :]:
        return None
    index = source_operand_index(unwrapped[1:]) + 1
    if index >= len(unwrapped) or unwrapped[index] != _PROCSUB:
        return None
    before = tokens[: len(tokens) - len(unwrapped) + index]
    return substitutions[before.count(_PROCSUB)]


_PROCSUB = "\0procsub"


def _echo_no_newline(words: list[str]) -> bool:
    """True when `echo`'s leading flags include `-n`."""
    for word in words:
        if not re.fullmatch(r"-[neE]+", word):
            break
        if "n" in word:
            return True
    return False


#: Largest rendered producer output the guard reads statically. A repeated
#: printf format with many empty arguments would otherwise build gigabytes.
_PRINTF_OUTPUT_LIMIT = 64 * 1024

#: A printf conversion spec: flags, width, precision and the conversion.
_PRINTF_SPEC = re.compile(r"%([-+ #0]*)([0-9]*)(?:\.([0-9]+))?([sbcdiouxXeEfgGq%])")
#: A `%q` value bash prints back unchanged (no quoting needed).
_PLAIN_QUOTED = re.compile(r"[\w./:=@+-]+")

_UNREADABLE_SOURCE_REASON = (
    "Credential output blocked: the code `source` reads cannot be read "
    "statically, so it cannot be judged"
)


class _UnreadableOperandError(Exception):
    """A `source` operand (or a word before it) could not be decoded."""


class _UnrenderableOutputError(Exception):
    """A literal echo/printf producer prints text the guard cannot render."""


_SIMPLE_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
}
# Only a printf *format* also drops the backslash of these (`printf '\\"x'`).
_FORMAT_ESCAPES = {'"': '"', "'": "'", "?": "?"}
_OCTAL_AFTER_ZERO = re.compile(r"0([0-7]{0,3})")
_OCTAL = re.compile(r"([0-7]{1,3})")
_HEX = re.compile(r"x([0-9A-Fa-f]{1,2})")
_UNICODE = re.compile(r"u([0-9A-Fa-f]{1,4})")
_UNICODE_LONG = re.compile(r"U([0-9A-Fa-f]{1,8})")
# A printf conversion spec, used to strip the parts bash renders from values.
_PRINTF_CONVERSION = re.compile(r"%[-+ #0']*[0-9*]*(?:\.[0-9*]+)?[A-Za-z%]")


class _OutputTooLargeError(Exception):
    """Rendered producer output is larger than the guard will read."""


def _decode_escapes(
    text: str,
    *,
    octal_after_zero: bool,
    stop_at_c: bool,
    plain_octal_too: bool = False,
    in_format: bool = False,
) -> tuple[str, bool]:
    """Decode the escapes bash decodes, returning the text and a ``\\c`` stop.

    ``echo -e`` and printf's ``%b`` need a leading zero on octal escapes;
    a printf *format* takes plain ``\\ddd``, and ``%b`` takes both, preferring
    ``\\0ddd`` (``plain_octal_too``). ``\\c`` only stops output for the echo-like
    forms.
    """
    out: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char != "\\" or index + 1 >= len(text):
            out.append(char)
            index += 1
            continue
        code = text[index + 1]
        if stop_at_c and code == "c":
            return "".join(out), True
        simple = _SIMPLE_ESCAPES.get(code) or (
            _FORMAT_ESCAPES.get(code) if in_format else None
        )
        if simple is not None:
            out.append(simple)
            index += 2
            continue
        octals = [_OCTAL_AFTER_ZERO] if octal_after_zero else [_OCTAL]
        if octal_after_zero and plain_octal_too:
            octals.append(_OCTAL)  # `\0160` first, then plain `\160`
        for pattern, base in (
            *((octal, 8) for octal in octals),
            (_HEX, 16),
            (_UNICODE, 16),
            (_UNICODE_LONG, 16),
        ):
            match = pattern.match(text, index + 1)
            if match is None:
                continue
            point = int(match[1] or "0", base)
            if pattern in {_OCTAL, _OCTAL_AFTER_ZERO}:
                point &= 0xFF  # bash prints one byte: `\560` is `\160`
            if 0xD800 <= point <= 0xDFFF or point > 0x10FFFF:
                # Not a character: bash prints the escape literally, and a lone
                # surrogate would not encode when the guard reads it back.
                out.append(text[index : match.end()])
            else:
                out.append(chr(point))
            index = match.end()
            break
        else:
            # Bash prints an escape it does not know literally.
            out.append("\\" + code)
            index += 2
    # Bash drops NUL bytes it reads back as a script.
    return "".join(out).replace("\x00", ""), False


def _echo_output(
    words: list[str], *, default_escapes: bool = False
) -> tuple[str, bool]:
    """Render the text ``echo`` prints for literal arguments, and whether ``\\c`` stopped it.

    A ``\\c`` also drops the trailing newline, so the next producer's output
    joins straight onto this one.

    Bash decodes escapes only under ``-e`` (``-E`` turns them off again), so
    ``echo -e 'export FOO=1\\n' printenv`` prints two lines and runs
    ``printenv``; joining the arguments as written hides that second line.
    """
    escapes = default_escapes
    index = 0
    while index < len(words) and re.fullmatch(r"-[neE]+", words[index]):
        for flag in words[index][1:]:
            escapes = flag == "e" if flag in {"e", "E"} else escapes
        index += 1
    printed = words[index:]
    if not escapes:
        return " ".join(printed), False
    decoded: list[str] = []
    stopped = False
    for word in printed:
        text, stopped = _decode_escapes(word, octal_after_zero=True, stop_at_c=True)
        decoded.append(text)
        if stopped:
            break
    return " ".join(decoded), stopped


def _pad_printf(text: str, flags: str, width: str) -> str:
    """Pad a rendered conversion to its field width, as bash does."""
    if not width:
        return text
    size = int(width)
    if size > _PRINTF_OUTPUT_LIMIT:
        # The padding alone would blow the output budget, so reject before
        # building it: a literal width like `%1000000000s` would otherwise
        # allocate that much memory before the size check could run.
        raise _OutputTooLargeError
    return text.ljust(size) if "-" in flags else text.rjust(size)


def _printf_string_output(words: list[str]) -> str | None:
    """Render literal printf formats and bash's escapes.

    Bash reads conversions from the *raw* format and decodes escapes only in
    the literal text between them, so ``printf '\\160rintenv'`` prints and runs
    ``printenv``, and ``\\045`` prints a literal ``%`` that is never a
    conversion: ``printf '\\045s;pri%s' ntenv ntenv`` prints ``%s;printenv``.
    ``%b`` decodes its argument the way ``echo -e`` does. A conversion the
    guard cannot render raises: an unreadable producer breaks the join with
    its neighbours, so it cannot be allowed. Never execute a producer to
    discover its output.
    """
    # printf's only options: `--` ends them, `-v VAR` stores instead of printing.
    if words and words[0] == "--":
        words = words[1:]
    if not words or words[0].startswith("-v"):
        return None
    raw_fmt, *values = words
    result: list[str] = []
    total = 0
    index = 0
    while True:
        # Scan conversions one at a time: a `\c` in a `%b` argument stops the
        # whole output, including the rest of the format and any repetition.
        position = 0
        while True:
            match = _PRINTF_SPEC.search(raw_fmt, position)
            if match is None:
                tail = raw_fmt[position:]
                if "%" in tail:
                    # A `%` bash may read as a conversion we do not model.
                    raise _UnrenderableOutputError
                literal, _ = _decode_escapes(
                    tail, octal_after_zero=False, stop_at_c=False, in_format=True
                )
                result.append(literal)
                total += len(literal)
                break
            if "%" in raw_fmt[position : match.start()]:
                raise _UnrenderableOutputError
            literal, _ = _decode_escapes(
                raw_fmt[position : match.start()],
                octal_after_zero=False,
                stop_at_c=False,
                in_format=True,
            )
            position = match.end()
            flags, width, precision, conv = match.groups()
            stopped = False
            if conv == "%":
                rendered = "%"
            else:
                value = values[index] if index < len(values) else ""
                index += 1
                if conv == "b":
                    if flags or width or precision is not None:
                        raise _UnrenderableOutputError
                    rendered, stopped = _decode_escapes(
                        value,
                        octal_after_zero=True,
                        plain_octal_too=True,
                        stop_at_c=True,
                    )
                elif conv == "s":
                    if precision is not None:
                        value = value[: int(precision)]
                    rendered = _pad_printf(value, flags, width)
                elif conv == "c":
                    rendered = _pad_printf(value[:1], flags, width)
                elif conv == "q":
                    if not _PLAIN_QUOTED.fullmatch(value):
                        raise _UnrenderableOutputError
                    rendered = _pad_printf(value, flags, width)
                elif conv in "xXeEfgG":
                    # Hex digits and float words (`%x` of 14 is `e`, `%f` of
                    # `inf` is `inf`) are letters: `printf 'print%xnv' 14`
                    # prints `printenv`. Numeric formatting is not modelled,
                    # so the output cannot be read; fail closed.
                    raise _UnrenderableOutputError
                else:
                    # `%d %i %o %u` print only digits and signs, so they can
                    # never extend a literal word into `printenv`; leave them
                    # to the conservative fragment readings.
                    return None
            result.append(literal + rendered)
            total += len(literal) + len(rendered)
            if total > _PRINTF_OUTPUT_LIMIT:
                raise _OutputTooLargeError
            if stopped:
                return "".join(result)
        if total > _PRINTF_OUTPUT_LIMIT:
            raise _OutputTooLargeError
        if index >= len(values) or index == 0:
            return "".join(result)
