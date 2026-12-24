"""Split a parsed command into argv words, as bash would read them.

Also holds the option tables of the exec runners the guard unwraps: tracers and
privilege setters that run their operand (gptme#5595). The strace and setpriv
tables were classified against the real binary (strace 6.8, util-linux 2.39
setpriv) by whether ``--OPT /bin/true`` consumed the word. An option missing
here makes the wrapper unresolvable, so the guard refuses the command (as for
every other runner); a newer release's option needs adding to the table.
"""

import re
import shlex
from collections.abc import Callable
from typing import TYPE_CHECKING

from ._credential_captured_stdin import _redirect_spans, hoisted_operands

if TYPE_CHECKING:
    from tree_sitter import Node

# `{fd}` before a redirect operator: bash allocates a descriptor for it, and
# tree-sitter reads it as an argument (`bash {fd}<&0`).
_FD_NAME = re.compile(rb"\{[A-Za-z_]\w*\}")


def _glued_descriptors(node: "Node") -> list[tuple[int, int]]:
    """Spans of descriptors that tree-sitter parsed as arguments.

    `bash 0< f` gives `bash` an argument `0`, which would look like a script
    (and `env 0< f` like a command). The shell runs `bash` with no argument.
    """
    numbers = [
        c
        for c in node.children
        if c.type == "number"
        or (c.type == "concatenation" and _FD_NAME.fullmatch(c.text or b""))
    ]
    if not numbers:
        return []
    root = node
    while root.parent is not None:
        root = root.parent
    source = root.text or b""
    return [
        (c.start_byte, c.end_byte)
        for c in numbers
        if source[c.end_byte - root.start_byte : c.end_byte - root.start_byte + 1]
        in {b"<", b">"}
    ]


def _hoisted_words(redirects: list["Node"]) -> list[str]:
    """Argv words tree-sitter folded into a hoisted redirect (`bash 2>&1 -c env`)."""
    text = b" ".join(c.text or b"" for c in hoisted_operands(redirects)).decode()
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _words(node: "Node") -> list[str]:
    """Read literal argv after leading assignment nodes, preserving quoted args."""
    return _split_words(node) or []


def _split_words(node: "Node") -> list[str] | None:
    """`_words`, but None when the text will not split (`$'a\\'b'`)."""
    # Slice from the name first: a redirect can precede it (`<<<env bash`).
    name = node.child_by_field_name("name")
    start = name.start_byte if name is not None else node.start_byte
    full = (node.text or b"")[start - node.start_byte :]
    removed = [
        span
        for span in _glued_descriptors(node) + _redirect_spans(node)
        if span[1] > start
    ]

    def split(edits: list[tuple[int, int, bytes]]) -> list[str] | None:
        text = full
        # Last first, so earlier offsets stay valid.
        for span_start, span_end, replacement in sorted(edits, reverse=True):
            text = text[: span_start - start] + replacement + text[span_end - start :]
        try:
            return shlex.split(text.decode())
        except ValueError:
            return None

    words = split([(s, e, b"") for s, e in removed])
    if words is not None:
        return words
    # shlex does not know `$'...'`, where `\\'` is a quote character rather
    # than a terminator. Spell each one out as the plain word bash makes of it.
    try:
        ansi_edits = ansi_c_edits(node, removed, start)
    except _UnsplittableWord:
        return None
    return split([(s, e, b"") for s, e in removed] + ansi_edits)


_ANSI_C_ESCAPES = {
    "a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "n": "\n",
    "r": "\r", "t": "\t", "v": "\v", "\\": "\\", "'": "'", '"': '"', "?": "?",
}  # fmt: skip
_ANSI_C_ESCAPE = re.compile(
    r"\\(?:x([0-9A-Fa-f]{1,2})|u([0-9A-Fa-f]{1,4})|U([0-9A-Fa-f]{1,8})|([0-7]{1,3})|c(\\\\|.)|(.))",
    re.DOTALL,
)


class _UnsplittableWord(ValueError):
    """A `$'..'` word whose bash decoding we refuse to emulate (fail closed)."""


def _decode_ansi_c(body: str) -> str:
    """The text bash makes of `$'body'`, e.g. `\\'` is a quote character.

    Bash keeps the result as a C string: it stops at the first NUL, whether
    that came from `\\x00`, `\\0`, `\\u0000` or `\\c@`.
    """

    def one(m: "re.Match[str]") -> str:
        hex_, u4, u8, octal, control, other = m.groups()
        if control is not None:
            if not control.isascii():
                # Bash masks only the first UTF-8 byte; `ord() & 0x1F` would mask
                # the whole code point and can fake a NUL. Refuse, don't emulate.
                raise _UnsplittableWord(m.group(0))
            return "\x7f" if control == "?" else chr(ord(control[0]) & 0x1F)
        if other is not None:
            return _ANSI_C_ESCAPES.get(other, m.group(0))
        try:
            if hex_:
                return chr(int(hex_, 16))
            if u4 or u8:
                return chr(int(u4 or u8, 16))
            return chr(int(octal, 8) & 0xFF)
        except (ValueError, OverflowError):
            return m.group(0)

    return _ANSI_C_ESCAPE.sub(one, body).split("\0", 1)[0]


def _ansi_c_nodes(node: "Node") -> list["Node"]:
    found, pending = [], list(node.children)
    while pending:
        child = pending.pop()
        if child.type == "ansi_c_string":
            found.append(child)
        else:
            pending.extend(child.children)
    return found


def ansi_c_edits(
    node: "Node", removed: list[tuple[int, int]], start: int
) -> list[tuple[int, int, bytes]]:
    """Edits that replace each `$'...'` in `node` with the word bash makes of it.

    Spans inside `removed` (redirects dropped from the argv) are left alone, and
    so is anything before `start` (the command name): `split` slices from there,
    so a `$'..'` in a leading assignment would get a negative offset.
    """
    edits = []
    for ansi in _ansi_c_nodes(node):
        if ansi.start_byte < start:
            continue
        if any(s <= ansi.start_byte and ansi.end_byte <= e for s, e in removed):
            continue
        body = (ansi.text or b"")[2:-1].decode(errors="replace")
        quoted = shlex.quote(_decode_ansi_c(body)).encode(errors="surrogatepass")
        edits.append((ansi.start_byte, ansi.end_byte, quoted))
    return edits


def _long_table(flags: str = "", values: str = "") -> tuple[frozenset[str], ...]:
    """(options that never take the next word, options that do)."""
    return (
        frozenset(f"--{name}" for name in f"help version {flags}".split()),
        frozenset(f"--{name}" for name in values.split()),
    )


# Short options that take the next word; every other letter is a flag.
RUNNER_VALUES: dict[str, set[str]] = {
    "strace": {
        *("-a", "-b", "-e", "-E", "-I", "-o", "-O", "-p", "-P", "-s", "-S"),
        *("-u", "-U", "-X"),
    },
    "setpriv": set(),
}
# `setpriv -d` prints its state and runs nothing.
RUNNER_NO_RUN: dict[str, set[str]] = {"setpriv": {"d"}}
# Optional values (`--quiet=all`, `--decode-fds=SET`) attach only: flags here.
RUNNER_LONG = {
    "strace": _long_table(
        "absolute-timestamps daemonize debug decode-fds failed-only follow-forks "
        "instruction-pointer kill-on-exit no-abbrev output-append-mode "
        "output-separately quiet relative-timestamps seccomp-bpf stack-trace "
        "strings-in-hex successful-only summary summary-only summary-wall-clock "
        "syscall-number syscall-times tips",
        "abbrev argv0 attach columns const-print-style decode-pids detach-on env "
        "fault inject interruptible kvm output raw read signal "
        "stack-trace-frame-limit status string-limit summary-columns "
        "summary-sort-by summary-syscall-overhead syscall-limit trace trace-fds "
        "trace-path user verbose write",
    ),
    "setpriv": _long_table(
        "dump nnp no-new-privs clear-groups keep-groups init-groups reset-env",
        "ambient-caps inh-caps bounding-set ruid euid rgid egid reuid regid "
        "groups securebits pdeathsig selinux-label apparmor-profile",
    ),
}


# bubblewrap: the number of words each option consumes after itself. `--args`
# is left out because it reads further options, and the command, from a file.
BWRAP_OPTION_WORDS = {
    f"--{name}": count
    for count, names in enumerate(
        (
            "help version unshare-all share-net unshare-user unshare-user-try "
            "unshare-ipc unshare-pid unshare-net unshare-uts unshare-cgroup "
            "unshare-cgroup-try disable-userns assert-userns-disabled clearenv "
            "new-session die-with-parent as-pid-1",
            "argv0 userns userns2 pidns uid gid hostname chdir unsetenv lock-file "
            "sync-fd remount-ro exec-label file-label proc dev tmpfs mqueue dir "
            "seccomp add-seccomp-fd block-fd userns-block-fd info-fd json-status-fd "
            "cap-add cap-drop perms size overlay-src tmp-overlay ro-overlay",
            "bind bind-try dev-bind dev-bind-try ro-bind ro-bind-try bind-fd "
            "ro-bind-fd file bind-data ro-bind-data symlink setenv chmod",
            "overlay",
        )
    )
    for name in names.split()
}


def strace_long_name(word: str) -> str | None:
    """The full name of strace's `--opt[=value]`, resolved as getopt_long does.

    `--en=x` and `--e=x` are `--env=x`; None for an unknown or ambiguous option.
    """
    name = word.partition("=")[0]
    known = RUNNER_LONG["strace"][0] | RUNNER_LONG["strace"][1]
    if name in known:
        return name
    matches = [option for option in known if option.startswith(name)]
    return matches[0] if len(matches) == 1 else None


def strace_env_value(word: str) -> str:
    """The `VAR=x` of strace's `-E VAR=x`, `-EVAR=x`, `-fEVAR=x`, `--env=VAR=x`."""
    word = word.lstrip("$")  # shlex leaves the `$` of `$'...'` quoting
    if attached := re.match(r"-[A-Za-z]*?E(.*)", word):
        word = attached.group(1).lstrip("$")
    elif word.startswith("--") and "=" in word and strace_long_name(word) == "--env":
        word = word.partition("=")[2].lstrip("$")
    return word


def strace_output_commands(
    words: list[str], command_index: Callable[[str, list[str]], int | None]
) -> list[str]:
    """Shell commands that strace's ``-o`` / ``--output`` would run (``|cmd``, ``!cmd``).

    strace hands such an output name to ``sh -c`` and pipes the trace into it.
    The caller's unwrapping drops the option, so it is read from the raw words,
    wherever strace sits behind other wrappers. A word named strace that is
    data can only add a check of the command it carries.
    """
    commands: list[str] = []
    for k, word in enumerate(words):
        if word.rsplit("/", 1)[-1] != "strace":
            continue
        args = words[k + 1 :]
        end = command_index("strace", args)
        if end is not None and end < 0:
            continue  # unresolvable options: the caller refuses them
        options = args if end is None else args[:end]
        for i, option in enumerate(options):
            following = options[i + 1] if i + 1 < len(options) else ""
            value = ""
            if option.startswith("--"):
                _, equals, attached = option.partition("=")
                if strace_long_name(option) == "--output":
                    value = attached if equals else following
            elif option.startswith("-"):
                for pos, letter in enumerate(option[1:], start=1):
                    if f"-{letter}" in RUNNER_VALUES["strace"]:
                        if letter == "o":
                            value = option[pos + 1 :] or following
                        break
            # shlex keeps the `$` of `$'|env'`; bash drops it before strace sees it.
            if value.startswith("$") and "\\" in value:
                commands.append("printenv")  # escapes can spell `|`; do not guess
            value = value.lstrip("$")
            if value[:1] in {"|", "!"}:
                commands.append(value[1:])
    return commands
