"""Shell tokenizing shared by the guard rules. Stdlib only.

Two entry points, and nothing is ever executed or expanded:

* :func:`split_commands` is the strict model: simple commands of :class:`Word`
  objects that keep their quoting structure. Syntax outside the model raises
  :class:`Unsupported`. Use it when a rule must refuse what it cannot verify.
* :func:`tokenize` is the one fallback for everything else: redirections,
  heredocs, command substitutions, subshells and background jobs. Use it when a
  rule needs to find the programs a command line runs. :func:`simple_commands`
  groups its result.

Neither is a full shell parser, and neither interprets nested program strings
(``bash -c``, ``eval``).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

FragmentKind = Literal["single", "double", "unquoted", "escaped"]

_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# Globs and brace lists that bash expands in unquoted text. ``{owner}`` alone is
# not a brace expansion, so braces only count with a comma or ``..`` inside.
_GLOB_RE = re.compile(r"[*?\[]|\{[^{}]*(?:,|\.\.)[^{}]*\}")


class Unsupported(ValueError):
    """Shell syntax outside the bounded tokenizer model."""


@dataclass(frozen=True)
class Fragment:
    kind: FragmentKind
    text: str
    # True for unquoted/double text holding an unescaped ``$`` (a parameter
    # reference the shell would expand). Single-quoted and escaped text never does.
    expands: bool = False


@dataclass(frozen=True)
class Word:
    fragments: tuple[Fragment, ...]

    @property
    def value(self) -> str:
        """Literal text with quotes and escapes removed (no expansion applied)."""
        return "".join(f.text for f in self.fragments)

    @property
    def expands(self) -> bool:
        """True if the shell would expand a parameter reference in this word."""
        return any(f.expands for f in self.fragments)

    @property
    def globs(self) -> bool:
        """True if unquoted text would be pathname- or brace-expanded."""
        unquoted = "".join(f.text for f in self.fragments if f.kind == "unquoted")
        return bool(_GLOB_RE.search(unquoted))

    @property
    def dynamic(self) -> bool:
        """True if the word's run-time value differs from its literal text."""
        # Bash also expands tildes after =/: in assignment-shaped arguments
        # such as gh api -f body=~. Conservatively refuse unquoted tildes
        # anywhere; single-quoted/escaped literals remain available.
        tilde = any("~" in f.text for f in self.fragments if f.kind == "unquoted")
        return self.expands or self.globs or tilde


Operator = Literal["|", "&&", "||", ";", "\n", ""]
_BINARY_OPS = frozenset({"|", "&&", "||"})


@dataclass(frozen=True)
class Pipeline:
    """Simple commands joined by ``|`` and the list operator that follows them."""

    stages: tuple[tuple[Word, ...], ...]
    separator: Operator
    has_redirections: bool = False
    # One tuple of literal, quoted heredoc bodies per stage.
    heredoc_bodies: tuple[tuple[str, ...], ...] = ()
    # One tuple of redirection target words per stage.
    redirect_targets: tuple[tuple[Word, ...], ...] = ()
    # Start and end offset in the command text, without separators or comments.
    span: tuple[int, int] = (0, 0)


def split_commands(command: str) -> list[tuple[Word, ...]]:
    """Split *command* into simple commands of words.

    Raises :class:`Unsupported` for syntax outside the model. Empty commands
    (for example from ``;;`` or a trailing separator) are dropped.
    """
    return [words for words, _ in _Scanner(command).run()]


def split_pipelines(
    command: str, *, redirects: bool = False, heredocs: bool = False
) -> list[Pipeline]:
    """Split *command* into pipelines, keeping the list operators between them.

    ``redirects=True`` accepts plain file-descriptor redirections; they are
    consumed and not reported as words. ``heredocs=True`` additionally accepts
    quoted-delimiter heredocs.
    """
    if heredocs and not redirects:
        raise ValueError("heredocs=True requires redirects=True")
    pipelines: list[Pipeline] = []
    stages: list[tuple[Word, ...]] = []
    bodies: list[tuple[str, ...]] = []
    targets: list[tuple[Word, ...]] = []
    scanner = _Scanner(command, redirects=redirects, heredocs=heredocs)
    has_redirections = False
    for index, (words, op) in enumerate(scanner.run()):
        stages.append(words)
        bodies.append(
            tuple(doc.body for doc in scanner.command_heredocs.get(index, ()))
        )
        targets.append(tuple(scanner.command_redirect_targets.get(index, ())))
        has_redirections |= index in scanner.redirected_commands
        if op != "|":
            pipelines.append(
                Pipeline(
                    tuple(stages),
                    op,
                    has_redirections,
                    tuple(bodies),
                    tuple(targets),
                    (
                        scanner.spans[index + 1 - len(stages)][0],
                        scanner.spans[index][1],
                    ),
                )
            )
            stages = []
            bodies = []
            targets = []
            has_redirections = False
    return pipelines


@dataclass
class _Heredoc:
    delimiter: str
    strip_tabs: bool
    body: str = ""


# Characters that end an unquoted heredoc delimiter word.
_DELIMITER_STOP = frozenset(" \t\n;&|<>()")


class _Scanner:
    def __init__(
        self, text: str, *, redirects: bool = False, heredocs: bool = False
    ) -> None:
        self.text = text
        self.pos = 0
        self.redirects = redirects
        self.heredocs = heredocs
        self.current_heredocs: list[_Heredoc] = []
        self.pending_heredocs: list[_Heredoc] = []
        self.command_heredocs: dict[int, list[_Heredoc]] = {}
        self.current_redirect_targets: list[Word] = []
        self.command_redirect_targets: dict[int, list[Word]] = {}
        self.commands: list[tuple[tuple[Word, ...], Operator]] = []
        self.words: list[Word] = []
        self.frags: list[Fragment] | None = None  # word in progress, if any
        self.redirect_target = False  # next word is a redirection target
        self.redirected_commands: set[int] = set()
        self.spans: list[tuple[int, int]] = []  # one per entry in ``commands``
        self.start: int | None = None  # where the command in progress starts
        self.end = 0  # where its last finished word ends

    def run(self) -> list[tuple[tuple[Word, ...], Operator]]:
        text = self.text
        while self.pos < len(text):
            char = text[self.pos]
            nxt = text[self.pos + 1] if self.pos + 1 < len(text) else ""
            if char in " \t":
                self._end_word()
                self.pos += 1
            elif char == "\n" or char == ";":
                self._end_command("\n" if char == "\n" else ";")
                self.pos += 1
                if char == "\n" and self.pending_heredocs:
                    self._read_heredoc_bodies()
            elif char == "|":
                if nxt == "&":
                    raise Unsupported("|& pipelines are not supported")
                self._end_command("||" if nxt == "|" else "|")
                self.pos += 2 if nxt == "|" else 1
            elif char == "&":
                if self.redirects and nxt == ">" and self.frags is None:
                    self._redirect(self.pos + 1, fd_prefix=True)
                    continue
                if nxt != "&":
                    raise Unsupported("background jobs are not supported")
                self._end_command("&&")
                self.pos += 2
            elif char == "#" and self.frags is None:
                end = text.find("\n", self.pos)
                self.pos = len(text) if end == -1 else end
            elif char in "<>" and self.redirects and self._fd_prefix_ok():
                self.frags = None  # drop a leading fd number such as ``2``
                self._redirect(self.pos, fd_prefix=False)
            elif char in "()<>":
                raise Unsupported(
                    "grouping, subshells and redirections are not supported"
                )
            elif char == "'":
                self._single_quoted()
            elif char == '"':
                self._double_quoted()
            elif char == "\\":
                self._escaped()
            elif char == "$":
                self._dollar()
            elif char == "`":
                raise Unsupported("command substitution is not supported")
            else:
                self._add("unquoted", char)
                self.pos += 1
        self._end_command("")
        if self.pending_heredocs:
            raise Unsupported("heredoc without a body")
        return self.commands

    def _fd_prefix_ok(self) -> bool:
        if self.frags is None:
            return True
        return all(f.kind == "unquoted" and f.text.isdigit() for f in self.frags)

    def _redirect(self, start: int, *, fd_prefix: bool) -> None:
        if self.redirect_target:
            raise Unsupported("redirection without a target")
        self._mark_start()
        text = self.text
        op = text[start]
        j = start + 1
        nxt = text[j] if j < len(text) else ""
        if op == "<" and nxt == "<":
            if not self.heredocs or text[j + 1 : j + 2] == "<":
                raise Unsupported("heredocs and here-strings are not supported")
            self._heredoc(j + 1)
            self.redirected_commands.add(len(self.commands))
            return
        if nxt == "(" or (op == "<" and nxt == ">"):
            raise Unsupported("process substitution and <> are not supported")
        if op == ">" and nxt == "|" and fd_prefix:
            raise Unsupported("unsupported redirection form")  # bash rejects &>|
        if op == ">" and nxt in ">|":
            j += 1  # ``>>`` appends; ``>|`` writes even under noclobber
        elif nxt == "&" and not fd_prefix:
            j += 1  # ``N>&M`` / ``N<&M`` duplication; target is the next word
        if j < len(text) and text[j] in "<>&(|":
            raise Unsupported("unsupported redirection form")
        self.redirected_commands.add(len(self.commands))
        self.redirect_target = True
        self.pos = j

    def _heredoc(self, start: int) -> None:
        text = self.text
        j = start
        strip_tabs = j < len(text) and text[j] == "-"
        if strip_tabs:
            j += 1
        while j < len(text) and text[j] in " \t":
            j += 1
        parts: list[str] = []
        quoted = False
        while j < len(text) and text[j] not in _DELIMITER_STOP:
            char = text[j]
            if char in "'\"":
                close = text.find(char, j + 1)
                if close == -1:
                    raise Unsupported("unbalanced quote in heredoc delimiter")
                inner = text[j + 1 : close]
                if char == '"' and any(c in inner for c in "$`\\"):
                    raise Unsupported("unsupported heredoc delimiter")
                parts.append(inner)
                quoted = True
                j = close + 1
            elif char == "\\":
                if j + 1 >= len(text) or text[j + 1] == "\n":
                    raise Unsupported("unsupported heredoc delimiter")
                parts.append(text[j + 1])
                quoted = True
                j += 2
            elif char in "$`":
                raise Unsupported("unsupported heredoc delimiter")
            else:
                parts.append(char)
                j += 1
        delimiter = "".join(parts)
        if not quoted:
            raise Unsupported("unquoted heredoc bodies are expanded by the shell")
        if not delimiter:
            raise Unsupported("empty heredoc delimiter")
        doc = _Heredoc(delimiter, strip_tabs)
        self.current_heredocs.append(doc)
        self.pending_heredocs.append(doc)
        self.pos = j

    def _read_heredoc_bodies(self) -> None:
        text = self.text
        for doc in self.pending_heredocs:
            lines: list[str] = []
            while True:
                if self.pos >= len(text):
                    raise Unsupported("heredoc without its terminator")
                end = text.find("\n", self.pos)
                stop = len(text) if end == -1 else end
                line = text[self.pos : stop]
                self.pos = stop if end == -1 else stop + 1
                if doc.strip_tabs:
                    line = line.lstrip("\t")
                if line == doc.delimiter:
                    break
                lines.append(line)
            doc.body = "\n".join(lines)
        self.pending_heredocs = []

    def _mark_start(self) -> None:
        if self.start is None:
            self.start = self.pos

    def _add(self, kind: FragmentKind, text: str, expands: bool = False) -> None:
        self._mark_start()
        if self.frags is None:
            self.frags = []
        last = self.frags[-1] if self.frags else None
        if last is not None and text and last.kind == kind and last.expands == expands:
            self.frags[-1] = Fragment(kind, last.text + text, expands)
        else:
            self.frags.append(Fragment(kind, text, expands))

    def _end_word(self) -> None:
        if self.frags is not None:
            word = Word(tuple(self.frags))
            self.end = self.pos
            if self.redirect_target:
                self.redirect_target = False  # target consumed, not a command word
                self.current_redirect_targets.append(word)
            else:
                self.words.append(word)
            self.frags = None

    def _end_command(self, op: Operator) -> None:
        self._end_word()
        if self.redirect_target:
            raise Unsupported("redirection without a target")
        pending = self.commands[-1][1] if self.commands else None
        if self.current_heredocs:
            if not self.words:
                raise Unsupported("heredoc on a command without words")
            self.command_heredocs[len(self.commands)] = self.current_heredocs
            self.current_heredocs = []
        if self.current_redirect_targets:
            if self.words:
                self.command_redirect_targets[len(self.commands)] = (
                    self.current_redirect_targets
                )
            self.current_redirect_targets = []
        if self.words:
            self.commands.append((tuple(self.words), op))
            assert self.start is not None
            self.spans.append((self.start, self.end))
            self.words = []
        elif pending in _BINARY_OPS:
            # ``a |`` + newline continues the list; anything else lacks an operand.
            if op != "\n":
                raise Unsupported("operator without a command")
        elif op in _BINARY_OPS:
            raise Unsupported("operator without a command")
        self.start = None

    def _single_quoted(self) -> None:
        close = self.text.find("'", self.pos + 1)
        if close == -1:
            raise Unsupported("unbalanced single quote")
        self._add("single", self.text[self.pos + 1 : close])  # '' still makes a word
        self.pos = close + 1

    def _double_quoted(self) -> None:
        self._mark_start()
        if self.frags is None:
            self.frags = []
        text = self.text
        j = self.pos + 1
        while True:
            if j >= len(text):
                raise Unsupported("unbalanced double quote")
            char = text[j]
            if char == '"':
                break
            if char == "\\":
                if j + 1 >= len(text):
                    raise Unsupported("unbalanced double quote")
                nxt = text[j + 1]
                if nxt == "\n":
                    raise Unsupported("backslash-newline continuation is not supported")
                if nxt in '$`"\\':
                    self._add("escaped", nxt)
                else:
                    self._add("double", "\\" + nxt)
                    j += 2
                    continue
                j += 2
            elif char == "`":
                raise Unsupported("command substitution is not supported")
            elif char == "$":
                self._check_dollar_form(
                    text[j + 1] if j + 1 < len(text) else "", quoted=True
                )
                self._add("double", "$", expands=True)
                j += 1
            else:
                self._add("double", char)
                j += 1
        self.pos = j + 1

    def _escaped(self) -> None:
        if self.pos + 1 >= len(self.text):
            raise Unsupported("trailing backslash")
        nxt = self.text[self.pos + 1]
        if nxt == "\n":
            raise Unsupported("backslash-newline continuation is not supported")
        self._add("escaped", nxt)
        self.pos += 2

    def _dollar(self) -> None:
        nxt = self.text[self.pos + 1] if self.pos + 1 < len(self.text) else ""
        self._check_dollar_form(nxt, quoted=False)
        self._add("unquoted", "$", expands=True)
        self.pos += 1

    @staticmethod
    def _check_dollar_form(nxt: str, *, quoted: bool) -> None:
        # ``$(`` and ``${`` run or expand nested text. Outside double quotes,
        # ``$'`` and ``$"`` start ANSI-C and locale quoting, which are refused
        # too. Bare ``$NAME`` is kept and flagged as expanding.
        if nxt in "({":
            raise Unsupported(
                "command or ${...} parameter substitution is not supported"
            )
        if not quoted and nxt in "'\"":
            raise Unsupported("ANSI-C and locale quoting are not supported")


# --- Command wrappers -------------------------------------------------------

# Programs that run their remaining arguments as a command:
# name -> (options that take a separate argument, positionals before the command).
WRAPPERS: dict[str, tuple[frozenset[str], int]] = {
    "env": (frozenset({"-u", "--unset", "-C", "--chdir"}), 0),
    "sudo": (
        frozenset(
            {
                "-u",
                "-g",
                "-h",
                "-p",
                "-C",
                "-D",
                "-R",
                "-T",
                "-U",
                "--user",
                "--group",
                "--host",
                "--prompt",
                "--close-from",
                "--chdir",
                "--role",
                "--command-timeout",
                "--other-user",
            }
        ),
        0,
    ),
    "doas": (frozenset({"-u", "-C"}), 0),
    "timeout": (frozenset({"-s", "-k", "--signal", "--kill-after"}), 1),
    "nice": (frozenset({"-n", "--adjustment"}), 0),
    "ionice": (frozenset({"-c", "-n", "-p", "-P", "-u", "--class", "--classdata"}), 0),
    "setsid": (frozenset(), 0),
    "stdbuf": (frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}), 0),
    "time": (frozenset({"-f", "-o", "--format", "--output"}), 0),
    "watch": (frozenset({"-n", "--interval", "-q", "--equexit"}), 0),
    "xargs": (
        frozenset(
            {
                "-I",
                "-n",
                "-P",
                "-L",
                "-s",
                "-d",
                "-a",
                "-E",
                "--max-args",
                "--max-procs",
                "--max-lines",
                "--max-chars",
                "--delimiter",
                "--arg-file",
                "--eof",
            }
        ),
        0,
    ),
    "flock": (frozenset({"-w", "--timeout", "-E", "--conflict-exit-code"}), 1),
    "chronic": (frozenset(), 0),
    "unbuffer": (frozenset(), 0),
    "command": (frozenset(), 0),
    "exec": (frozenset({"-a"}), 0),
    "nohup": (frozenset(), 0),
    "builtin": (frozenset(), 0),
}
# Shell keywords that may precede a command in the same simple command.
_KEYWORDS = frozenset(
    {"if", "then", "elif", "else", "do", "while", "until", "coproc", "!", "{"}
)


def _cluster_ends_with_value_option(opt: str, with_arg: frozenset[str]) -> bool:
    """True for a short-option cluster (``-Eu``) whose last flag takes a value.

    A value option consumes the rest of its word; only when it ends the cluster
    is the value the next word.
    """
    if len(opt) < 3 or opt.startswith("--"):
        return False
    flags = opt[1:]
    cut = next((k for k, ch in enumerate(flags) if f"-{ch}" in with_arg), None)
    return cut is not None and cut == len(flags) - 1


def strip_wrappers(argv: Sequence[str]) -> list[str]:
    """Drop leading assignments, shell keywords and command-running wrappers."""
    args = list(argv)
    while args:
        word = args[0]
        head = os.path.basename(word)
        if _ASSIGNMENT_RE.match(word) or word in _KEYWORDS:
            args.pop(0)
            continue
        if head not in WRAPPERS:
            break
        with_arg, positionals = WRAPPERS[head]
        args.pop(0)
        while args and args[0].startswith("-") and args[0] != "-":
            opt = args.pop(0)
            if opt == "--":
                break
            if opt in with_arg and args:
                args.pop(0)
            elif _cluster_ends_with_value_option(opt, with_arg) and args:
                args.pop(0)
        if head == "env":
            while args and _ASSIGNMENT_RE.match(args[0]):
                args.pop(0)
        for _ in range(positionals):
            if args:
                args.pop(0)
    return args


# --- Lenient fallback ------------------------------------------------------


class Op(str):
    """A shell operator token, as opposed to a word with the same text (typed ``\\;``)."""


class Stdin(str):
    """What a redirection feeds the command it stands in: its text, or ``""`` for a file."""


_HEREDOC_RE = re.compile(r"""(['"]?)([^\s;&|()<>'"]+)\1""")
_OPERATORS = ("&&", "||", ";;", "|&", ";", "&", "|", "(", ")")
# Operators that do not end the pipeline a heredoc belongs to.
_PIPELINE_OPS = ("|", "|&", "(", ")")
_SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "fish"})


def _heredoc_header(command: str, i: int) -> tuple[str, bool, bool, int] | None:
    """Parse ``<<[-] DELIM`` at *i*: ``(delimiter, strip_tabs, quoted, end)``."""
    j = i + 2
    strip_tabs = command.startswith("-", j)
    j += strip_tabs
    while j < len(command) and command[j] in " \t":
        j += 1
    escaped = command.startswith("\\", j)
    j += escaped
    m = _HEREDOC_RE.match(command, j)
    if m is None:
        return None
    return m.group(2), strip_tabs, escaped or bool(m.group(1)), m.end()


def _heredoc_body(
    command: str, i: int, delimiter: str, strip_tabs: bool
) -> tuple[str, bool, int]:
    """Read a body starting at *i*: ``(body, terminated, end)``."""
    lines: list[str] = []
    n = len(command)
    while i < n:
        newline = command.find("\n", i)
        end = n if newline < 0 else newline
        line = command[i:end]
        i = end + 1
        if (line.lstrip("\t") if strip_tabs else line) == delimiter:
            return "\n".join(lines), True, i
        lines.append(line)
    return "\n".join(lines), False, i


def _substitution_end(command: str, start: int) -> int | None:
    """Index just past the command substitution starting at *start*.

    *start* is at a backtick or at the ``$`` of ``$(``. Returns None when it
    is not closed.
    """
    n = len(command)
    if command[start] == "`":
        j = start + 1
        while j < n:
            if command[j] == "\\":
                j += 2
            elif command[j] == "`":
                return j + 1
            else:
                j += 1
        return None
    depth, j = 0, start + 1
    heredocs: list[tuple[str, bool]] = []  # bodies start after this line
    while j < n:
        c = command[j]
        if c == "\\":
            j += 2
            continue
        if c == "\n" and heredocs:
            # Skip each body: a commit message's ")" must not end the
            # substitution early.
            j += 1
            for delimiter, strip_tabs in heredocs:
                j = _heredoc_body(command, j, delimiter, strip_tabs)[2]
            heredocs.clear()
            continue
        if command.startswith("<<", j) and not command.startswith("<<<", j):
            header = _heredoc_header(command, j)
            if header is None:
                # No delimiter follows: an arithmetic shift, e.g. `$((1 << (2)))`.
                j += 2
                continue
            heredocs.append(header[:2])
            j = header[3]
            continue
        if c == "'":
            close = command.find("'", j + 1)
            if close < 0:
                return None
            j = close + 1
            continue
        if c == '"':
            j += 1
            while j < n and command[j] != '"':
                j += 2 if command[j] == "\\" else 1
            if j >= n:
                return None
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return None


def _body_substitutions(body: str) -> list[str]:
    """Subshell tokens for the substitutions an unquoted heredoc body runs."""
    out: list[str] = []
    i, n = 0, len(body)
    while i < n:
        if body[i] == "\\":
            i += 2
        elif body[i] == "`" or body.startswith("$(", i):
            end = _substitution_end(body, i)
            if end is None:
                i += 1
                continue
            inner = tokenize(body[i + (1 if body[i] == "`" else 2) : end - 1])
            out += [Op("("), *(inner or []), Op(")")]
            i = end
        else:
            i += 1
    return out


def _feeds_shell(pipeline: list[str]) -> bool:
    """True if a command in this pipeline is a shell that may read stdin."""
    command: list[str] = []
    for token in [*pipeline, Op(";")]:
        if not isinstance(token, Op):
            command.append(token)
            continue
        args = strip_wrappers(command)
        if args and os.path.basename(args[0]) in _SHELLS:
            return True
        command = []
    return False


def tokenize(command: str, *, keep_stdin: bool = False) -> list[str] | None:
    """Split *command* into words and :class:`Op` tokens, roughly like a shell.

    Quotes and backslashes are removed, ``#`` comments dropped, newlines become
    ``;``, and redirections (with their targets) are left out of the words. A
    command substitution stays inside its word, and its own command is added as
    a subshell before the command containing it. A heredoc body is data, unless
    its pipeline runs a shell (then it is tokenized as commands), its unquoted
    text substitutes commands, or it is never terminated (fail closed).
    With *keep_stdin* the caller decides instead: a :class:`Stdin` stands where
    each heredoc, here-string or other input redirection was.
    Returns None for unbalanced quotes or substitutions.
    """
    tokens: list[str] = []
    word: list[str] = []
    in_word = False
    drop_next_word = False
    here_string = False  # the word to drop is what `<<<` feeds the command
    # (delimiter, strip_tabs, quoted, token index of the redirection),
    # waiting for the end of the header line
    pending: list[tuple[str, bool, bool, int]] = []
    # (body, quoted, terminated, token index) resolved once pipelines are known
    heredocs: list[tuple[str, bool, bool, int]] = []
    i, n = 0, len(command)
    cmd_start = 0  # where the current command's tokens begin
    pipe_start = 0  # where the current pipeline's tokens begin

    def substitute(start: int) -> int | None:
        """Queue the substitution at *start* as a subshell; return its end."""
        nonlocal cmd_start, pipe_start
        end = _substitution_end(command, start)
        if end is None:
            return None
        inner_start = start + 1 if command[start] == "`" else start + 2
        inner = tokenize(command[inner_start : end - 1], keep_stdin=keep_stdin)
        if inner is None:
            return None
        subshell = [Op("("), *inner, Op(")"), Op("&&")]
        # Before the whole pipeline: splicing in front of a later stage would
        # cut it in two, hiding the shell that a heredoc feeds.
        tokens[pipe_start:pipe_start] = subshell
        # Heredocs of this pipeline moved along with it.
        pending[:] = [
            (*item[:3], item[3] + len(subshell) if item[3] >= pipe_start else item[3])
            for item in pending
        ]
        heredocs[:] = [
            (*item[:3], item[3] + len(subshell) if item[3] >= pipe_start else item[3])
            for item in heredocs
        ]
        cmd_start += len(subshell)
        pipe_start += len(subshell)
        return end

    def end_word() -> None:
        nonlocal in_word, drop_next_word
        if in_word:
            if drop_next_word:
                drop_next_word = False
                if here_string and keep_stdin:
                    tokens.append(Stdin("".join(word)))
            else:
                tokens.append("".join(word))
        word.clear()
        in_word = False

    while i < n:
        c = command[i]
        if c == "\\" and i + 1 < n:
            if command[i + 1] != "\n":  # \<newline> continues the line
                word.append(command[i + 1])
                in_word = True
            i += 2
        elif c == "'":
            close = command.find("'", i + 1)
            if close < 0:
                return None
            word.append(command[i + 1 : close])
            in_word = True
            i = close + 1
        elif c == '"':
            j, buf = i + 1, []
            while j < n and command[j] != '"':
                if command[j] == "\\" and j + 1 < n and command[j + 1] in '"\\$`\n':
                    if command[j + 1] != "\n":
                        buf.append(command[j + 1])
                    j += 2
                elif command[j] == "`" or command.startswith("$(", j):
                    end = substitute(j)
                    if end is None:
                        return None
                    buf.append(command[j:end])
                    j = end
                else:
                    buf.append(command[j])
                    j += 1
            if j >= n:
                return None
            word.append("".join(buf))
            in_word = True
            i = j + 1
        elif c == "`" or command.startswith("$(", i):
            end = substitute(i)
            if end is None:
                return None
            word.append(command[i:end])
            in_word = True
            i = end
        elif c == "#" and not in_word:
            newline = command.find("\n", i)
            i = n if newline < 0 else newline
        elif c == "\n":
            end_word()
            # A trailing |, && or || continues onto the next line.
            last = tokens[-1] if tokens else None
            if not (isinstance(last, Op) and last in ("|", "|&", "&&", "||")):
                tokens.append(Op(";"))
            cmd_start = len(tokens)
            if not (isinstance(last, Op) and last in _PIPELINE_OPS):
                pipe_start = cmd_start
            i += 1
            for delimiter, strip_tabs, quoted, at in pending:
                body, terminated, i = _heredoc_body(command, i, delimiter, strip_tabs)
                heredocs.append((body, quoted, terminated, at))
            pending.clear()
        elif c in " \t":
            end_word()
            i += 1
        elif command.startswith("<<", i) and not command.startswith("<<<", i):
            end_word()
            header = _heredoc_header(command, i)
            if header is None:
                # No delimiter: an arithmetic shift such as `$((1 << (2)))`
                # (anywhere else bash rejects the line, so nothing runs).
                word.append("<<")
                in_word = True
                i += 2
                continue
            pending.append((*header[:3], len(tokens)))
            i = header[3]
        elif c in "<>" or command.startswith("&>", i):
            # A redirection: drop a pending fd number and the target word.
            fd = "".join(word) if in_word else ""
            to_stdin = c == "<" and (fd == "0" or not fd.isdigit())
            if fd.isdigit():
                word.clear()
                in_word = False
            end_word()
            here_string = to_stdin and command.startswith("<<<", i)
            i += 1
            while i < n and command[i] in "<>&|":
                i += 1
            # `<(cmd)` is a process substitution: its words are a command.
            drop_next_word = not command.startswith("(", i)
            if keep_stdin and to_stdin and drop_next_word and not here_string:
                tokens.append(Stdin())
        elif c in ";&|()":
            end_word()
            drop_next_word = False
            op = next(o for o in _OPERATORS if command.startswith(o, i))
            tokens.append(Op(op))
            cmd_start = len(tokens)
            if op not in _PIPELINE_OPS:
                pipe_start = cmd_start
            i += len(op)
        else:
            word.append(c)
            in_word = True
            i += 1
    end_word()

    # Last first, so earlier insertion indexes stay valid.
    for body, quoted, terminated, at in reversed(heredocs):
        start = end = at
        while start > 0:
            token = tokens[start - 1]
            if isinstance(token, Op) and token not in _PIPELINE_OPS:
                break
            start -= 1
        while end < len(tokens):
            token = tokens[end]
            if isinstance(token, Op) and token not in _PIPELINE_OPS:
                break
            end += 1
        extra: list[str] = []
        if not keep_stdin and (not terminated or _feeds_shell(tokens[start:end])):
            inner = tokenize(body)
            if inner is None:
                return None
            extra = [Op(";"), Op("("), *inner, Op(")")]
        elif not quoted and (substitutions := _body_substitutions(body)):
            extra = [Op(";"), *substitutions]
        tokens[end:end] = extra
        if keep_stdin:
            tokens.insert(at, Stdin(body))
    return tokens


def simple_commands(tokens: list[str]) -> list[list[str]]:
    """The argument lists of every simple command in *tokens*."""
    commands: list[list[str]] = []
    argv: list[str] = []
    for token in [*tokens, Op(";")]:
        if isinstance(token, Op):
            if argv:
                commands.append(argv)
                argv = []
        else:
            argv.append(token)
    return commands
