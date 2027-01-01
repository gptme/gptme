"""What a recursive ``rm`` would delete: the whole disk or somebody's home folder?"""

from __future__ import annotations

import os.path
import posixpath
import re
from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING

from ._shell_heredoc import _heredoc_delimiter, _starts_shell_comment

if TYPE_CHECKING:
    from collections.abc import Iterator

# `--rm` and `a.rm` are no commands; `/bin/rm` and `\rm` are.
_RM_RE = re.compile(r"(?<![\w.$-])rm(?=[ \t]|\\\n)", re.IGNORECASE)

# The same with quotes in it, `"rm"`: a quick look whether to read the command at all.
_MAYBE_RM_RE = re.compile(r"""(?<![\w.$-])r[\\'"]*m(?=[ \t'"]|\\\n)""", re.IGNORECASE)

_PIECE = r"""\\.|'[^']*'|"(?:[^"\\]|\\.)*"|[^\s;&|<>()'"\\]"""
_PIECE_RE = re.compile(_PIECE, re.DOTALL)
_NAME_RE = re.compile(rf"(?:{_PIECE})+", re.DOTALL)
# What stands before the name of a command. `{` only starts a group before a space.
_COMMAND_START = (
    r"(?:^|[\n;&|(]|\{(?=\s))[ \t]*"
    rf"(?:(?:\w+=(?:{_PIECE})*|sudo|env|time|then|do|else|!)[ \t]+)*"
)
_COMMAND_START_RE = re.compile(_COMMAND_START, re.DOTALL)
# Commands that run none of their arguments, so `rm` among them deletes nothing.
# Not `rg`: `rg --pre rm` runs `rm` on every file it searches.
_RUNS_NO_ARGUMENT = frozenset({"echo", "printf", "grep", "egrep", "fgrep"})
# `git` as the command itself, with its options: not `sudo -u git` or `find .git -exec`.
_GIT_RE = re.compile(
    rf"{_COMMAND_START}git[ \t]+"
    rf"(?:(?:-[Cc][ \t]+(?:{_PIECE})+|(?!-[Cc][ \t])-(?:{_PIECE})+)[ \t]+)*\Z",
    re.DOTALL,
)
# What matters for where a command ends and what in it is text, outside of quotes ...
_COMMAND_TOKEN_RE = re.compile(
    r"""\\.|\$\$|\$?'|"|[$<>]\(|<<<|<<-?|\$\{|[()`#\n[\]}]""", re.DOTALL
)
# ... and in double quotes or the body of a heredoc, where substitutions still run.
_TEXT_TOKEN_RE = re.compile(r"""\\.|\$\(|["`]""", re.DOTALL)
_ANSI_C_REST_RE = re.compile(r"(?:[^'\\]|\\.)*'", re.DOTALL)
_BACKTICKS_REST_RE = re.compile(r"((?:[^`\\]|\\.)*)`", re.DOTALL)
_MAX_NESTING = 20
# A redirect with its target, or a word. Everything else ends the command.
_WORD_RE = re.compile(
    rf"[ \t]*(?:(?P<redirect>(?:\d*|&)[<>]+[&|]?[ \t]*(?:{_PIECE})+)"
    rf"|(?P<word>(?!\#)(?:{_PIECE})+))",
    re.DOTALL,
)
# Not `${HOME:+word}`: that is the word, not the home folder. Nor `${HOME##*/}`, its name.
_HOME_VARIABLE_RE = re.compile(r"\$(?:HOME(?!\w)|\{HOME(?:(?::?[?=-]|%)[^}]*)?\})")
# `~` or `~name`, up to the first slash. With any other character it is an ordinary name.
_TILDE_RE = re.compile(r"~[\w.+-]*(?=/|\Z)")
# Home folders by where they are. As root, `~` is not where the users' files are.
# In lower case, as `_is_everything` compares them.
_ANY_HOME_RE = re.compile(r"/root|/(?:home|users)(?:/[^/]+)?")
# `*`, `.*`, `.[!.]*`: a last part that takes everything in the folder.
# Not `*~` or `.#*`, the backup and lock files of an editor.
_TAKES_ALL_RE = re.compile(r"[.?!^\[\]]*\*[.?!^\[\]*]*")
# `${x}` is no brace to expand, and neither is one in quotes.
_BRACE_TOKEN_RE = re.compile(
    r"""\$\{[^}]*\}|[{},]|(?:\\.|'[^']*'|"(?:[^"\\]|\\.)*"|[^{},\\'"$])+|.""",
    re.DOTALL,
)
# Far more than a real command needs. A crafted one must not take all time and memory:
# beyond this it is not read, and refused.
_MAX_EXPANDED_CHARS, _MAX_BRACES, _MAX_BRACE_WORD = 100_000, 20, 10_000


def _joined(starts: list[str], ends: list[str]) -> list[str]:
    words: list[str] = []
    chars = 0
    for a, b in product(starts, ends):
        words.append(a + b)
        chars += len(a) + len(b) + 1
        if chars > _MAX_EXPANDED_CHARS:
            raise OverflowError
    return words


def _expand_braces(word: str) -> list[str]:
    """The words that bash makes of one: `~/{tmp,}` is `~/tmp` and `~/`.

    Raises OverflowError if that is too much to read."""
    if "{" not in word:
        return [word]
    if len(word) > _MAX_BRACE_WORD:
        raise OverflowError
    tokens = _BRACE_TOKEN_RE.findall(word)
    if tokens.count("{") > _MAX_BRACES:
        raise OverflowError
    # For the word and each brace still open: its parts between commas, expanded.
    levels = [[[""]]]

    def close(end: str) -> None:
        parts = levels.pop()
        if end and len(parts) > 1:
            words = [w for part in parts for w in part]
        else:  # without a comma or an end, a brace is an ordinary character
            words = ["{"]
            for i, part in enumerate(parts):
                words = _joined(words, ["," + w for w in part] if i else part)
            words = _joined(words, [end])
        levels[-1][-1] = _joined(levels[-1][-1], words)

    for token in tokens:
        if token == "{":
            levels.append([[""]])
        elif token == "," and len(levels) > 1:
            levels[-1].append([""])
        elif token == "}" and len(levels) > 1:
            close(token)
        else:
            levels[-1][-1] = _joined(levels[-1][-1], [token])
    while len(levels) > 1:
        close("")
    return levels[0][0]


def _unquote(word: str) -> str:
    """The word without its quotes. What the quotes keep from being special is
    replaced by a NUL: `"~"` is a folder with an odd name, not the home folder."""

    def piece(match: re.Match[str]) -> str:
        text = match[0]
        if text == "\\\n":
            return ""  # a continued line
        if text[0] == '"':
            text = text.replace("\\\n", "")
            # `$HOME` is still the variable in here, `\$HOME` is not.
            text = re.sub(r"\\(.)", lambda m: m[1].replace("$", "\0"), text[1:-1])
            return re.sub(r"[~*?\[{]", "\0", text)
        if text[0] == "'":
            return re.sub(r"[~*?\[{$]", "\0", text[1:-1])
        if text[0] == "\\":
            return re.sub(r"[~*?\[{$]", "\0", text[1:])
        return text

    def home(match: re.Match[str]) -> str:
        return "$HOME/.." if match[0] == "${HOME%/*}" else "$HOME"

    # `${HOME}` in double quotes still means the home folder.
    return _PIECE_RE.sub(piece, _HOME_VARIABLE_RE.sub(home, word))


def _normal(path: str) -> str:
    """`normpath`, but `//home/sam` is `/home/sam` too: it keeps two slashes in front."""
    return re.sub(r"^//", "/", posixpath.normpath(path))


def _is_everything(target: str) -> bool:
    """Whether the target is `/`, a home folder, a folder above it, all that is in
    one of them, or a bare `*`."""
    home = _normal(os.path.expanduser("~").replace("\\", "/"))
    homes = [home]
    path = _HOME_VARIABLE_RE.sub(lambda _: home, target)
    if tilde := _TILDE_RE.match(path):
        # `~name` is somebody's home folder, whether this computer knows them or not.
        owner = os.path.expanduser(tilde[0]).replace("\\", "/")
        homes.append(_normal(owner))
        path = owner + path[tilde.end() :]
    path = path.rstrip("/") or path[:1]
    while _TAKES_ALL_RE.fullmatch(posixpath.basename(path)):
        if "/" not in path and not path.startswith("."):
            return True  # `*`, `?*` or `[!.]*`, right here
        path = posixpath.dirname(path).rstrip("/") or path[:1]
    if not path:
        return False  # an empty name deletes nothing
    # macOS and Windows find `/Users/sam` under `/users/sam` too.
    path = _normal(path).lower()
    if path == "/" or _ANY_HOME_RE.fullmatch(path):
        return True
    return any((home.lower() + "/").startswith(path + "/") for home in homes)


def _words(cmd: str, pos: int) -> Iterator[tuple[str, int]]:
    while match := _WORD_RE.match(cmd, pos):
        pos = match.end()
        if match["word"]:
            try:
                words = _expand_braces(match["word"])
            except OverflowError:
                words = ["/"]  # it may hide anything, so expect the worst
            for word in words:
                yield _unquote(word), pos


def _find_rms(
    words: str, code: str, *, allow_arguments: bool = True
) -> list[tuple[int, int]]:
    """Where `rm` stands in the command. `code` is `words` without what is in quotes.

    In quotes it counts only as the name of the command: `"rm" -r ~` deletes,
    `grep "rm" -r ~` does not. Without quotes it counts anywhere, as in
    `find -exec rm` or `xargs rm`, but not as an argument of a command that runs
    none of its arguments: `grep rm -r ~`."""
    # Keep every boundary, even when a redirect comes before the command's name.
    starts = list(_COMMAND_START_RE.finditer(code))
    names = [_NAME_RE.match(words, s.end()) for s in starts]
    found = []
    i = -1  # the last name before the `rm`
    read = -1  # the name that `harmless` is about
    harmless = range(0)  # where `rm` is an argument of a command that runs none
    for rm in _RM_RE.finditer(code):
        while i + 1 < len(starts) and starts[i + 1].end() <= rm.start():
            i += 1
        if i != read:
            read, name = i, names[i]
            harmless = range(0)
            if (
                allow_arguments
                and name
                and posixpath.basename(_unquote(name[0])) in _RUNS_NO_ARGUMENT
            ):
                end = starts[i + 1].start() if i + 1 < len(starts) else len(code)
                # not `echo)` in `case $x in a) ls;; echo) rm -rf ~`: no command
                paren = code.find(")", name.end(), end)
                harmless = range(name.end(), end if paren < 0 else paren)
        if rm.start() not in harmless:
            found.append(rm.span())
    found.extend(
        name.span()
        for name in names
        if name
        and re.search(r"[\\'\"]", name[0])
        and re.search(r"(?:^|/)rm\Z", _unquote(name[0]), re.IGNORECASE)
    )
    return sorted(found)


def _read_rm(cmd: str, code: str, start: int, end: int) -> tuple[str | None, int]:
    """The `rm` from `start` to `end`, read with its words: the command up to the target
    that makes it dangerous, None if there is none, and where its words end.

    Options count wherever they stand, as in GNU rm: also behind the target.
    """
    recursive = force = cached = options_ended = False
    target_end = None
    for word, word_end in _words(cmd, end):
        end = word_end
        if not options_ended and word.startswith("-") and word != "-":
            options_ended = word == "--"
            if word.startswith("--"):
                recursive |= len(word) > 2 and "--recursive".startswith(word.lower())
                force |= len(word) > 2 and "--force".startswith(word.lower())
                cached |= word == "--cached"
            else:
                recursive |= "r" in word.lower()
                force |= "f" in word.lower()
        elif target_end is None and _is_everything(word):
            target_end = end
    if target_end is None or not recursive:
        return None, end
    # `git rm` only takes files that git knows, and keeps changed ones without `-f`.
    # With `--cached` it deletes no file at all.
    if (cached or not force) and _GIT_RE.search(code[:start]):
        return None, end
    return cmd[start:target_end], end


@dataclass
class _Command:
    """A command, or one in a substitution: `source[start:end]`."""

    source: str
    start: int
    end: int = 0
    # Its output may be executed by the outer command, not just displayed.
    in_substitution: bool = False
    # Where others stand in it, and where it is text: quotes, comments, heredocs.
    substitutions: list[tuple[int, int]] = field(default_factory=list)
    texts: list[tuple[int, int]] = field(default_factory=list)

    def without(self, spans: list[tuple[int, int]]) -> str:
        """The command with NULs for the spans, as many as they had characters: part
        of a word that nobody can know before it runs."""
        parts = []
        pos = self.start
        for start, end in sorted(spans):
            start, end = max(start, pos), min(end, self.end)
            if start < end:
                parts += [self.source[pos:start], "\0" * (end - start)]
                pos = end
        return "".join(parts) + self.source[pos : self.end]


def _heredoc_end(
    cmd: str, pos: int, heredoc: tuple[str, bool, bool], in_substitution: bool
) -> int:
    """Where the body from `pos` ends, with the line that ends it."""
    delimiter, quoted, strip_tabs = heredoc
    while pos < len(cmd):
        line = ""
        while True:
            newline = cmd.find("\n", pos)
            end = len(cmd) if newline < 0 else newline
            line += cmd[pos:end]
            pos = end + 1
            backslashes = len(line) - len(line.rstrip("\\"))
            if quoted or backslashes % 2 == 0 or newline < 0:
                break
            line = line[:-1]
        if strip_tabs:
            line = line.lstrip("\t")
        if line == delimiter:
            return end
        # bash also takes `EOF)` for the end of both.
        if in_substitution and line.startswith(delimiter + ")"):
            return end - len(line) + len(delimiter)
    return len(cmd)


def _read_backticks(
    cmd: str, pos: int, commands: list[_Command], depth: int, escapes: str
) -> int:
    """Read what is in the backticks from `pos` on, and return where they end."""
    match = _BACKTICKS_REST_RE.match(cmd, pos)
    if not match:
        return pos  # never closed: an ordinary character
    body = re.sub(rf"\\([{escapes}])", r"\1", match[1])
    _read_command(body, 0, "", commands, depth + 1)
    return match.end()


def _read_text(
    cmd: str,
    pos: int,
    closer: str,
    commands: list[_Command],
    depth: int,
    substitutions: list[tuple[int, int]],
) -> int | None:
    """Read double quotes or a heredoc, and add where the substitutions in it stand.
    Returns where the text ends, None if it is never closed."""
    while match := _TEXT_TOKEN_RE.search(cmd, pos):
        start, pos = match.span()
        if match[0] == closer:
            return pos
        if match[0] == "$(":
            pos = _read_command(cmd, pos, ")", commands, depth + 1)
        elif match[0] == "`":
            pos = _read_backticks(cmd, pos, commands, depth, r"\\`$" + closer)
        if pos > match.end():
            substitutions.append((start, pos))
    return None


def _read_command(
    cmd: str, pos: int, closer: str, commands: list[_Command], depth: int = 0
) -> int:
    """Add the command from `pos` up to `closer`, and each one in a substitution in it,
    to `commands`. Returns where it ends.

    Each substitution is read as bash does, with quotes and heredocs of its own:
    `"$(echo "x")"` is one string, not two. What is never closed is not taken for text.
    Raises OverflowError if they are nested too deep to read."""
    if depth > _MAX_NESTING:
        raise OverflowError
    command = _Command(cmd, pos, len(cmd), in_substitution=depth > 0)
    commands.append(command)
    groups: list[bool] = []  # the open `(`, and whether each is arithmetic: `((`
    bracket = ""  # what closes the last one on this line: `]` or `}`
    heredocs: list[tuple[str, bool, bool]] = []
    while match := _COMMAND_TOKEN_RE.search(cmd, pos):
        token, (start, pos) = match[0], match.span()
        if token in ("'", "$'"):
            if token == "'":
                pos = cmd.find("'", pos) + 1 or pos
            elif ansi_c := _ANSI_C_REST_RE.match(cmd, pos):
                pos = ansi_c.end()
            if pos > match.end():
                command.texts.append((start, pos))
        elif token == '"':
            text_end = _read_text(
                cmd, pos, token, commands, depth, command.substitutions
            )
            if text_end is None:
                break
            pos = text_end
            command.texts.append((start, pos))
        elif token in ("$(", "<(", ">("):
            pos = _read_command(cmd, pos, ")", commands, depth + 1)
            command.substitutions.append((start, pos))
        elif token == "`":
            pos = _read_backticks(cmd, pos, commands, depth, r"\\`$")
            if pos > match.end():
                command.substitutions.append((start, pos))
        elif token == "(":
            is_first = start == command.start and bool(closer)
            groups.append(is_first or cmd[pos : pos + 1] == "(")
        elif token == ")":
            if groups:
                groups.pop()
            elif closer:
                command.end = start
                return pos
        elif token == "#":
            if (
                start == command.start
                or cmd[start - 1] == "("
                or _starts_shell_comment(cmd, start)
            ):
                newline = cmd.find("\n", pos)
                pos = len(cmd) if newline < 0 else newline
                command.texts.append((start, pos))
        elif token in ("[", "${"):
            bracket = "]" if token == "[" else "}"
        elif token == bracket:
            bracket = ""
        elif token in ("<<", "<<-"):
            while cmd[pos : pos + 1] in (" ", "\t"):
                pos += 1
            # `$((1 << 2))` and `a[1<<2]=x` are no heredocs.
            in_brackets = bool(bracket) or any(groups)
            if not in_brackets and (word := _heredoc_delimiter(cmd, pos)):
                delimiter, pos, quoted = word
                heredocs.append((delimiter, quoted, token == "<<-"))
        elif token == "\n":
            for heredoc in heredocs:
                end = _heredoc_end(cmd, pos, heredoc, bool(closer))
                command.texts.append((pos, end))
                if not heredoc[1]:
                    _read_text(cmd[pos:end], 0, "", commands, depth, [])
                pos = end + 1 if cmd[end : end + 1] == "\n" else end
            heredocs = []
            bracket = ""
    return len(cmd)


def find_rm_of_everything(cmd: str) -> str | None:
    """The first dangerous `rm` in the command, also in a substitution in it."""
    if not (first := _MAYBE_RM_RE.search(cmd)):
        return None
    commands: list[_Command] = []
    try:
        _read_command(cmd, 0, "", commands)
    except OverflowError:
        return first[0]  # it may hide anything, so expect the worst
    for command in commands:
        words = command.without(command.substitutions)
        code = command.without(command.substitutions + command.texts)
        pos = 0
        for rm_start, rm_end in _find_rms(
            words, code, allow_arguments=not command.in_substitution
        ):
            if rm_start < pos:
                continue  # one of the words of the last one: read nothing twice
            found, pos = _read_rm(words, code, rm_start, rm_end)
            if found is not None:
                start = command.start + rm_start
                return command.source[start : start + len(found)]
    return None
