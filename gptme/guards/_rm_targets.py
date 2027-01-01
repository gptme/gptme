"""What a recursive ``rm`` would delete: the whole disk or somebody's home folder?"""

from __future__ import annotations

import os.path
import posixpath
import re
from itertools import product
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# `--rm` and `a.rm` are no commands; `/bin/rm` and `\rm` are.
_RM_RE = re.compile(r"(?<![\w.$-])rm(?=[ \t])", re.IGNORECASE)

_PIECE = r"""\\.|'[^']*'|"(?:[^"\\]|\\.)*"|[^\s;&|<>()'"\\]"""
_PIECE_RE = re.compile(_PIECE, re.DOTALL)
# `git` as the command itself, with its options: not `sudo -u git` or `find .git -exec`.
_GIT_RE = re.compile(
    rf"(?:^|[\n;&|({{])[ \t]*(?:(?:\w+=(?:{_PIECE})*|sudo|env|time|then|do|else|!)[ \t]+)*"
    r"git[ \t]+"
    rf"(?:(?:-[Cc][ \t]+(?:{_PIECE})+|(?!-[Cc][ \t])-(?:{_PIECE})+)[ \t]+)*\Z",
    re.DOTALL,
)
# What opens or closes a command inside of a command. An escaped character is none.
_NESTING_RE = re.compile(r"\\.|[$<>]\(|[()`]", re.DOTALL)
_MAX_NESTING = 20
# A redirect with its target, or a word. Everything else ends the command.
_WORD_RE = re.compile(
    rf"[ \t]*(?:(?P<redirect>(?:\d*|&)[<>]+[&|]?[ \t]*(?:{_PIECE})+)"
    rf"|(?P<word>(?!\#)(?:{_PIECE})+))",
    re.DOTALL,
)
# Not `${HOME:+word}`: that is the word, not the home folder.
_HOME_VARIABLE_RE = re.compile(r"\$(?:HOME(?!\w)|\{HOME(?::?[?=-][^}]*)?\})")
# `~` or `~name`, up to the first slash. With any other character it is an ordinary name.
_TILDE_RE = re.compile(r"~[\w.+-]*(?=/|\Z)")
# Home folders by where they are. As root, `~` is not where the users' files are.
_ANY_HOME_RE = re.compile(r"/root|/(?:home|Users)(?:/[^/]+)?")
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
        if text[0] == '"':
            # `$HOME` is still the variable in here, `\$HOME` is not.
            text = re.sub(r"\\(.)", lambda m: m[1].replace("$", "\0"), text[1:-1])
            return re.sub(r"[~*?\[{]", "\0", text)
        if text[0] == "'":
            return re.sub(r"[~*?\[{$]", "\0", text[1:-1])
        if text[0] == "\\":
            return re.sub(r"[~*?\[{$]", "\0", text[1:])
        return text

    # `${HOME}` in double quotes still means the home folder.
    return _PIECE_RE.sub(piece, _HOME_VARIABLE_RE.sub("$HOME", word))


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
    path = _normal(path)
    if path == "/" or _ANY_HOME_RE.fullmatch(path):
        return True
    return any(path == home or home.startswith(path + "/") for home in homes)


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


def _read_rm(cmd: str, start: int, end: int) -> tuple[str | None, int]:
    """The `rm` from `start` to `end`, read with its words: the command up to the target
    that makes it dangerous, None if there is none, and where its words end.

    Options count wherever they stand, as in GNU rm: also behind the target.
    """
    recursive = force = options_ended = False
    target_end = None
    for word, word_end in _words(cmd, end):
        end = word_end
        if not options_ended and word.startswith("-") and word != "-":
            options_ended = word == "--"
            if word.startswith("--"):
                recursive |= len(word) > 2 and "--recursive".startswith(word.lower())
                force |= len(word) > 2 and "--force".startswith(word.lower())
            else:
                recursive |= "r" in word.lower()
                force |= "f" in word.lower()
        elif target_end is None and _is_everything(word):
            target_end = end
    if target_end is None or not recursive:
        return None, end
    # `git rm` only takes files that git knows, and keeps changed ones without `-f`.
    if not force and _GIT_RE.search(cmd[:start]):
        return None, end
    return cmd[start:target_end], end


def _split_substitutions(
    cmd: str, is_text: Callable[[int], bool]
) -> Iterator[tuple[int, str]]:
    """The command, and each one in `$(...)`, `<(...)` or backticks, with its position.

    Where one stood in another there are NULs, as many as it had characters: part of a
    word that nobody can know before it runs. Raises OverflowError if they are nested
    too deep to read."""
    # For each that is open: what closes it, its start and its parts. A plain `(` has none.
    levels: list[tuple[str, int, list[str]]] = [("", 0, [])]
    open_groups = [0]
    pos = 0
    for match in _NESTING_RE.finditer(cmd):
        token, (start, end) = match[0], match.span()
        if token[0] == "\\" or is_text(end - 1):
            continue
        closer, begin, parts = levels[-1]
        if token == "(":
            open_groups[-1] += 1
        elif token == ")" and open_groups[-1]:
            open_groups[-1] -= 1
        elif token == closer:
            yield begin, "".join(parts) + cmd[pos:start]
            levels.pop()
            open_groups.pop()
            opener = 1 if token == "`" else 2
            levels[-1][2].append("\0" * (end - begin + opener))
            pos = end
        elif token != ")":
            if len(levels) > _MAX_NESTING:
                raise OverflowError
            parts.append(cmd[pos:start])
            levels.append(("`" if token == "`" else ")", end, []))
            open_groups.append(0)
            pos = end
    for _, begin, parts in reversed(levels):
        yield begin, "".join(parts) + cmd[pos:]
        pos = len(cmd)


def find_rm_of_everything(cmd: str, is_text: Callable[[int], bool]) -> str | None:
    """The first dangerous `rm` in the command. `is_text` says whether a position is
    inside of quotes or a heredoc."""
    if not _RM_RE.search(cmd):
        return None
    try:
        commands = sorted(_split_substitutions(cmd, is_text))
    except OverflowError:
        # It may hide anything, so expect the worst.
        return next(
            (m[0] for m in _RM_RE.finditer(cmd) if not is_text(m.start())), None
        )
    for offset, command in commands:
        pos = 0
        while match := _RM_RE.search(command, pos):
            start, pos = match.span()
            if not is_text(offset + start):
                # Another `rm` among the words is one of them: read nothing twice.
                found, pos = _read_rm(command, start, pos)
                if found is not None:
                    return cmd[offset + start : offset + start + len(found)]
    return None
