"""What a recursive ``rm`` would delete: the whole disk or somebody's home folder?"""

from __future__ import annotations

import os.path
import posixpath
import re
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
# A redirect with its target, or a word. Everything else ends the command.
_WORD_RE = re.compile(
    rf"[ \t]*(?:(?P<redirect>(?:\d*|&)[<>]+[&|]?[ \t]*(?:{_PIECE})+)"
    rf"|(?P<word>(?!\#)(?:{_PIECE})+))",
    re.DOTALL,
)
_HOME_VARIABLE_RE = re.compile(r"\$(?:HOME(?!\w)|\{HOME(?:[:?=+-][^}]*)?\})")
# `*`, `.*`, `.[!.]*`, `{*,.*}`: a last part that takes everything in the folder.
# Not `*~` or `.#*`, the backup and lock files of an editor.
_TAKES_ALL_RE = re.compile(r"[.?!^,\[\]{}]*\*[.?!^,\[\]{}*]*")


def _unquote(word: str) -> str:
    """The word without its quotes. What the quotes keep from being special is
    replaced by a NUL: `"~"` is a folder with an odd name, not the home folder."""

    def piece(match: re.Match[str]) -> str:
        text = match[0]
        if text[0] == '"':
            return re.sub(r"[~*?\[{]", "\0", re.sub(r"\\(.)", r"\1", text[1:-1]))
        if text[0] == "'":
            return re.sub(r"[~*?\[{$]", "\0", text[1:-1])
        if text[0] == "\\":
            return re.sub(r"[~*?\[{$]", "\0", text[1:])
        return text

    # `${HOME}` in double quotes still means the home folder.
    return _PIECE_RE.sub(piece, _HOME_VARIABLE_RE.sub("$HOME", word))


def _is_everything(target: str) -> bool:
    """Whether the target is `/`, a home folder, a folder above it, all that is in
    one of them, or a bare `*`."""
    home = posixpath.normpath(os.path.expanduser("~").replace("\\", "/"))
    homes = [home]
    path = _HOME_VARIABLE_RE.sub(lambda _: home, target)
    if path.startswith("~"):
        # `~name` is somebody's home folder, whether this computer knows them or not.
        name = path.split("/", 1)[0]
        owner = os.path.expanduser(name).replace("\\", "/")
        homes.append(posixpath.normpath(owner))
        path = owner + path[len(name) :]
    path = path.rstrip("/") or path[:1]
    while _TAKES_ALL_RE.fullmatch(posixpath.basename(path)):
        if path.startswith("*"):
            return True
        path = posixpath.dirname(path).rstrip("/") or path[:1]
    if not path:
        return False  # an empty name deletes nothing
    path = posixpath.normpath(path)
    return not path.strip("/") or any(
        path == home or home.startswith(path + "/") for home in homes
    )


def _words(cmd: str, pos: int) -> Iterator[tuple[str, int]]:
    while match := _WORD_RE.match(cmd, pos):
        pos = match.end()
        if match["word"]:
            yield _unquote(match["word"]), pos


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


def find_rm_of_everything(cmd: str, is_text: Callable[[int], bool]) -> str | None:
    """The first dangerous `rm` in the command. `is_text` says whether a position is
    inside of quotes or a heredoc."""
    pos = 0
    while match := _RM_RE.search(cmd, pos):
        pos = match.end()
        if not is_text(match.start()):
            # Another `rm` among the words is one of them: read nothing twice.
            found, pos = _read_rm(cmd, match.start(), pos)
            if found is not None:
                return found
    return None
