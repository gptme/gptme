"""What the guard has to read itself: files, ripgrep's config, a new link's target."""

import io
import os
import re
import stat
from collections.abc import Iterator
from pathlib import Path

_CONFIG_LIMIT = 65536  # characters read from a ripgrep config file


def open_regular(path: str) -> io.BufferedReader:
    """Open a file for reading; OSError for a pipe or device, which could wait forever."""
    # Windows has no O_NONBLOCK, and without O_BINARY reading ends at the first Ctrl-Z.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError(f"Not a regular file: {path}")
    return os.fdopen(fd, "rb")


def env_value_lines(lines: list[str]) -> list[str]:
    """Lines of an env file that carry a value, incl. those of a quoted multiline one."""
    kept: list[str] = []
    quote = ""  # the quote a value opened on an earlier line
    for line in lines:
        if quote:
            kept.append(line)
            rest = line
        elif "=" in line and not line.lstrip().startswith("#"):
            kept.append(line)
            value = line.partition("=")[2].lstrip()
            if value[:1] not in ("'", '"'):
                continue
            quote, rest = value[0], value[1:]
        else:
            continue
        if quote == '"':
            rest = re.sub(r"\\.", "", rest)
        if quote in rest:
            quote = ""
    return kept


READ_LIMIT = 65536


def read_start(path: str) -> str:
    """The start of a file as UTF-8, or a zero byte if it says it is UTF-16."""
    with open_regular(path) as file:
        if file.peek(2)[:2] in (b"\xff\xfe", b"\xfe\xff"):
            return "\0"
        with io.TextIOWrapper(
            file, encoding="utf-8", errors="replace", newline=""
        ) as stream:
            return stream.read(READ_LIMIT)


def ripgrep_config(workspace: Path | None) -> list[str]:
    """Options from the user's ripgrep config file, which rg puts before its own.

    A relative path starts at the folder rg runs in.
    """
    path = os.environ.get("RIPGREP_CONFIG_PATH")
    if not path:
        return []
    try:
        with io.TextIOWrapper(
            open_regular(os.path.join(workspace or "", path)),
            encoding="utf-8",
            errors="replace",
        ) as file:
            lines = [line.strip() for line in file.read(_CONFIG_LIMIT).splitlines()]
    except (OSError, ValueError):
        return []
    return [line for line in lines if line and not line.startswith("#")]


def link_targets(args: list[str]) -> Iterator[tuple[str, str]]:
    """Yield ``(target, folder)`` for each symlink that ``ln`` with ``args`` makes.

    A relative target is read from the folder the link is in. The destination can
    be that folder or the link itself, and it may not exist yet, so both are given.
    """
    symbolic = False
    folder: str | None = None
    operands: list[str] = []
    words = iter(args)
    for word in words:
        if word == "--":
            operands.extend(words)
        elif word.startswith("--"):
            name, has_value, value = word.partition("=")
            if len(name) > 3 and "--symbolic".startswith(name):
                symbolic = True
            elif len(name) > 2 and "--target-directory".startswith(name):
                folder = value if has_value else next(words, "")
            elif len(name) > 3 and "--suffix".startswith(name) and not has_value:
                next(words, None)
        elif word.startswith("-") and word != "-":
            for index, letter in enumerate(word[1:], start=2):
                if letter == "s":
                    symbolic = True
                elif letter in "tS":
                    value = word[index:] or next(words, "")
                    if letter == "t":
                        folder = value
                    break
        else:
            operands.append(word)
    if not symbolic:
        return
    if folder is not None:
        folders = [folder]
    elif len(operands) > 1:
        destination = operands.pop()
        folders = [destination, os.path.dirname(destination.rstrip("/"))]
    else:
        return  # made in the cwd, where the target is judged like any other word
    for target in operands:
        for parent in folders:
            yield target, parent
