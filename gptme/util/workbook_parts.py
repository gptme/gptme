"""Notice when a command drops pictures or charts from an Excel file.

Libraries that load a workbook and save it again leave out what they don't
know, without an error: openpyxl drops text boxes and shapes, pictures unless
Pillow is installed, and macros unless told to keep them. The command succeeds
and the model reports success, while the user's logo is gone.
"""

import contextlib
import hashlib
import io
import os
import re
import shutil
import stat
import time
import uuid
import zipfile
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from ..dirs import get_state_dir
from ..sandbox import SandboxConfig
from .workspace import get_sandbox_root

_EXT = re.compile(r"\.xls[xm](?![\w.-])", re.IGNORECASE)
# cp, mv or git replace a file on purpose; a program that edits it does not.
_EDITOR = re.compile(r"\bpython|\.py\b|openpyxl|soffice|libreoffice", re.IGNORECASE)
_CD = re.compile(r"""\bcd\s+(?:'([^'\n]+)'|"([^"\n]+)"|((?:\\ |[^\s'";&|])+))""")
_ENDS_WORD = frozenset(" \t\r\n'\"`=(),;|&<>")

_CHART = re.compile(r"xl/charts/chart[^/]*\.xml")
# The .vml ones hold the pictures of page headers and footers.
_DRAWING = re.compile(r"xl/drawings/(?:drawing[^/]*\.xml|vmlDrawing[^/]*\.vml)")
_PICTURE = re.compile(rb"<(?:(?:\w+:)?pic|v:imagedata)[\s>]")
_SHAPE = re.compile(rb"<(?:\w+:)?sp[\s>]")

_MAX_NAMES = 20
_MAX_NAME_LENGTH = 500
_MAX_TOTAL_BYTES = 40 * 1024 * 1024
_MAX_DRAWING_BYTES = 10 * 1024 * 1024
_MAX_MEMBERS = 10_000
_MEMBER = b"PK\x01\x02"  # starts every entry in a zip's list of members
_END = b"PK\x05\x06"  # starts the record after that list, at the end of the file
_TAIL_BYTES = 1024 * 1024
_CAN_BE_LOST = re.compile(rb"xl/(?:charts/chart|drawings/|vbaProject\.bin)")
_OLE = b"\xd0\xcf\x11\xe0"  # starts a workbook with a password, and an old .xls

_KEEP_COPIES_SECONDS = 7 * 24 * 60 * 60

_PLURAL = {
    "picture": "pictures",
    "chart": "charts",
    "shape or text box": "shapes or text boxes",
    "macro project": "macro projects",
}


@dataclass
class Workbook:
    data: bytes
    parts: dict[str, int]
    stamp: tuple[int, ...] | None


@dataclass
class Unchecked:
    """A file that was there before the command, but not looked into."""

    reason: str
    stamp: tuple[int, ...]  # the size comes first


class _CannotCheck(Exception):
    """The file may be fine, but we don't look into it. Says why."""


def _without_fallbacks(xml: bytes) -> bytes:
    """Leave out what older programs show instead of a newer chart or shape."""
    return b"".join(
        piece.partition(b"<mc:Fallback")[0] for piece in xml.split(b"</mc:Fallback>")
    )


def _sandbox() -> Path | None:
    """The folder that commands are confined to, if they are."""
    confined = SandboxConfig.from_env().backend in ("bwrap", "firejail")
    return get_sandbox_root() if confined else None


def _open(path: str, flags: int) -> int:
    # Without O_NONBLOCK, a named pipe would block for good.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def _is_ours(file: BinaryIO, *, confined: bool = True) -> bool:
    """Whether we may say anything about the open file, even its size."""
    if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
        return False
    # Ask where the open file is, not where the path leads: a process that a
    # command left behind can change that at any time. Both sandboxes exist only
    # on Linux, and so does /proc.
    if confined and (sandbox := _sandbox()):
        place = Path(os.readlink(f"/proc/self/fd/{file.fileno()}"))
        return place.is_relative_to(sandbox.resolve())
    return True


def _stamp(path: Path) -> tuple[int, ...] | None:
    """Differs after somebody wrote to the file; None if there is none for us."""
    try:
        with open(path, "rb", opener=_open) as file:
            if not _is_ours(file):
                return None
            info = os.fstat(file.fileno())
    except (OSError, RuntimeError, ValueError):
        return None
    return (info.st_size, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)


def _has_nothing_to_lose(path: Path) -> bool:
    """Whether a file too large to read is plain data, as most large ones are.

    The names of a zip's members stand at its end, not compressed. False if in doubt.
    """
    try:
        with open(path, "rb", opener=_open) as file:
            if not _is_ours(file):
                return False
            size = os.fstat(file.fileno()).st_size
            file.seek(max(0, size - _TAIL_BYTES))
            tail = file.read(_TAIL_BYTES)
    except (OSError, RuntimeError, ValueError):
        return False
    end = tail.rfind(_END)
    list_size = int.from_bytes(tail[end + 12 : end + 16], "little")
    if end < 0 or not 0 < list_size <= end:
        return False
    names = tail[end - list_size : end]
    return names.startswith(_MEMBER) and not _CAN_BE_LOST.search(names)


def _read(path: Path, limit: int, *, confined: bool = True) -> bytes | None:
    """The file's content, or None if there is none or it is not for us to read.

    Raises ``_CannotCheck`` if it is larger than the limit.
    ``confined=False`` is for our own copies, which lie outside the sandbox.
    """
    try:
        with open(path, "rb", opener=_open) as file:
            if not _is_ours(file, confined=confined):
                return None
            size = os.fstat(file.fileno()).st_size
            data = file.read(limit + 1) if size <= limit else None
    except (OSError, RuntimeError, ValueError):
        return None
    if data is None or len(data) > limit:
        megabytes = _MAX_TOTAL_BYTES // (1024 * 1024)
        raise _CannotCheck(f"over the limit of {megabytes} MB per command")
    return data


def _unpack(zf: zipfile.ZipFile, name: str) -> bytes:
    """Read a member without unpacking more than the size it states.

    That size need not be true, and ``ZipFile.read`` unpacks everything before it
    cuts the result to it. Reading by size prevents that for deflate only; Excel
    uses no other compression.
    """
    info = zf.getinfo(name)
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise zipfile.BadZipFile(f"unexpected compression of {name}")
    with zf.open(info) as file:
        return file.read(info.file_size)


def _count_parts(data: bytes) -> dict[str, int] | None:
    """What a person would miss in the file, or None if it is damaged.

    Raises ``_CannotCheck`` if it may be fine, but is not for us to unpack.
    """
    if data.startswith(_OLE):
        raise _CannotCheck("it has a password or is in the old .xls format")
    # Before ZipFile, which lists every member as soon as it opens a file. The
    # number of members that the zip itself states need not be true.
    if data.count(_MEMBER) > _MAX_MEMBERS:
        raise _CannotCheck("too many parts")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            drawings = [name for name in names if _DRAWING.fullmatch(name)]
            if sum(zf.getinfo(n).file_size for n in drawings) > _MAX_DRAWING_BYTES:
                raise _CannotCheck("its drawings are too large")
            xml = [_without_fallbacks(_unpack(zf, name)) for name in drawings]
    except _CannotCheck:
        raise
    except Exception:  # damaged or encrypted zips fail in many ways
        return None
    return {
        "picture": sum(len(_PICTURE.findall(x)) for x in xml),
        "chart": sum(bool(_CHART.fullmatch(name)) for name in names),
        "shape or text box": sum(len(_SHAPE.findall(x)) for x in xml),
        "macro project": sum(name == "xl/vbaProject.bin" for name in names),
    }


def _names_in(command: str) -> Iterator[str]:
    """File names ending in .xlsx or .xlsm, quoted or not.

    Walks back from each ending, so that a long command costs next to nothing.
    """
    for match in _EXT.finditer(command):
        end = match.end()
        earliest = max(0, match.start() - _MAX_NAME_LENGTH)
        quote = command[end : end + 1]
        if quote and quote in "'\"":
            start = command.rfind(quote, earliest, end) + 1
            name = command[start:end]
            if start and "\n" not in name:
                yield name
            # It may also be the last word of a quoted command: go on.
        start = match.start()
        while start > earliest and (
            command[start - 1] not in _ENDS_WORD or command[start - 2 : start] == "\\ "
        ):
            start -= 1
        yield command[start:end]


def _path(name: str) -> Path:
    name = re.sub(r"^\$(?:PWD|\{PWD\})/", "", name).replace("\\ ", " ")
    try:
        return Path(name).expanduser()
    except RuntimeError:  # no such ~user
        return Path(name)


def workbooks_in(command: str, cwd: Path) -> dict[Path, Workbook | Unchecked]:
    """The Excel files a command is about to work on, as they are now."""
    found: dict[Path, Workbook | Unchecked] = {}
    if not _EXT.search(command) or not _EDITOR.search(command):
        return found
    folders = [cwd]
    for match in _CD.finditer(command):
        name = next(group for group in match.groups() if group)
        folders.append(folders[-1] / _path(name))
        if len(folders) == _MAX_NAMES:
            break
    total = 0
    seen: set[str] = set()
    read: set[Path] = set()  # one file can be reached from several folders
    for name in _names_in(command):
        if name in seen:
            continue
        seen.add(name)
        if len(seen) > _MAX_NAMES:
            break
        for folder in folders:
            try:
                path = (folder / _path(name)).resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if path in read:
                continue
            read.add(path)
            stamp = _stamp(path)  # before reading, so that no change goes unseen
            try:
                data = _read(path, _MAX_TOTAL_BYTES - total)
                if data is None:
                    continue
                total += len(data)
                parts = _count_parts(data)
            except _CannotCheck as e:
                if stamp and not _has_nothing_to_lose(path):
                    found[path] = Unchecked(str(e), stamp)
                continue
            if parts and any(parts.values()):
                found[path] = Workbook(data, parts, stamp)
    return found


def _keep(name: str, data: bytes, in_use: Collection[Path]) -> Path:
    """Save the file as it was; the same content is kept only once.

    Not just the latest per file: that one may be damaged already, by the
    command before. If an earlier copy was changed since, that is somebody's work
    and must stay. The files in use are those the command worked on.
    """
    folder = get_state_dir().resolve() / "workbooks"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()[:16]
    place = folder / digest
    number = 1
    while True:
        copy = place / name
        # No folder yet, or a copy that has grown since.
        with contextlib.suppress(FileNotFoundError, _CannotCheck):
            os.utime(place)  # before reading: another gptme may be removing old folders
            if _read(copy, len(data), confined=False) == data:
                break
        try:
            place.mkdir(mode=0o700, exist_ok=True)
            # Never over a file that is there: somebody may have just changed it.
            with copy.open("xb") as file:
                file.write(data)
            break
        except FileExistsError:
            number += 1
            place = folder / f"{digest}-{number}"
    with contextlib.suppress(OSError):  # the copy is saved, whatever happens here
        _remove_old_copies(folder, in_use)
    return copy


def _remove_old_copies(folder: Path, in_use: Collection[Path]) -> None:
    for earlier in folder.iterdir():
        with contextlib.suppress(OSError):  # another gptme may remove it, too
            if any(path.is_relative_to(earlier) for path in in_use):
                os.utime(earlier)
                continue
            if not _is_old(earlier):
                continue
            # Another gptme may take the folder into use right now. Under another name
            # it can't any more, and if it just did, the date says so.
            aside = earlier.rename(folder / f"old-{uuid.uuid4().hex}")
            if _is_old(aside):
                shutil.rmtree(aside)
            else:
                aside.rename(earlier)


def _is_old(place: Path) -> bool:
    # Saving into a file doesn't change the date of its folder.
    changed = max(p.lstat().st_mtime for p in (place, *place.rglob("*")))
    return changed < time.time() - _KEEP_COPIES_SECONDS


def _earlier_file(name: str, data: bytes, in_use: Collection[Path]) -> str:
    """Save the file as it was, and say where."""
    try:
        copy = _keep(name, data, in_use)
    except (OSError, RuntimeError):  # RuntimeError: there is no home folder
        return ""
    where = f" The file as it was before: `{copy}`."
    try:
        confined = _sandbox()
    except OSError:  # the current folder is gone
        confined = None
    if confined:
        where += " Commands in the sandbox can't open it, the user can."
    return where


def lost_parts_note(before: dict[Path, Workbook | Unchecked]) -> str:
    """Say what is gone from the files, and where they are as they were."""
    lost = []
    others = []  # broken files, and those that could not be checked
    total = 0
    for path, old in before.items():
        # Often a command only reads a file: then there is nothing to say, and
        # the file must not use up the limit for those that did change.
        now = _stamp(path)
        if now == old.stamp:
            continue
        if isinstance(old, Unchecked):
            if now:
                others.append(
                    f"{_unchecked_note(path, old.reason)} It had {old.stamp[0]:,} "
                    f"bytes before the command and has {now[0]:,} now."
                )
            continue
        try:
            data = _read(path, _MAX_TOTAL_BYTES - total)
            if data is None:
                continue
            total += len(data)
            parts = _count_parts(data)
        except _CannotCheck as e:
            earlier = _earlier_file(path.name, old.data, before)
            others.append(_unchecked_note(path, str(e)) + earlier)
            continue
        if parts is None:
            earlier = _earlier_file(path.name, old.data, before)
            others.append(
                f"Warning: after this command, `{path}` is damaged: "
                f"it can't be read as an Excel file any more.{earlier}"
            )
            continue
        gone = [
            f"{count - parts[kind]} of {count} {kind if count == 1 else _PLURAL[kind]}"
            for kind, count in old.parts.items()
            if parts[kind] < count
        ]
        if gone:
            earlier = _earlier_file(path.name, old.data, before)
            lost.append(f"`{path}` lost {', '.join(gone)}.{earlier}")
    if lost:
        others.insert(
            0,
            "Warning: after this command, content is missing from an Excel file.\n"
            + "\n".join(lost)
            + "\nLibraries such as openpyxl drop what they don't know when they save. "
            "Unless this was intended, start again from the earlier file and change "
            "only the needed XML inside the zip, or tell the user what is missing.",
        )
    return "\n".join(others)


def _unchecked_note(path: Path, reason: str) -> str:
    return (
        f"Warning: this command may have removed pictures or charts from `{path}`, "
        f"as openpyxl does when it saves. gptme couldn't check it ({reason}): "
        "check it yourself, or tell the user to."
    )
