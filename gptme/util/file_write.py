"""Publish a complete single-file replacement without truncating its original."""

import difflib
import errno
import io
import os
import stat
import sys
import uuid
from pathlib import Path


def _listxattr(path: Path) -> list[str]:
    """Inspect xattrs; Linux ENOTSUP means this filesystem has none to retain."""
    if not hasattr(os, "listxattr"):
        raise ValueError(f"Cannot inspect extended metadata for `{path}`")
    try:
        return os.listxattr(path)
    except OSError as exc:
        if sys.platform.startswith("linux") and exc.errno == errno.ENOTSUP:
            return []
        raise


def _encode(content: str, newline: str) -> bytes:
    """Encode exactly as the staged text stream would, before touching any file."""
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="utf-8", newline=newline)
    stream.write(content)
    stream.flush()
    data = buffer.getvalue()
    stream.detach()
    return data


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError(errno.EIO, "Short write")
        view = view[written:]


def _rewrite_in_place(path: Path, info: os.stat_result, data: bytes) -> None:
    """Overwrite the existing inode, keeping ACLs, xattrs and security descriptors.

    The content is already encoded, so an encoding error cannot truncate the
    original. The original bytes are kept in memory as chunks, without a second
    full copy: if writing or resizing fails partway (disk full, file size limit,
    I/O error), they are written back as a best effort before the error is
    re-raised. Hard links stay shared because the inode itself is updated.
    """
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    failure: BaseException | None = None
    try:
        opened = os.fstat(fd)
        # Refuse if the name was swapped for another file after it was inspected.
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (
            info.st_dev,
            info.st_ino,
        ):
            raise ValueError(f"File changed while preparing to write `{path}`")
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        original_size = sum(len(chunk) for chunk in chunks)
        # Position before the try: a failed seek has written nothing to restore.
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            _write_all(fd, data)
            os.ftruncate(fd, len(data))
        except BaseException as exc:
            failure = exc
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                for chunk in chunks:
                    _write_all(fd, chunk)
                os.ftruncate(fd, original_size)
            except OSError as restore_exc:
                warning = (
                    f"Restoring the original contents of `{path}` also failed "
                    f"({restore_exc}); the file may be damaged"
                )
                if not isinstance(exc, OSError):
                    exc.add_note(warning)
                    raise exc from restore_exc
                # Tools surface only str(error): put the warning in it while
                # keeping a single errno prefix and the filename attribute.
                message = f"{exc.strerror or exc}; {warning}"
                if exc.errno is None:
                    raise OSError(message) from exc
                raise OSError(exc.errno, message, exc.filename) from exc
            raise
    finally:
        # A close failure must not replace an error that is already propagating:
        # on the damage path that error carries the only warning the user sees.
        try:
            os.close(fd)
        except OSError:
            if failure is None:
                raise


def _create_directly(path: Path, data: bytes) -> None:
    """Create ``path`` itself, with no staging name; remove it if the write fails."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    created = os.fstat(fd)
    try:
        try:
            _write_all(fd, data)
        finally:
            os.close(fd)  # network drives can report a failed write only here
    except BaseException:
        # Someone else may have replaced the name; only remove our own file.
        try:
            now = os.lstat(path)
            if (now.st_dev, now.st_ino) == (created.st_dev, created.st_ino):
                os.unlink(path)
        except OSError:
            pass
        raise


def _staging_is_safe(parent: Path) -> bool:
    """Whether nobody else can swap a staging file in ``parent`` before it is published.

    A different directory owner can change its mode; group/other writers can replace
    the staging name even while its private fd remains open. POSIX ACL write grants
    are also reflected in the group class mask.
    """
    if os.name != "posix":
        return True
    info = parent.stat()
    return info.st_uid == os.geteuid() and not info.st_mode & 0o022


def _replacing_loses_metadata(path: Path, info: os.stat_result) -> bool:
    """Whether a new inode at ``path`` would lose ownership, ACLs, labels or xattrs."""
    # A sibling inherits its parent's DACL, not the destination's explicit
    # Windows security descriptor, and macOS hides security-bearing ACL
    # metadata from listxattr().
    if os.name == "nt" or sys.platform == "darwin":
        return True
    # Linux extended ACLs and SELinux labels are exposed as xattrs.
    if _listxattr(path) or "system.posix_acl_default" in _listxattr(path.parent):
        return True
    # A new file gets our uid, and our gid unless the directory is setgid.
    parent = path.parent.stat()
    gid = parent.st_gid if parent.st_mode & stat.S_ISGID else os.getegid()
    return (info.st_uid, info.st_gid) != (os.geteuid(), gid)


def restore_line_endings(original: bytes, text: str) -> str:
    """Give ``text`` (LF only) the line endings of the file it was edited from.

    Write the result with ``newline=""``. In a file that mixes CRLF and LF, each
    line that the edit left alone keeps its own ending, a replaced block keeps the
    ending it closes with, and an added line takes that of the line before it.
    """
    crlf = original.count(b"\r\n")
    if not crlf:
        return text
    if crlf == original.count(b"\n"):
        return text.replace("\n", "\r\n")

    # The part after the last "\n" has no ending.
    old = [line + "\n" for line in original.decode("utf-8").split("\n")[:-1]]
    endings = ["\r\n" if line.endswith("\r\n") else "\n" for line in old]
    old = [line.replace("\r\n", "\n") for line in old]
    *new, tail = text.split("\n")
    new = [line + "\n" for line in new]

    # Most edits touch one place: compare only what lies between the equal ends.
    shorter = min(len(old), len(new))
    start = 0
    while start < shorter and old[start] == new[start]:
        start += 1
    end = 0
    while end < shorter - start and old[-1 - end] == new[-1 - end]:
        end += 1
    result = endings[:start]
    changed = new[start : len(new) - end]
    matcher = difflib.SequenceMatcher(
        None,
        old[start : len(old) - end],
        changed,
        # Exact, but quadratic when the same line is there thousands of times.
        autojunk=len(changed) > 4000,
    )
    for _tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if i1 == i2:  # only added lines
            result += (result[-1:] or endings[:1]) * (j2 - j1)
        elif j1 < j2:
            # The last line closes the block: in a CSV record with line breaks
            # inside a cell, it has the CRLF and the others have LF.
            *inner, last = endings[start + i1 : start + i2]
            inner += [(inner or [last])[-1]] * (j2 - j1 - 1 - len(inner))
            result += [*inner[: j2 - j1 - 1], last]
    result += endings[len(endings) - end :]
    return (
        "".join(line[:-1] + ending for line, ending in zip(new, result, strict=True))
        + tail
    )


def write_text_preserving_original(
    path: Path, content: str, *, newline: str, keep_history: bool = True
) -> None:
    """Keep the earlier version for this turn (see `file_history`), then write."""
    from . import file_history

    if not keep_history:
        return _write_text_preserving_original(path, content, newline=newline)
    file_history.before_write(path)
    try:
        _write_text_preserving_original(path, content, newline=newline)
    except BaseException:
        file_history.forget(path)
        raise
    file_history.after_write(path)


def _write_text_preserving_original(path: Path, content: str, *, newline: str) -> None:
    write_bytes_preserving_original(path, _encode(content, newline))


def write_bytes_preserving_original(path: Path, data: bytes) -> None:
    """Write ``data`` without losing the original's content or metadata.

    Normally the text is staged beside the resolved destination and replaces it on
    success. Where that is not safe, no staging file is used: an existing file is
    rewritten in place (see `_rewrite_in_place`) and a new one is created directly.
    That is the case

    - in a directory others can write to, where they could swap the staging file.
      Ubuntu's default umask of 002 makes every new directory group-writable;
    - when a new inode would lose metadata: xattrs (ACLs, and the SELinux label
      every file has on Fedora), another owner, or anything on macOS and Windows.

    Symlinks retain their target semantics. Hard-linked destinations are refused
    where they would be replaced: that would silently split aliases. This is not an
    fsync or concurrent-writer guarantee. Existing permission bits are retained; new
    files use the ordinary 0666-with-umask policy without changing the process umask.
    """
    path = path.resolve()
    try:
        info = path.stat()
    except FileNotFoundError:
        info = None
    if info is not None:
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Cannot replace non-regular file `{path}`")
        if _replacing_loses_metadata(path, info) or not _staging_is_safe(path.parent):
            _rewrite_in_place(path, info, data)
            return
        if info.st_nlink > 1:
            raise ValueError(f"Cannot safely replace hard-linked file `{path}`")
        # Replacement requires directory access too; do not use it to bypass an
        # existing destination's write permissions.
        permission_fd = os.open(path, os.O_WRONLY)
        os.close(permission_fd)
    elif not _staging_is_safe(path.parent):
        _create_directly(path, data)
        return

    temporary = path.with_name(f".gptme-write-{uuid.uuid4().hex}.tmp")
    mode = 0o600 if info is not None else 0o666
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        try:
            if info is not None and os.name == "posix":
                staged = os.fstat(fd)
                if (staged.st_uid, staged.st_gid) != (info.st_uid, info.st_gid):
                    raise ValueError(
                        f"Cannot safely preserve ownership metadata for `{path}`"
                    )
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(data)
        if info is not None:
            os.chmod(temporary, stat.S_IMODE(info.st_mode))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# Windows cannot open a directory for fsync; NTFS journals the rename itself.
_CAN_FSYNC_DIRECTORY = os.name != "nt"


def fsync_directory(directory: Path) -> None:
    """Make a completed rename in ``directory`` survive power loss, where possible.

    ``os.replace`` is atomic against a process crash, but on POSIX the new
    directory entry can still be lost on power loss until the directory itself
    is fsynced. Best effort: Windows is skipped, and a filesystem that refuses
    to open or sync a directory is ignored, because the rename has already
    happened and the caller cannot undo it.
    """
    if not _CAN_FSYNC_DIRECTORY:
        return
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def write_private_text(path: Path, content: str) -> None:
    """Publish ``content`` at mode 0600, atomically where replacement is possible.

    The bytes go to a sibling temp file created exclusively at 0600 (mkstemp),
    then ``os.replace`` swaps it in. A failed write leaves the previous file
    intact and is never readable by other users, unlike ``write_text`` followed
    by ``chmod``. A symlinked ``path`` stays a link and its target is replaced.

    On the replacement path, the staged bytes are fsynced before the replace.
    The parent directory is then synced best effort (``fsync_directory``) for
    power-loss durability where directory fsync is supported and succeeds.
    On Windows only process-crash atomicity is promised on this path.

    On Windows the new file takes the folder's ACL, not a custom one set on the
    old file.

    Where replacing is impossible but the existing file is writable (a single
    file bind-mounted into a container: EBUSY; a link into a directory the user
    cannot write: EACCES), the file is overwritten in place instead, after
    restricting it to 0600. That fallback is neither atomic nor fsynced; it
    provides no crash or power-loss durability guarantee. ``_rewrite_in_place``
    tries to restore the original bytes if the write fails partway, but the
    file may be damaged if the restore also fails. Other errors, such as ENOSPC,
    raise and leave the previous file intact.
    """
    import tempfile

    path = path.resolve()
    try:
        fd, name = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    except OSError as exc:
        if exc.errno in _NO_REPLACE_ERRNOS and path.is_file():
            _overwrite_private_in_place(path, content)
            return
        raise
    temporary = Path(name)
    try:
        try:
            stream = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(content)
            # Flush both buffers before publishing rotated credentials. The
            # provider may already have spent the old refresh token: after a
            # crash an empty/new-but-unwritten file is not recoverable by retry.
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary, path)
        except OSError as exc:
            if exc.errno not in _NO_REPLACE_ERRNOS or not path.is_file():
                raise
            _overwrite_private_in_place(path, content)
        else:
            fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


# Replacing the file is impossible here, but writing into it may still work.
_NO_REPLACE_ERRNOS = frozenset(
    {errno.EACCES, errno.EPERM, errno.EROFS, errno.EBUSY, errno.EXDEV}
)


def _overwrite_private_in_place(path: Path, content: str) -> None:
    """Restrict ``path`` to 0600, then overwrite it without truncating first.

    The fallback is used when the file cannot be replaced (a bind mount, a link
    into an unwritable directory). It is not atomic. If writing fails partway,
    ``_rewrite_in_place`` tries to restore the original bytes, but the file may
    be damaged if the restore also fails.
    """
    os.chmod(path, 0o600)
    _rewrite_in_place(path, path.stat(), content.encode("utf-8"))
