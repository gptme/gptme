"""Publish a complete single-file replacement without truncating its original."""

import difflib
import errno
import io
import os
import re
import stat
import sys
import uuid
from collections import Counter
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


_AMBIGUOUS_ENDINGS = (
    "cannot tell which line ending (CRLF or LF), or which literal CR before "
    "an ending, belongs to which new line: lines with different endings are "
    "replaced by a different number of lines, or a repeated line could be "
    "either copy. Nothing was written. Patch fewer lines at a time, e.g. "
    "change lines one for one and insert or delete lines in a separate patch."
)


def _forced_edges(old: list[str], new: list[str], *, uniform: bool) -> tuple[int, int]:
    """Lengths of the shared leading and trailing lines to set aside.

    A shared edge line is only trimmed when no copy of it occurs anywhere else
    (in the rest of either list, or in the other edge): then every alignment
    must pair it with itself, so trimming cannot choose between copies. This
    keeps a long run of identical context out of the quadratic matcher. With
    ``uniform`` endings nothing depends on the alignment, so trim everything.
    """
    limit = min(len(old), len(new))
    head = 0
    while head < limit and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < limit - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1
    if uniform:
        return head, tail
    middle = Counter(old[head : len(old) - tail]) + Counter(new[head : len(new) - tail])
    before, after = Counter(old[:head]), Counter(old[len(old) - tail :])
    while True:
        if head and (middle[old[head - 1]] or after[old[head - 1]]):
            head -= 1
            before[old[head]] -= 1
            middle[old[head]] += 2
        elif tail and (middle[old[-tail]] or before[old[-tail]]):
            after[old[-tail]] -= 1
            middle[old[-tail]] += 2
            tail -= 1
        else:
            return head, tail


def _line_opcodes(
    old: list[str], new: list[str], *, reverse: bool, uniform: bool = False
) -> list[tuple[str, int, int, int, int]]:
    """Line opcodes; ``reverse`` matches the last copy of a repeated line, not the first."""
    head, tail = _forced_edges(old, new, uniform=uniform)
    if head or tail:
        a, b = len(old) - tail, len(new) - tail
        middle = [
            (tag, i1 + head, i2 + head, j1 + head, j2 + head)
            for tag, i1, i2, j1, j2 in _line_opcodes(
                old[head:a], new[head:b], reverse=reverse
            )
        ]
        return [
            *([("equal", 0, head, 0, head)] if head else []),
            *middle,
            *([("equal", a, len(old), b, len(new))] if tail else []),
        ]
    if not reverse:
        matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
        return list(matcher.get_opcodes())
    matcher = difflib.SequenceMatcher(None, old[::-1], new[::-1], autojunk=False)
    blocks = sorted(
        (len(old) - i - n, len(new) - j - n, n)
        for i, j, n in matcher.get_matching_blocks()
        if n
    )
    opcodes: list[tuple[str, int, int, int, int]] = []
    i = j = 0
    for bi, bj, n in [*blocks, (len(old), len(new), 0)]:
        if i < bi and j < bj:
            opcodes.append(("replace", i, bi, j, bj))
        elif i < bi:
            opcodes.append(("delete", i, bi, j, j))
        elif j < bj:
            opcodes.append(("insert", i, i, j, bj))
        if n:
            opcodes.append(("equal", bi, bi + n, bj, bj + n))
        i, j = bi + n, bj + n
    return opcodes


def _restore_lines(
    old: list[str],
    endings: list[str],
    new: list[str],
    after: str,
    *,
    reverse: bool,
    old_tail: str = "",
    tail: str = "",
) -> list[str]:
    """Give each new terminated line its raw ending, aligned by content.

    ``old``/``new`` are LF-normalized lines without their LF; a line that ends
    in CR there had a literal CR before its (CRLF) ending. An unchanged line
    keeps its own ending and literal CR. Changed lines take the ending of the
    line they replace (one for one, or all the same ending). A new line ending
    in CR is an explicit CRLF, unless it replaces a line with a literal CR.
    """
    # One ending everywhere: lines with equal content are interchangeable, so
    # no alignment choice can change a byte.
    uniform = len({*endings, after}) == 1
    opcodes = _line_opcodes(old, new, reverse=reverse, uniform=uniform)
    possible_endings: dict[str, set[str]] = {}
    for line, ending in zip(old, endings, strict=True):
        possible_endings.setdefault(line, set()).add(ending)
    old_counts, new_counts = Counter(old), Counter(new)
    kept_counts = Counter(
        line for tag, i1, i2, _, _ in opcodes if tag == "equal" for line in old[i1:i2]
    )
    # First/last alignments can agree while an interior copy has another ending.
    # Mixed-ending duplicates are safe only when every copy is kept in order;
    # otherwise conservatively refuse rather than pick one of those copies.
    if any(
        len(options) > 1
        and new_counts[line]
        and not (old_counts[line] == kept_counts[line] == new_counts[line])
        for line, options in possible_endings.items()
    ):
        raise ValueError(_AMBIGUOUS_ENDINGS)
    # A changed line is not the same line as an unmatched old line with equal
    # content, so it cannot keep that line's ending by being "moved". If a
    # deleted copy had another ending than the one this line gets, refuse.
    unmatched: dict[str, set[str]] = {}
    for tag, i1, i2, _, _ in opcodes:
        if tag in ("delete", "replace"):
            for line, ending in zip(old[i1:i2], endings[i1:i2]):
                unmatched.setdefault(line, set()).add(ending)
    # The unterminated tails take the ending after the span, so a tail line
    # that moved into (or out of) the terminated lines is a moved line too.
    # A CR-ending tail keeps its literal CR only in its own position (e.g. it
    # gains its newline, or only lines are inserted before it).
    if old_tail.endswith("\r") and old_tail in new:
        if unmatched or old_tail in new[:-1]:
            raise ValueError(_AMBIGUOUS_ENDINGS)
    elif old_tail:
        unmatched.setdefault(old_tail, set()).add(after)

    def assigned(line: str, ending: str) -> str:
        if line in unmatched and unmatched[line] != {ending}:
            raise ValueError(_AMBIGUOUS_ENDINGS)
        return line + ending

    if tail:
        assigned(tail, after)
    restored = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "delete":
            continue
        block = new[j1:j2]
        if tag == "equal":
            restored += [line + ending for line, ending in zip(block, endings[i1:i2])]
            continue
        if tag == "insert":
            ending = endings[i1] if i1 < len(endings) else after
            restored += [
                assigned(line, "\n" if line.endswith("\r") else ending)
                for line in block
            ]
            continue
        replaced = old[i1:i2]
        old_endings = endings[i1:i2]
        old_cr = [line.endswith("\r") for line in replaced]
        if len(replaced) == len(block):
            new_endings, literal = old_endings, old_cr
        else:
            if len(set(old_endings)) > 1:
                raise ValueError(_AMBIGUOUS_ENDINGS)
            new_endings = old_endings[:1] * len(block)
            new_cr = [line.endswith("\r") for line in block]
            # Literal CRs must carry over one for one, or it is unclear which
            # new CR is content and which is part of an explicit CRLF.
            if any(old_cr) and any(new_cr) and sum(old_cr) != sum(new_cr):
                raise ValueError(_AMBIGUOUS_ENDINGS)
            literal = new_cr if any(old_cr) else [False] * len(block)
        restored += [
            assigned(line, "\n" if line.endswith("\r") and not is_literal else ending)
            for line, ending, is_literal in zip(
                block, new_endings, literal, strict=True
            )
        ]
    return restored


def splice_line_endings(content: str, start: int, end: int, updated: str) -> str:
    """Splice an LF-normalized match span into raw text, keeping all other bytes.

    Only the replacement's LF characters need endings. Lines are aligned with
    the lines of the matched span by content, so a line that moves keeps its
    own ending and literal CR (see `_restore_lines`); a span that cannot be
    read one way is refused before anything is written (ValueError).
    A terminating ending outside the span is never touched (e.g. a CSV record's
    CRLF after an edited multiline cell). Callers must write with ``newline=""``.
    """
    matched = content.replace("\r\n", "\n")[start:end]
    *old_lines, old_tail = matched.split("\n")
    *lines, tail = updated.split("\n")
    # The unterminated tail has no ending to restore. Keep identical tail
    # content verbatim, but leave all terminated context lines in the alignment:
    # trimming a shared prefix/suffix would choose a repeated copy before the
    # forward/reverse ambiguity check can compare its possible endings.
    # A tail is a whole line only if the span ends at a line end and the tail
    # starts at a line start; otherwise it is a fragment of a longer line.
    normalized = content.replace("\r\n", "\n")
    ends_line = end == len(normalized) or normalized[end] == "\n"
    starts_line = start == 0 or normalized[start - 1] == "\n"
    moved_tails = (
        old_tail if ends_line and (old_lines or starts_line) else "",
        tail if ends_line and (lines or starts_line) else "",
    )
    if old_tail == tail:
        moved_tails = ("", "")
    if old_tail == tail:
        end -= len(tail)
        tail = ""

    raw_start, raw_end = start, end
    for removed, match in enumerate(re.finditer("\r\n", content)):
        offset = match.start() - removed
        if offset < start:
            raw_start += 1
        if offset < end:
            raw_end += 1
        else:
            break

    def ending_at(offset: int) -> str:
        return "\r\n" if offset > 0 and content[offset - 1] == "\r" else "\n"

    endings = [ending_at(i) for i in range(raw_start, raw_end) if content[i] == "\n"]
    # Inserted lines inherit the ending of the line they precede. After the
    # span that is the line it ends in; at EOF, the last terminated line. A
    # file with no endings starts with LF.
    next_lf = content.find("\n", raw_end)
    after = ending_at(next_lf if next_lf >= 0 else content.rfind("\n"))
    moved_old, moved_new = moved_tails
    forward = _restore_lines(
        old_lines,
        endings,
        lines,
        after,
        reverse=False,
        old_tail=moved_old,
        tail=moved_new,
    )
    # Repeated lines can be aligned in more than one way. If that choice
    # decides which ending survives, refuse rather than guess.
    if forward != _restore_lines(
        old_lines,
        endings,
        lines,
        after,
        reverse=True,
        old_tail=moved_old,
        tail=moved_new,
    ):
        raise ValueError(_AMBIGUOUS_ENDINGS)
    restored = forward
    replacement = "".join(restored) + tail
    return content[:raw_start] + replacement + content[raw_end:]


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
