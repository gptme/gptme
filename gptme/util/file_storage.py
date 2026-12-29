"""Content-addressable file storage for conversation logs.

This module provides functions to store and retrieve files by their content hash,
ensuring that file versions are preserved in conversation history.
"""

import errno
import hashlib
import io
import locale
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import BinaryIO

from . import resolve_path


def _open_regular_binary(filepath: Path, *, nofollow: bool = False) -> BinaryIO:
    """Open *filepath* for binary reading only if it resolves to a regular file.

    With *nofollow*, a symlink as the final path component is refused, for
    callers that already confined the path and must not be redirected after.

    Uses ``O_NONBLOCK`` (where available) so opening a FIFO cannot block before
    ``fstat`` verifies ``S_ISREG``, ``O_NOCTTY`` so a TTY cannot become the
    controlling terminal, and ``O_BINARY`` on Windows to disable CRT text mode.
    """
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOCTTY", 0)
        | getattr(os, "O_BINARY", 0)
        | (getattr(os, "O_NOFOLLOW", 0) if nofollow else 0)
    )
    fd = os.open(filepath, flags)
    try:
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(
                errno.EISDIR, os.strerror(errno.EISDIR), str(filepath)
            )
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "Not a regular file", str(filepath))
    except BaseException:
        os.close(fd)
        raise
    return os.fdopen(fd, "rb")


def _is_safe_name_part(value: str, *, allow_empty: bool = False) -> bool:
    """Return True if *value* is safe as part of a single filename."""
    if not value:
        return allow_empty
    if value in (".", ".."):
        return False
    return "/" not in value and "\\" not in value and "\x00" not in value


def _validated_stored_file(candidate: Path, files_dir_resolved: Path) -> Path | None:
    """Return *candidate* only if it resolves to a regular file inside *files_dir_resolved*."""
    try:
        # Entries are written as plain copies, so a symlink here was put there
        # by something else, and the path returned is opened again later.
        if candidate.is_symlink():
            return None
        resolved = resolve_path(candidate)
        if not resolved.is_relative_to(files_dir_resolved):
            return None
        st = resolved.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return candidate


def compute_file_hash(filepath: Path, algorithm: str = "sha256") -> str:
    """Compute the hash of a file's contents.

    Args:
        filepath: Path to the file to hash
        algorithm: Hash algorithm to use (default: sha256)

    Returns:
        Hex digest of the file's content hash (first 16 chars)
    """
    hasher = hashlib.new(algorithm)
    with _open_regular_binary(filepath) as f:
        # Read in chunks to handle large files
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    # Use first 16 chars for reasonable uniqueness while keeping filenames short
    return hasher.hexdigest()[:16]


def get_files_dir(logdir: Path) -> Path:
    """Get the files directory for a conversation log.

    Args:
        logdir: The conversation log directory

    Returns:
        Path to the files subdirectory
    """
    files_dir = logdir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    return files_dir


def store_file(logdir: Path, filepath: Path) -> tuple[str, str]:
    """Store a file by its content hash.

    Args:
        logdir: The conversation log directory
        filepath: Path to the file to store

    Returns:
        Tuple of (hash, stored_filename)
    """
    # Compute hash (also verifies filepath is a regular file without blocking)
    file_hash = compute_file_hash(filepath)

    # Determine extension
    suffix = filepath.suffix or ""
    stored_name = f"{file_hash}{suffix}"

    # Store in files directory
    files_dir = get_files_dir(logdir)
    stored_path = files_dir / stored_name

    # Only copy if not already stored (content-addressed = idempotent)
    if not stored_path.exists():
        # Publish only complete copies; a failed copy must not poison retries.
        with tempfile.TemporaryDirectory(dir=files_dir, prefix=".store-") as staging:
            staged_path = Path(staging) / stored_name
            shutil.copy2(filepath, staged_path)
            # The source may have changed since the cache lookup hash.
            # Name the attachment after the bytes actually being published.
            file_hash = compute_file_hash(staged_path)
            stored_name = f"{file_hash}{suffix}"
            stored_path = files_dir / stored_name
            if not stored_path.exists():
                staged_path.replace(stored_path)

    return file_hash, stored_name


def get_stored_path(logdir: Path, file_hash: str, suffix: str = "") -> Path | None:
    """Get the path to a stored file by its hash.

    Args:
        logdir: The conversation log directory
        file_hash: The content hash of the file
        suffix: Optional file extension (e.g., ".py")

    Returns:
        Path to the stored file, or None if not found
    """
    if not _is_safe_name_part(file_hash) or not _is_safe_name_part(
        suffix, allow_empty=True
    ):
        return None
    name = f"{file_hash}{suffix}"
    if name in (".", ".."):
        return None

    files_dir = logdir / "files"
    try:
        files_dir_resolved = resolve_path(files_dir)
        if not files_dir_resolved.is_dir():
            return None
    except OSError:
        return None

    stored_path = _validated_stored_file(files_dir / name, files_dir_resolved)
    if stored_path is not None:
        return stored_path

    # Try without suffix (might have been stored without extension)
    if suffix:
        stored_path_no_ext = _validated_stored_file(
            files_dir / file_hash, files_dir_resolved
        )
        if stored_path_no_ext is not None:
            return stored_path_no_ext

    # Same content under another suffix: a symlinked attachment is stored with
    # the link's suffix but looked up with its target's after a reload.
    # Match entries by literal prefix rather than Path.glob() so glob
    # metacharacters in file_hash cannot match unrelated files.
    prefix = f"{file_hash}."
    try:
        entries = sorted(files_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for entry in entries:
        if entry.name.startswith(prefix):
            valid = _validated_stored_file(entry, files_dir_resolved)
            if valid is not None:
                return valid
    return None


def read_stored_content(logdir: Path, file_hash: str, suffix: str = "") -> str | None:
    """Read content from a stored file by its hash.

    Args:
        logdir: The conversation log directory
        file_hash: The content hash of the file
        suffix: Optional file extension

    Returns:
        File content as string, or None if not found or not readable
    """
    stored_path = get_stored_path(logdir, file_hash, suffix)
    if stored_path is None:
        return None

    try:
        # Validation and this open are separate lookups: refuse a symlink swapped
        # in between rather than follow it out of files/.
        with _open_regular_binary(stored_path, nofollow=True) as f:
            raw = f.read()
    except OSError:
        return None

    # Read as UTF-8 first: that is how conversation text reaches this
    # module, and Path.read_text() without an encoding would use the
    # machine locale (cp936 on a Chinese Windows box), mangling it into
    # silent mojibake. A stored file is still a raw byte copy, so fall
    # back to the locale for a source that genuinely was in it.
    for encoding in ("utf-8", locale.getpreferredencoding(False)):
        try:
            return io.TextIOWrapper(
                io.BytesIO(raw), encoding=encoding, newline=None
            ).read()
        except UnicodeDecodeError:
            continue
    return None
