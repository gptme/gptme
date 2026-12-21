"""Open a file that was checked to be inside a root without following symlinks."""

import os
import stat
from pathlib import Path
from typing import BinaryIO


def open_beneath(root: Path, path: Path) -> BinaryIO:
    """Open path (already resolved and checked to be inside root) race-free.

    A containment check (resolve() + is_relative_to) followed by open(path)
    leaves a window in which anything that can write below root can swap a
    component for a symlink to a file outside it. path is symlink-free when
    checked, so each component is opened with O_NOFOLLOW relative to its parent
    fd: a symlink found now is a swap. The last component is opened non-blocking
    and must be a regular file, so a FIFO swapped in cannot hang the caller.

    Raises FileNotFoundError for a swap, a non-regular file, or a path that is
    not below root. Platforms without dir_fd/O_NOFOLLOW (Windows) fall back to a
    plain open after re-checking that the resolved path is still inside root.
    """
    root = root.resolve()
    try:
        parts = path.relative_to(root).parts
    except ValueError as e:
        raise FileNotFoundError(path) from e
    if not parts:
        raise FileNotFoundError(path)
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
        if not path.resolve().is_relative_to(root):
            raise FileNotFoundError(path)
        return open(path, "rb")
    dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in parts[:-1]:
            try:
                next_fd = os.open(
                    name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd
                )
            except OSError as e:  # ELOOP/ENOTDIR: swapped after the check
                raise FileNotFoundError(path) from e
            os.close(dir_fd)
            dir_fd = next_fd
        try:
            fd = os.open(
                parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd
            )
        except OSError as e:
            raise FileNotFoundError(path) from e
    finally:
        os.close(dir_fd)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise FileNotFoundError(path)
    return os.fdopen(fd, "rb")
