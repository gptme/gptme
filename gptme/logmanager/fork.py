"""Shared attachment copying and reference remapping for conversation forks."""

import logging
import os
import shutil
import stat
from dataclasses import replace
from pathlib import Path

from ..message import Message
from ..util import resolve_path
from ..util.file_storage import get_stored_path
from ..util.uri import URI, FilePath

logger = logging.getLogger(__name__)


def _safe_resolve(path: Path) -> Path | None:
    """Resolve ``path``, returning ``None`` on any OS error including symlink loops."""
    try:
        return resolve_path(path)
    except OSError:
        return None


def _real_dir_resolved(path: Path) -> Path | None:
    """Resolve ``path`` only when it is a real directory (not a symlink)."""
    try:
        if not stat.S_ISDIR(path.lstat().st_mode):
            return None
    except OSError:
        return None
    return _safe_resolve(path)


def _is_safe_relative(rel: Path) -> bool:
    """Return True if ``rel`` is a non-empty relative path with no ``..`` segments."""
    return bool(rel.parts) and not rel.is_absolute() and ".." not in rel.parts


def _is_within_root(path: Path, resolved_root: Path) -> bool:
    """Return True if ``path`` resolves strictly within ``resolved_root``."""
    resolved = _safe_resolve(path)
    if resolved is None:
        return False
    try:
        resolved.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def _is_confined_regular_file(path: Path, resolved_root: Path | None) -> bool:
    """Return True if ``path`` is a non-symlink regular file inside ``resolved_root``."""
    if resolved_root is None:
        return False
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and _is_within_root(path, resolved_root)


def _copy_regular_file(
    source_path: Path, dest_path: Path, resolved_root: Path | None
) -> bool:
    """Copy a regular file confined within ``resolved_root`` without blocking."""
    if resolved_root is None:
        return False
    try:
        lstat_info = source_path.lstat()
    except OSError:
        return False
    if not stat.S_ISREG(lstat_info.st_mode):
        logger.warning("Skipping non-regular file during fork: %s", source_path)
        return False
    if not _is_within_root(source_path, resolved_root):
        logger.warning(
            "Skipping file outside %s during fork: %s", resolved_root, source_path
        )
        return False

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(source_path, flags)
    except OSError as e:
        logger.warning("Skipping unreadable file during fork: %s: %s", source_path, e)
        return False

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            logger.warning("Skipping non-regular file during fork: %s", source_path)
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(fd, "rb") as src_f:
            fd = -1  # ownership transferred to src_f
            with open(dest_path, "wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
        try:
            os.utime(dest_path, ns=(st.st_atime_ns, st.st_mtime_ns))
            os.chmod(dest_path, stat.S_IMODE(st.st_mode))
        except OSError:
            pass
        return True
    finally:
        if fd >= 0:
            os.close(fd)


def _copy_confined_tree(
    source_dir: Path, dest_dir: Path, resolved_root: Path | None
) -> None:
    """Recursively copy regular files from ``source_dir`` confined to ``resolved_root``."""
    if resolved_root is None:
        return
    try:
        lstat_info = source_dir.lstat()
    except OSError:
        return
    if not stat.S_ISDIR(lstat_info.st_mode):
        logger.warning("Skipping non-directory during fork: %s", source_dir)
        return
    if not _is_within_root(source_dir, resolved_root):
        logger.warning(
            "Skipping directory outside %s during fork: %s", resolved_root, source_dir
        )
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        with os.scandir(source_dir) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                dst_entry = dest_dir / entry.name
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISDIR(st.st_mode):
                    _copy_confined_tree(entry_path, dst_entry, resolved_root)
                elif stat.S_ISREG(st.st_mode):
                    _copy_regular_file(entry_path, dst_entry, resolved_root)
                else:
                    logger.warning(
                        "Skipping non-regular entry during fork: %s", entry_path
                    )
    except OSError as e:
        logger.warning(
            "Skipping unreadable directory during fork: %s: %s", source_dir, e
        )


def copy_logdir_tree(source_dir: Path, dest_dir: Path) -> None:
    """Copy a real logdir subdirectory (e.g. ``files/`` or ``attachments/``) safely.

    Refuses a symlinked root directory, symlinks inside the tree, and
    non-regular files (FIFOs, sockets, devices).
    """
    resolved_root = _real_dir_resolved(source_dir)
    if resolved_root is None:
        if source_dir.is_symlink() or source_dir.exists():
            logger.warning(
                "Skipping non-directory logdir subtree during fork: %s", source_dir
            )
        return
    _copy_confined_tree(source_dir, dest_dir, resolved_root)


def _fork_message_file_reference(
    file_ref: FilePath,
    source_attachments: Path,
    dest_attachments: Path,
    *,
    resolved_source_attachments: Path | None = None,
) -> tuple[FilePath, bool]:
    """Re-root attachment file paths into the forked conversation when needed."""
    if isinstance(file_ref, URI):
        return file_ref, False

    path = Path(file_ref)
    try:
        rel = path.relative_to(source_attachments)
        if _is_safe_relative(rel):
            return dest_attachments / rel, True
        return path, False
    except ValueError:
        pass

    if path.is_absolute() and resolved_source_attachments is not None:
        resolved_path = _safe_resolve(path)
        if resolved_path is not None:
            try:
                rel = resolved_path.relative_to(resolved_source_attachments)
                if _is_safe_relative(rel):
                    return dest_attachments / rel, True
            except ValueError:
                pass

    if path.parts[:1] == ("attachments",):
        rel = Path(*path.parts[1:])
        if _is_safe_relative(rel):
            return dest_attachments / rel, True

    return path, False


def copy_messages_for_fork(
    messages: list[Message],
    source_logdir: Path,
    dest_logdir: Path,
    *,
    files_already_copied: bool = False,
) -> list[Message]:
    """Copy a message slice with its attachments and content-addressed files.

    CLI forks copy the whole file trees first, including unreferenced files.
    In that case only remap references; do not copy through preserved symlinks.
    """
    source_attachments = source_logdir / "attachments"
    dest_attachments = dest_logdir / "attachments"
    resolved_source_attachments = _real_dir_resolved(source_attachments)
    resolved_source_files = _real_dir_resolved(source_logdir / "files")
    attachment_copies: set[tuple[Path, Path]] = set()
    snapshot_copies: set[tuple[Path, Path]] = set()
    copied_messages: list[Message] = []

    for msg in messages:
        new_files: list[FilePath] = []
        path_map: dict[str, str] = {}
        for file_ref in msg.files:
            new_ref, copied = _fork_message_file_reference(
                file_ref,
                source_attachments,
                dest_attachments,
                resolved_source_attachments=resolved_source_attachments,
            )
            new_files.append(new_ref)
            if copied:
                assert isinstance(new_ref, Path)
                path_map[str(file_ref)] = str(new_ref)
                source_path = source_attachments / new_ref.relative_to(dest_attachments)
                attachment_copies.add((source_path, new_ref))

        new_file_hashes = {
            path_map.get(path, path): digest for path, digest in msg.file_hashes.items()
        }
        dead_refs: set[str] = set()
        for path, digest in msg.file_hashes.items():
            source_snapshot = get_stored_path(source_logdir, digest, Path(path).suffix)
            if source_snapshot is not None and _is_confined_regular_file(
                source_snapshot, resolved_source_files
            ):
                snapshot_copies.add(
                    (source_snapshot, dest_logdir / "files" / source_snapshot.name)
                )
            else:
                # Snapshot not found (or unsafe) in source: drop the stale hash
                # so the fork's LogManager.snapshot_message_files re-stores from
                # the live file with a fresh consistent hash, rather than
                # silently overwriting the stale hash with a potentially
                # different one.
                new_path = path_map.get(path, path)
                new_file_hashes.pop(new_path, None)
                # If the live file is also gone (or unsafe), drop the dangling
                # file reference so the fork's LogManager never sees a reference
                # it cannot snapshot or resolve for the provider.
                if path in path_map:
                    live_path = source_attachments / Path(new_path).relative_to(
                        dest_attachments
                    )
                    if not _is_confined_regular_file(
                        live_path, resolved_source_attachments
                    ):
                        dead_refs.add(new_path)
                elif not Path(path).is_file():
                    dead_refs.add(new_path)
        filtered_files = [f for f in new_files if str(f) not in dead_refs]
        copied_messages.append(
            replace(msg, files=filtered_files, file_hashes=new_file_hashes)
        )

    if files_already_copied:
        return copied_messages

    if resolved_source_attachments is not None:
        for source_path, dest_path in attachment_copies:
            try:
                info = source_path.lstat()
            except OSError:
                continue
            if stat.S_ISDIR(info.st_mode):
                _copy_confined_tree(source_path, dest_path, resolved_source_attachments)
            elif stat.S_ISREG(info.st_mode):
                _copy_regular_file(source_path, dest_path, resolved_source_attachments)
            else:
                logger.warning(
                    "Skipping non-regular attachment during fork: %s", source_path
                )

    for source_path, dest_path in snapshot_copies:
        _copy_regular_file(source_path, dest_path, resolved_source_files)

    return copied_messages
