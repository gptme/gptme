"""Shared attachment copying and reference remapping for conversation forks."""

import errno
import logging
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

from ..config import ChatConfig
from ..config.chat import chat_config_lock
from ..message import Message
from ..util import resolve_path
from ..util.file_storage import get_stored_path
from ..util.uri import URI, FilePath

logger = logging.getLogger(__name__)


def _is_unsafe_source(path: Path, root: Path) -> bool:
    """Whether ``path`` exists but must not be copied out of logdir subtree ``root``.

    Only plain files and directories that really live under a real ``root`` are
    copied: a symlink could pull in a file from outside the conversation, and
    reading a FIFO blocks. A missing path is not unsafe, there is just nothing
    to copy.
    """
    try:
        if not stat.S_ISDIR(root.lstat().st_mode):
            return True
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            return True
        return not resolve_path(path).is_relative_to(resolve_path(root))
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        if error.errno == errno.ELOOP:
            return True
        raise


def _ignore_special(directory: str, names: list[str]) -> list[str]:
    """``copytree`` filter: skip symlinks, FIFOs, sockets and devices."""
    skipped = [
        name
        for name in names
        if stat.S_IFMT((Path(directory) / name).lstat().st_mode)
        not in (stat.S_IFREG, stat.S_IFDIR)
    ]
    if skipped:
        logger.warning("Fork skips non-regular files in %s: %s", directory, skipped)
    return skipped


def copy_logdir_tree(source: Path, dest: Path) -> None:
    """Copy a logdir subtree (``files/``, ``attachments/``) without special files.

    Copy errors propagate, so the caller can discard the incomplete fork.
    """
    if _is_unsafe_source(source, source):
        logger.warning("Fork skips %s: not a real directory", source)
    elif source.exists():
        shutil.copytree(source, dest, ignore=_ignore_special, dirs_exist_ok=True)


def _is_copyable(path: Path) -> bool:
    """Whether a workspace entry is a link, or a file or folder we can read."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:  # deleted since the folder was listed
        return False
    if stat.S_ISLNK(mode):
        return True
    if stat.S_ISDIR(mode):
        return os.access(path, os.R_OK | os.X_OK)
    return stat.S_ISREG(mode) and os.access(path, os.R_OK)


def _ignore_uncopyable(directory: str, names: list[str]) -> list[str]:
    """``copytree`` filter: skip what cannot be read, but keep symlinks."""
    skipped = [name for name in names if not _is_copyable(Path(directory) / name)]
    if skipped:
        logger.warning("Fork skips files it can't copy in %s: %s", directory, skipped)
    return skipped


def _copy_workspace_tree(source: Path, dest: Path) -> None:
    """Copy a workspace that other processes may be changing.

    Entries deleted during the copy are left out, and folders become writable
    for their owner. Any other error propagates, so the caller can discard the
    incomplete fork.
    """
    try:
        shutil.copytree(
            source, dest, symlinks=True, ignore=_ignore_uncopyable, dirs_exist_ok=True
        )
    except shutil.Error as error:
        failed = [entry[0] for entry in error.args[0]]
        if any(os.path.lexists(path) for path in failed):
            raise
        logger.warning("Fork skips files deleted during the copy: %s", failed)
    finally:
        # A copied read-only folder could not be relinked, or removed again.
        for directory, _, _ in os.walk(dest):
            folder = Path(directory)
            folder.chmod(folder.stat().st_mode | stat.S_IWUSR)


def _retarget_links(dest: Path, roots: list[Path]) -> None:
    """Point absolute links into the source workspace at the fork's copy."""
    for directory, dirs, files in os.walk(dest):
        for path in (Path(directory) / name for name in dirs + files):
            if not path.is_symlink():
                continue
            # "workspace/../x" is outside the workspace.
            target = Path(os.path.normpath(os.readlink(path)))
            for root in roots:
                if target.is_relative_to(root):
                    is_dir = path.is_dir()
                    path.unlink()
                    path.symlink_to(
                        dest / target.relative_to(root), target_is_directory=is_dir
                    )
                    break


def copy_workspace_for_fork(
    workspace: Path, source_logdir: Path, dest_logdir: Path
) -> Path:
    """Return the fork's workspace, copying one that belongs to the source.

    A workspace inside the source's log folder is deleted together with the
    source, so the fork gets its own copy at the same relative path. Any other
    workspace is shared. Symlinks are copied as links; absolute ones into the
    copied workspace point at the copy.

    If the workspace is the log folder itself (the fallback without a
    ``workspace`` entry), the fork uses its own log folder and nothing is
    copied: the source's records there must not overwrite the fork's.
    """
    source = resolve_path(workspace)
    source_root = resolve_path(source_logdir)
    if not source.is_relative_to(source_root):
        return workspace
    dest = resolve_path(dest_logdir) / source.relative_to(source_root)
    if source == source_root:
        logger.warning("Fork does not copy workspace files stored in %s", source)
    elif source.is_dir():
        _copy_workspace_tree(source, dest)
        # The log folder may itself be reached through a link.
        relative = source.relative_to(source_root)
        _retarget_links(dest, [source, source_logdir.absolute() / relative])
    return dest


def use_copied_workspace(source_logdir: Path, dest_logdir: Path) -> None:
    """Make a copy of a whole log folder work in its own copy of the workspace.

    The copied ``config.toml`` still names the source's workspace. Nothing
    changes for a workspace outside the source's log folder, which stays shared,
    or for a config that can't be read.
    """
    if not (dest_logdir / "config.toml").exists():
        return
    config = ChatConfig.from_logdir(source_logdir, create_workspace=False)
    if config._degraded or config._logdir is None:
        return
    source = resolve_path(config.workspace)
    source_root = resolve_path(source_logdir)
    if source == source_root or not source.is_relative_to(source_root):
        return
    relative = source.relative_to(source_root)
    dest = resolve_path(dest_logdir) / relative
    # The log folder may itself be reached through a link.
    _retarget_links(dest, [source, source_logdir.absolute() / relative])
    replace(config, _logdir=dest_logdir, workspace=dest).save()


# Workspace links per log folder, set while a clean-up removes many conversations.
# Each entry is (link, where it led), and only links that lead into the log folder.
_links_read_once: ContextVar[dict[Path, list[tuple[Path, Path]]] | None] = ContextVar(
    "workspace_links_read_once", default=None
)


@contextmanager
def read_workspace_links_once() -> Iterator[None]:
    """Look for forks' workspace links once, not once per deleted conversation.

    Each deletion otherwise lists every conversation folder and resolves every
    link in it (331 ms per deletion at 14,000 chats). Here that is done once, and
    only the links that lead into the log folder are kept: a link to a project
    elsewhere can't point into a conversation being removed, and nearly all links
    are such. A kept link is resolved again when used, so one repointed
    meanwhile is followed to its new place and one removed, looping or leading out
    of the log folder is skipped; a link made meanwhile is not seen. Forks made since
    gptme/gptme#7424 don't link, and this is meant for one clean-up run, not a
    long-lived server.
    """
    token = _links_read_once.set({})
    try:
        yield
    finally:
        _links_read_once.reset(token)


def _resolve_link(link: Path) -> Path | None:
    """Where ``link`` leads, or None if it loops (it leads to no files)."""
    try:
        return resolve_path(link)
    except OSError as exc:
        # Anything but a loop may hide files, so it propagates and keeps the source.
        if exc.errno != errno.ELOOP:
            raise
        return None


def _read_links(logs_dir: Path) -> list[tuple[Path, Path]]:
    # os.path.islink is False, not an error, for a folder we can't read.
    return [
        (link, shared)
        for d in logs_dir.iterdir()
        if os.path.islink(link := d / "workspace")
        and (shared := _resolve_link(link)) is not None
    ]


def _workspace_links(logs_dir: Path, root: Path) -> list[tuple[Path, Path]]:
    """Fork workspace links and where they lead, for removing the folder ``root``."""
    cache = _links_read_once.get()
    logs_root = resolve_path(logs_dir)
    if cache is None or not root.is_relative_to(logs_root):
        return _read_links(logs_dir)
    if logs_dir not in cache:
        cache[logs_dir] = [
            (link, shared)
            for link, shared in _read_links(logs_dir)
            if shared.is_relative_to(logs_root)
        ]
    # A kept link may have been removed or repointed since it was read: look again,
    # and leave it out only if it is gone, loops or now leads out of the log folder.
    kept = []
    for link, _ in cache[logs_dir]:
        if os.path.islink(link) and (shared := _resolve_link(link)) is not None:
            if shared.is_relative_to(logs_root):
                kept.append((link, shared))
    return kept


def detach_linked_forks(source_logdir: Path) -> None:
    """Give forks that link into this conversation's log folder their own copy.

    Forks made before gptme/gptme#7424 share the source's workspace through a
    link, so removing the source would remove their files. Call this first; an
    error propagates, so that the source is kept instead.
    """
    root = resolve_path(source_logdir)
    for link, shared in _workspace_links(source_logdir.parent, root):
        logdir = link.parent
        if logdir == source_logdir:
            continue
        # If it links to the log folder itself, the source's records are copied too:
        # the user's files are among them, and deleting is final.
        if shared.is_relative_to(root) and shared.is_dir():
            logger.info("Copying the workspace of %s to its fork", source_logdir.name)
            # The log folder may itself be reached through a link.
            alias = source_logdir.absolute() / shared.relative_to(root)
            _detach_fork(logdir, link, shared, alias)


def _detach_fork(logdir: Path, link: Path, shared: Path, alias: Path) -> None:
    """Replace the fork's ``link`` with a copy of ``shared``, also known as ``alias``."""
    # Read the link first: if it vanished, there is no copy to clean up.
    old_target = os.readlink(link)
    copy = Path(tempfile.mkdtemp(prefix=".workspace-", dir=logdir))
    try:
        _copy_workspace_tree(shared, copy)
        with chat_config_lock(logdir):
            try:
                config = ChatConfig.from_logdir(logdir, create_workspace=False)
            except ValueError as exc:
                raise OSError(
                    f"Cannot update workspace in {logdir / 'config.toml'}: {exc}"
                ) from exc
            # A repaired config may still point at the source. Keep it and the
            # link intact until the config can be safely repointed to the copy.
            if config._logdir is None or config._degraded:
                raise OSError(
                    f"Cannot update workspace in {logdir / 'config.toml'}; "
                    "repair the fork config before deleting its source"
                )
            link.unlink()
            try:
                copy.rename(link)
                own = resolve_path(link)
                _retarget_links(own, [shared, alias])
                if resolve_path(config.workspace) == shared:
                    replace(config, workspace=own).save()
            except BaseException:
                if link.is_dir():
                    link.rename(copy)
                link.symlink_to(old_target, target_is_directory=True)
                raise
    finally:
        shutil.rmtree(copy, ignore_errors=True)


def point_messages_at_workspace_copy(
    messages: list[Message], source: Path, dest: Path
) -> list[Message]:
    """Point message files in workspace ``source`` at their copies in ``dest``."""
    if source == dest:
        return messages
    roots = [source, resolve_path(source)]

    def move(file_ref: FilePath) -> FilePath:
        if isinstance(file_ref, URI):
            return file_ref
        for root in roots:
            if file_ref.is_relative_to(root):
                copy = dest / file_ref.relative_to(root)
                return copy if copy.exists() else file_ref
        return file_ref

    result = []
    for msg in messages:
        moved = {str(f): str(move(f)) for f in msg.files}
        result.append(
            replace(
                msg,
                files=[move(f) for f in msg.files],
                file_hashes={
                    moved.get(path, path): digest
                    for path, digest in msg.file_hashes.items()
                },
            )
        )
    return result


def _fork_message_file_reference(
    file_ref: FilePath, source_attachments: Path, dest_attachments: Path
) -> tuple[FilePath, bool]:
    """Re-root attachment file paths into the forked conversation when needed."""
    if isinstance(file_ref, URI):
        return file_ref, False

    path = Path(file_ref)
    rel: Path | None = None
    if path.parts[:1] == ("attachments",):
        rel = Path(*path.parts[1:])
    elif path.is_relative_to(source_attachments):
        rel = path.relative_to(source_attachments)
    elif path.is_absolute():
        # The logs dir may be reached through a symlink (macOS /var), while the
        # reference was stored resolved.
        try:
            rel = path.relative_to(resolve_path(source_attachments))
        except (OSError, ValueError):
            pass

    # ".." would read outside the source and write outside the fork; an empty
    # path is the attachments directory itself, not an attachment.
    if rel is None or not rel.parts or ".." in rel.parts:
        return path, False
    return dest_attachments / rel, True


def copy_messages_for_fork(
    messages: list[Message],
    source_logdir: Path,
    dest_logdir: Path,
    *,
    files_already_copied: bool = False,
) -> list[Message]:
    """Copy a message slice with its attachments and content-addressed files.

    CLI forks copy the whole file trees first, including unreferenced files.
    In that case only remap references and add the referenced files that the
    tree copy skipped, because they are reached through a directory symlink.
    """
    source_attachments = source_logdir / "attachments"
    dest_attachments = dest_logdir / "attachments"
    attachment_copies: set[tuple[Path, Path]] = set()
    snapshot_copies: set[tuple[Path, Path]] = set()
    copied_messages: list[Message] = []

    for msg in messages:
        new_files: list[FilePath] = []
        path_map: dict[str, str] = {}
        unsafe_refs: set[str] = set()
        for file_ref in msg.files:
            new_ref, copied = _fork_message_file_reference(
                file_ref, source_attachments, dest_attachments
            )
            new_files.append(new_ref)
            if copied:
                assert isinstance(new_ref, Path)
                path_map[str(file_ref)] = str(new_ref)
                source_path = source_attachments / new_ref.relative_to(dest_attachments)
                if _is_unsafe_source(source_path, source_attachments):
                    logger.warning("Fork skips unsafe attachment %s", source_path)
                    unsafe_refs.add(str(new_ref))
                else:
                    attachment_copies.add((source_path, new_ref))

        new_file_hashes = {
            path_map.get(path, path): digest for path, digest in msg.file_hashes.items()
        }
        dead_refs: set[str] = set()
        for path, digest in msg.file_hashes.items():
            if path_map.get(path) in unsafe_refs:
                # The reference is dropped below, so nothing needs its snapshot.
                new_file_hashes.pop(path_map[path], None)
                continue
            source_snapshot = get_stored_path(source_logdir, digest, Path(path).suffix)
            if source_snapshot is not None and not _is_unsafe_source(
                source_snapshot, source_logdir / "files"
            ):
                snapshot_copies.add(
                    (source_snapshot, dest_logdir / "files" / source_snapshot.name)
                )
            else:
                # Snapshot not found in source: drop the stale hash so the
                # fork's LogManager.snapshot_message_files re-stores from the
                # live file with a fresh consistent hash, rather than silently
                # overwriting the stale hash with a potentially different one.
                new_path = path_map.get(path, path)
                new_file_hashes.pop(new_path, None)
                # If the live file is also gone, drop the dangling file
                # reference so the fork's LogManager never sees a reference it
                # cannot snapshot or resolve for the provider.
                live_path = Path(path)
                if path in path_map:
                    live_path = source_attachments / Path(new_path).relative_to(
                        dest_attachments
                    )
                if not live_path.is_file():
                    dead_refs.add(new_path)
        # A skipped file is missing in the fork, and image readers open it directly.
        dead_refs |= unsafe_refs
        filtered_files = [f for f in new_files if str(f) not in dead_refs]
        copied_messages.append(
            replace(msg, files=filtered_files, file_hashes=new_file_hashes)
        )

    if files_already_copied:
        snapshot_copies.clear()
        attachment_copies = {(s, d) for s, d in attachment_copies if not d.exists()}

    for source_path, dest_path in attachment_copies:
        if not source_path.exists():
            continue
        if source_path.is_dir():
            copy_logdir_tree(source_path, dest_path)
        else:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, dest_path)

    for source_path, dest_path in snapshot_copies:
        if not source_path.exists():
            continue
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, dest_path)

    return copied_messages
