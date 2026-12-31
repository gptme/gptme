"""
Workspace API endpoints for browsing files in conversation workspaces.
"""

import codecs
import errno
import logging
import mimetypes
import os
import re
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import TYPE_CHECKING, BinaryIO, Literal, NoReturn, TypedDict

import flask
from flask import request
from pydantic import BaseModel, Field
from werkzeug.exceptions import HTTPException

from ..dirs import get_logs_dir
from ..logmanager.manager import workspace_for_logdir
from ..util.file_storage import get_stored_path
from .api_v2_agents import INITIAL_WORKING_DIRECTORY
from .api_v2_common import (
    _validate_conversation_id,
    server_error,
    uploaded_file_size,
)
from .auth import require_auth
from .openapi_docs import ErrorResponse, api_doc_simple

if TYPE_CHECKING:
    from werkzeug.datastructures import FileStorage

logger = logging.getLogger(__name__)

# Maximum bytes returned for text-file preview to avoid OOM on huge files.
MAX_PREVIEW_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_MEDIA_PREVIEW_BYTES = 50 * 1024 * 1024  # the browser holds all of it in memory
# "Download all as ZIP": the archive is built before it is sent.
MAX_ZIP_BYTES = 200 * 1024 * 1024
MAX_ZIP_FILES = 5000

# Files the web UI plays or pages through. By extension, not mimetypes: that
# calls a TypeScript file (.ts) video, and differs between platforms.
_MEDIA_MIME = {
    ".pdf": "application/pdf",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
}

# MIME types for 3D model extensions — Python's mimetypes doesn't know these.
_MODEL3D_MIME: dict[str, str] = {
    ".gltf": "model/gltf+json",
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    ".stl": "model/stl",
    ".usdz": "model/vnd.usdz+zip",
}


class _ZipTooLarge(Exception):
    """The files grew past MAX_ZIP_BYTES while being zipped."""


workspace_api = flask.Blueprint("workspace_api", __name__)


class FileType(TypedDict):
    """File metadata type."""

    name: str
    path: str
    type: Literal["file", "directory"]
    size: int
    modified: str
    mime_type: str | None


# Pydantic models for OpenAPI
class FileMetadata(BaseModel):
    """File metadata for OpenAPI documentation."""

    name: str = Field(..., description="File or directory name")
    path: str = Field(..., description="Path relative to workspace")
    type: Literal["file", "directory"] = Field(..., description="File type")
    size: int = Field(..., description="File size in bytes")
    modified: str = Field(..., description="Last modified timestamp (ISO format)")
    mime_type: str | None = Field(None, description="MIME type (files only)")


class FileListResponse(BaseModel):
    """Response containing a list of files."""

    files: list[FileMetadata] = Field(..., description="List of files and directories")


class UploadedFileMetadata(BaseModel):
    """Metadata for an uploaded file."""

    name: str = Field(..., description="File name")
    path: str = Field(
        ...,
        description="Path relative to conversation logdir (e.g. 'attachments/filename'). "
        "Use with GET /api/v2/conversations/{id}/files/<path> to retrieve the file.",
    )
    type: Literal["file", "directory"] = Field(..., description="File type")
    size: int = Field(..., description="File size in bytes")
    modified: str = Field(..., description="Last modified timestamp (ISO format)")
    mime_type: str | None = Field(None, description="MIME type (files only)")


class UploadFileResponse(BaseModel):
    """Response for file upload."""

    files: list[UploadedFileMetadata] = Field(..., description="List of uploaded files")


class FilePreviewResponse(BaseModel):
    """Response for file preview."""

    type: Literal["text", "binary"] = Field(..., description="Preview type")
    content: str | None = Field(None, description="File content (text files only)")
    metadata: FileMetadata | None = Field(
        None, description="File metadata (binary files)"
    )


@dataclass
class WorkspaceFile:
    """Represents a file or directory in the workspace."""

    path: Path
    workspace: Path

    @property
    def is_dir(self) -> bool:
        return self.path.is_dir()

    @property
    def is_hidden(self) -> bool:
        """Check if file/directory is hidden."""
        return self.path.name.startswith(".")

    @property
    def relative_path(self) -> str:
        """Get path relative to workspace."""
        return str(self.path.relative_to(self.workspace))

    @property
    def mime_type(self) -> str | None:
        """Get MIME type of file."""
        if self.is_dir:
            return None
        return _guess_mime_type(self.path)

    @property
    def is_text(self) -> bool:
        """Check if file is a text file."""
        try:
            with open(self.path, "rb") as f:
                return _is_text_stream(f, self.mime_type)
        except OSError:
            return False

    def to_dict(self, stat: os.stat_result | None = None) -> FileType:
        """Convert to dictionary representation.

        Pass ``stat`` (e.g. ``os.fstat`` of an already-open handle) to describe
        that file instead of re-resolving ``self.path`` by name.
        """
        if stat is None:
            stat = self.path.stat()
        is_dir = S_ISDIR(stat.st_mode)
        return {
            "name": self.path.name,
            "path": self.relative_path,
            "type": "directory" if is_dir else "file",
            "size": stat.st_size,
            "modified": datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc
            ).isoformat(),
            # Guess from the name only: that needs no by-name stat of
            # ``self.path``, so the metadata describes the opened handle even
            # if the path was swapped after containment was checked.
            "mime_type": None if is_dir else _guess_mime_type(self.path.name),
        }


# Errnos that mean "the file changed under us" rather than a server fault.
# Anything else (EACCES, EMFILE, EIO, ...) is a real error and must not be
# reported as a missing file.
# ``O_NOFOLLOW`` on a symlink reports ELOOP on Linux/macOS, EMLINK on FreeBSD
# and EFTYPE on NetBSD.
_SWAP_ERRNOS = frozenset(
    {errno.ELOOP, errno.ENOTDIR, errno.ENOENT, errno.EMLINK}
    | ({errno.EFTYPE} if hasattr(errno, "EFTYPE") else set())
)


# Directory handles only need to be walked through, not listed. O_PATH (Linux),
# O_SEARCH or O_EXEC (where Python exposes them) keep that working for
# search-only (``--x``) directories; plain O_RDONLY would need read permission
# on every component and break files that used to open. Where none exists
# (macOS) the walk falls back to O_RDONLY and such directories are not served.
_SEARCH_ONLY_DIR_FLAG = (
    getattr(os, "O_PATH", 0) or getattr(os, "O_SEARCH", 0) or getattr(os, "O_EXEC", 0)
)
_DIR_OPEN_FLAGS = (
    (_SEARCH_ONLY_DIR_FLAG or os.O_RDONLY)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)


@dataclass(frozen=True)
class _ConversationDirs:
    """The paths a file endpoint needs from a conversation."""

    logdir: Path

    @property
    def workspace(self) -> Path:
        return workspace_for_logdir(self.logdir)


def _find_conversation(conversation_id: str) -> _ConversationDirs:
    """Locate a conversation as ``LogManager.load(id, lock=False)`` would.

    The file endpoints only need the log and workspace directories, so this
    skips parsing every message of the transcript and its branches. Raises
    ``FileNotFoundError`` when the main transcript is missing, as ``load`` does.
    """
    logdir = get_logs_dir() / conversation_id
    logfile = logdir / "conversation.jsonl"
    if not logfile.exists():
        raise FileNotFoundError(f"Could not find logfile {logfile}")
    return _ConversationDirs(logdir.resolve())


def _raise_swapped(path: Path, e: OSError) -> NoReturn:
    """Re-raise a swapped-component error as FileNotFoundError, keep real faults."""
    if e.errno not in _SWAP_ERRNOS:
        raise e
    raise FileNotFoundError(path) from e


def _open_beneath(root: Path, path: Path) -> BinaryIO | None:
    """Open ``path`` (already resolved inside ``root``) without following symlinks.

    ``safe_workspace_path`` resolves symlinks and checks containment, but the
    file is opened later. Anything that can write into the workspace could swap
    a component for a symlink in between (check/use race) and make the server
    read a file outside it. ``path`` is symlink-free when checked, so each
    component is opened with ``O_NOFOLLOW`` relative to its parent's fd: a
    symlink found now is a swap and raises ``FileNotFoundError``, as does
    anything that is not a regular file (a FIFO swapped in would block the
    worker), or a ``path`` outside ``root``. Returns None only where the
    platform lacks ``dir_fd``/``O_NOFOLLOW``; the caller then opens by path.
    """
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
        return None
    real_root = root.resolve()
    try:
        parts = path.relative_to(real_root).parts
    except ValueError:
        raise FileNotFoundError(path) from None  # never fall back outside root
    if not parts:
        raise FileNotFoundError(path)
    try:
        # ``real_root`` is fully resolved, so no component is a symlink. Open
        # the final component with O_NOFOLLOW: if the root itself was swapped
        # for a symlink after ``resolve()``, this is the swap, not the checked
        # directory, and must not become the base for the walk below.
        dir_fd = os.open(real_root, _DIR_OPEN_FLAGS)
    except OSError as e:
        _raise_swapped(path, e)
    try:
        for name in parts[:-1]:
            try:
                next_fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=dir_fd)
            except OSError as e:
                _raise_swapped(path, e)
            os.close(dir_fd)
            dir_fd = next_fd
        try:
            fd = os.open(
                parts[-1],
                os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0),
                dir_fd=dir_fd,
            )
        except OSError as e:
            _raise_swapped(path, e)
    finally:
        os.close(dir_fd)
    if not S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise FileNotFoundError(path)
    return os.fdopen(fd, "rb")


def _open_preview(root: Path, path: Path) -> BinaryIO:
    """Open a file for preview, raising ``FileNotFoundError`` if it is not servable."""
    fobj = _open_beneath(root, path)
    if fobj is not None:
        return fobj
    # Platform without dir_fd/O_NOFOLLOW: no protected open is available.
    if not path.is_file():
        raise FileNotFoundError(path)
    return open(path, "rb")


def _guess_mime_type(path: Path | str) -> str | None:
    """MIME type by name: that of the archive for ``data.csv.gz``, not of the CSV."""
    mime_type, encoding = mimetypes.guess_type(path)
    if encoding:
        return "application/gzip" if encoding == "gzip" else "application/octet-stream"
    return mime_type


def _is_text_stream(fobj: BinaryIO, mime_type: str | None) -> bool:
    """Whether an already-open file looks like text, without reopening it.

    ``WorkspaceFile.is_text`` opens the path by name, which follows a symlink
    swapped in after the containment check and blocks on a FIFO. Sniffing the
    handle the route already opened safely avoids both.
    """
    if mime_type and (mime_type.startswith("text/") or mime_type == "application/json"):
        return True
    try:
        sample = fobj.read(1024)
        # A longer file can go on in the middle of a character.
        ends_here = not fobj.read(1)
        codecs.getincrementaldecoder("utf-8")().decode(sample, final=ends_here)
        return True
    except (UnicodeDecodeError, OSError):
        return False
    finally:
        fobj.seek(0)


def _send_raw(
    path: Path,
    root: Path | None = None,
    fobj: BinaryIO | None = None,
    **kwargs,
) -> flask.Response:
    """Serve a workspace or conversation file as raw bytes, isolated from the API origin.

    These files are written by the agent (or by whatever a tool call fetched),
    so an ``.html`` or ``.svg`` opened from the webui would otherwise run script
    with the server origin's credentials. ``sandbox`` gives the document an
    opaque origin with scripts disabled; images, models and downloads still work.
    PDFs are exempt: browsers refuse to open their PDF viewer in a sandboxed
    document, and that viewer does not run script on the page origin.

    With ``root``, the file is opened through ``_open_beneath`` so a symlink
    swapped in after the containment check is not followed. Pass ``fobj`` to
    serve an already-open handle (e.g. one whose content was just validated)
    instead of reopening the path by name; ownership of the handle moves to
    the response.
    """
    if fobj is None and root is not None:
        fobj = _open_beneath(root, path)
    if fobj is None:
        response = flask.send_file(path, **kwargs)
    else:
        try:
            st = os.fstat(fobj.fileno())
            kwargs.setdefault("download_name", path.name)
            kwargs.setdefault("last_modified", st.st_mtime)
            kwargs.setdefault("etag", f"{st.st_mtime_ns}-{st.st_size}-{st.st_ino}")
            # send_file cannot size a file object, which would drop
            # Content-Length and Range support; apply both from fstat.
            response = flask.send_file(fobj, conditional=False, **kwargs)
            response.content_length = st.st_size
            response.make_conditional(  # in place
                request.environ, accept_ranges=True, complete_length=st.st_size
            )
        except BaseException:
            fobj.close()
            raise
    if response.mimetype != "application/pdf":
        response.headers["Content-Security-Policy"] = "sandbox"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


_SERVED_LOGDIR_DIRS = {"attachments", "files", "workspace"}


def _is_internal_logdir_file(path: Path, logdir: Path) -> bool:
    """True for a resolved path inside *logdir* outside the served subtrees."""
    try:
        rel = path.relative_to(logdir.resolve())
    except ValueError:
        return False  # resolved elsewhere (e.g. the symlinked workspace)
    return bool(rel.parts) and rel.parts[0] not in _SERVED_LOGDIR_DIRS


# Files gptme itself keeps at the top of a conversation's log folder.
_LOGDIR_STATE_FILES = {
    "config.toml",
    "conversation.jsonl",
    "lossless.jsonl",
    "prompt-queue.jsonl",
    "prompt-queue-closed",
    "control.jsonl",
    "progress.jsonl",
}
_LOGDIR_STATE_DIRS = {"branches", "branch-archives"}


def _is_logdir_state_file(path: Path, logdir: Path) -> bool:
    """True for gptme's own state in *logdir*: config, log, branches, locks.

    Narrower than `_is_internal_logdir_file`: it leaves ordinary files alone,
    for a conversation whose workspace is its log folder.
    """
    try:
        rel = path.relative_to(logdir.resolve())
    except ValueError:
        return False
    if not rel.parts:
        return False
    # Case-folded: on a case-insensitive filesystem `CONFIG.TOML` is config.toml.
    first = rel.parts[0].casefold()
    if len(rel.parts) == 1:
        return (
            first in _LOGDIR_STATE_FILES
            or first in _LOGDIR_STATE_DIRS
            or (first.startswith(".") and first.endswith(".lock"))
        )
    return first in _LOGDIR_STATE_DIRS


def safe_workspace_path(workspace: Path, path: str | None = None) -> Path:
    """
    Safely resolve a path within a workspace.

    Args:
        workspace: Base workspace path
        path: Optional path relative to workspace

    Returns:
        Resolved absolute path, guaranteed to be within workspace

    Raises:
        ValueError: If path would escape workspace, or if path is too long
    """
    workspace = workspace.resolve()
    if not path:
        return workspace

    # Validate path length to prevent ENAMETOOLONG (OSError 36) crashes
    # NAME_MAX is typically 255 bytes per component on Linux
    for component in path.split("/"):
        if len(component.encode()) > 255:
            raise ValueError(f"Path component too long: '{component[:50]}...'")

    # Also check total path length against PATH_MAX (4096 typical)
    if len(path.encode()) > 4096:
        raise ValueError(f"Path too long ({len(path.encode())} bytes)")

    # Resolve the full path
    # Strict resolution detects symlink loops on every Python version (RuntimeError
    # before 3.13, OSError(ELOOP) after; lax resolve() stops raising on 3.13+).
    # Any other OSError (missing, dangling, unreadable) keeps the lax behaviour.
    target = workspace / path
    try:
        try:
            full_path = target.resolve(strict=True)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise
            full_path = target.resolve()
    except (OSError, RuntimeError) as e:
        raise ValueError(f"Path cannot be resolved: '{path}' ({e})") from e

    # Check if path is within workspace
    if not full_path.is_relative_to(workspace):
        raise ValueError(
            f"Path escapes workspace: '{path}' resolves outside '{workspace}'"
        )

    return full_path


_NAME_MAX = 255  # Maximum encoded attachment basename length.


def allocate_attachment_path(
    attachments_dir: Path, filename: str, reserved_names: set[str] | None = None
) -> Path:
    """Allocate a non-conflicting path inside the attachments directory."""
    reserved_names = reserved_names or set()
    candidate = filename
    candidate_path = attachments_dir / candidate
    if candidate not in reserved_names and not os.path.lexists(candidate_path):
        return candidate_path

    path = Path(filename)
    suffix = "".join(path.suffixes)
    stem = path.name[: -len(suffix)] if suffix else path.name
    # Prefer the full suffix, then the final suffix, then no suffix. A shorter
    # suffix is used only when the longer one cannot fit next to the counter:
    # "a" + ".b"*127 is a legal 255-byte basename whose suffix block is 254
    # bytes, and "a." + "b"*251 leaves no room for a two-digit counter. Dropping
    # the extension merely because a candidate is taken would skip the numbered
    # candidates (e.g. "photo.png" -> "photo-1"), so a taken name advances the
    # counter instead of shortening the suffix.
    suffix_options: list[str] = []
    for option in (suffix, path.suffix, ""):
        if option not in suffix_options:
            suffix_options.append(option)
    for counter in range(1, 10001):
        candidate_suffix = next(
            (
                option
                for option in suffix_options
                if _NAME_MAX - len(f"-{counter}{option}".encode()) >= 1
            ),
            None,
        )
        if candidate_suffix is None:
            break
        tail = f"-{counter}{candidate_suffix}"
        room = _NAME_MAX - len(tail.encode())
        trimmed = stem.encode()[:room].decode(errors="ignore")
        candidate = f"{trimmed}{tail}"
        candidate_path = attachments_dir / candidate
        if candidate not in reserved_names and not os.path.lexists(candidate_path):
            return candidate_path
    raise ValueError(f"Could not allocate unique name for {filename}")


@workspace_api.route("/api/v2/conversations/<string:conversation_id>/workspace-zip")
@require_auth
@api_doc_simple(
    responses={
        200: None,  # application/zip
        400: ErrorResponse,
        404: ErrorResponse,
        413: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["workspace"],
)
def download_zip(conversation_id: str):
    """Download a workspace folder as a ZIP archive.

    ``?path=`` names the folder (default: the workspace itself), ``?root=``
    and ``?show_hidden=`` work as for browsing. Symlinks and special files are
    left out. Above MAX_ZIP_FILES files or MAX_ZIP_BYTES the answer is 413.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        try:
            manager = _find_conversation(conversation_id)
        except FileNotFoundError:
            return flask.jsonify({"error": "Conversation not found"}), 404
        root_param = request.args.get("root", "workspace")
        if root_param not in ("workspace", "attachments"):
            return flask.jsonify(
                {"error": "root must be 'workspace' or 'attachments'"}
            ), 400
        if root_param == "attachments":
            workspace = manager.logdir / "attachments"
            workspace.mkdir(parents=True, exist_ok=True)
        else:
            workspace = manager.workspace
        if not workspace.is_dir():
            return flask.jsonify({"error": "Workspace not found"}), 404

        folder = safe_workspace_path(workspace, request.args.get("path") or None)
        if not folder.is_dir():
            return flask.jsonify({"error": "Folder not found"}), 404
        show_hidden = request.args.get("show_hidden", "").lower() == "true"

        def too_much():
            return flask.jsonify(
                {
                    "error": (
                        f"This folder has more than {MAX_ZIP_FILES} files or "
                        f"{MAX_ZIP_BYTES // (1024 * 1024)} MB, too much for one "
                        "ZIP. Open a smaller folder and download that."
                    )
                }
            ), 413

        def unlistable(e: OSError):
            # os.walk skips such a folder without a word; only a removed one may go.
            if not isinstance(e, FileNotFoundError | NotADirectoryError):
                raise e

        files: list[Path] = []
        total = 0
        # os.walk does not descend into symlinked folders.
        for dirpath, dirnames, filenames in os.walk(folder, onerror=unlistable):
            if not show_hidden:
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            dirnames.sort()
            for name in sorted(filenames):
                if not show_hidden and name.startswith("."):
                    continue
                fp = Path(dirpath) / name
                try:
                    st = fp.lstat()
                except (FileNotFoundError, NotADirectoryError):  # removed since
                    continue
                if not S_ISREG(st.st_mode):
                    continue
                files.append(fp)
                total += st.st_size
                if len(files) > MAX_ZIP_FILES or total > MAX_ZIP_BYTES:
                    return too_much()

        buf = tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024)
        written = 0
        try:
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for fp in files:
                    try:
                        # Without following symlinks: a file swapped since the walk is skipped.
                        fobj = _open_preview(workspace, fp)
                    except FileNotFoundError:
                        continue
                    st = os.fstat(fobj.fileno())
                    # The file's own date (ZIP DOS timestamps span 1980..2107).
                    stamp = min(
                        max(time.localtime(st.st_mtime)[:6], (1980, 1, 1, 0, 0, 0)),
                        (2107, 12, 31, 23, 59, 58),
                    )
                    info = zipfile.ZipInfo(fp.relative_to(folder).as_posix(), stamp)
                    info.compress_type = zipfile.ZIP_DEFLATED
                    with fobj, zf.open(info, "w", force_zip64=True) as out:
                        # Count again while copying: a file may grow after the walk.
                        while chunk := fobj.read(1024 * 1024):
                            written += len(chunk)
                            if written > MAX_ZIP_BYTES:
                                raise _ZipTooLarge
                            out.write(chunk)
        except _ZipTooLarge:
            buf.close()
            return too_much()
        buf.seek(0)
        name = folder.name if folder != workspace.resolve() else root_param
        response = flask.send_file(
            buf,
            mimetype="application/zip",
            as_attachment=True,
            download_name=f"{name}.zip",
        )
        response.headers["Content-Security-Policy"] = "sandbox"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400
    except FileNotFoundError:
        return flask.jsonify({"error": "Folder not found"}), 404
    except OSError as e:
        if e.errno == errno.ENAMETOOLONG:
            return flask.jsonify({"error": str(e)}), 400
        logger.exception("Error zipping folder")
        return flask.jsonify(
            {"error": "Something in this folder can't be read, so there is no ZIP."}
        ), 500
    except Exception as e:
        logger.exception("Error zipping folder")
        return server_error(e)


def list_directory(
    path: Path, workspace: Path, show_hidden: bool = False
) -> list[FileType]:
    """
    List contents of a directory.

    Args:
        path: Directory path to list
        workspace: Base workspace path
        show_hidden: Whether to include hidden files

    Returns:
        List of file metadata
    """
    if not path.is_dir():
        raise ValueError(f"Path is not a directory: {path}")

    files = []
    for item in path.iterdir():
        wfile = WorkspaceFile(item, workspace)
        if not show_hidden and wfile.is_hidden:
            continue
        try:
            files.append(wfile.to_dict())
        except OSError:
            # Dangling (ENOENT), looping (ELOOP) or unreadable (EACCES) symlinks:
            # skip the entry instead of failing the whole listing.
            continue

    return sorted(files, key=lambda f: (f["type"] == "file", f["name"].lower()))


class ServerDirectoryResponse(BaseModel):
    """The folder the server was started in."""

    path: str | None = Field(
        None,
        description="Absolute path, or null when there is none worth offering: the filesystem root (e.g. an app started by the desktop) or a folder that no longer exists.",
    )


@workspace_api.route("/api/v2/server/directory")
@require_auth
@api_doc_simple(
    responses={200: ServerDirectoryResponse, 401: ErrorResponse}, tags=["workspace"]
)
def server_directory():
    """Get the folder the server was started in.

    New conversations don't work there unless the client asks for it: without an
    explicit workspace they get an empty folder of their own ("@log"). Clients use
    this path to offer the folder as a choice. It needs authentication, unlike
    ``/api/v2``, because the path tells about the machine.
    """
    path = INITIAL_WORKING_DIRECTORY
    usable = path != Path(path.anchor) and path.is_dir()
    return flask.jsonify({"path": str(path) if usable else None})


@workspace_api.route("/api/v2/conversations/<string:conversation_id>/workspace")
@workspace_api.route(
    "/api/v2/conversations/<string:conversation_id>/workspace/<path:subpath>"
)
@workspace_api.route(
    "/api/v2/conversations/<string:conversation_id>/attachments/<path:subpath>",
    defaults={"root": "attachments"},
    endpoint="browse_attachments",
)
@require_auth
@api_doc_simple(
    responses={
        200: FileMetadata,
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    parameters=[
        {
            "name": "show_hidden",
            "in": "query",
            "schema": {"type": "boolean", "default": False},
            "description": "Whether to include hidden files and directories",
        },
        {
            "name": "root",
            "in": "query",
            "schema": {
                "type": "string",
                "enum": ["workspace", "attachments"],
                "default": "workspace",
            },
            "description": (
                "Root directory for /workspace: 'workspace' (default) or "
                "'attachments' (uploaded files). The /attachments path always "
                "uses the attachments root regardless of this parameter."
            ),
        },
    ],
    tags=["workspace"],
)
def browse_workspace(
    conversation_id: str, subpath: str | None = None, root: str | None = None
):
    """Browse workspace directory.

    List contents of a conversation's workspace directory.
    Returns file metadata for a single file or directory listing.
    Use ?root=attachments to browse uploaded attachment files instead.
    The /attachments/<path> alias keeps that root in relative resource URLs.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        # Find the conversation to get its workspace
        try:
            manager = _find_conversation(conversation_id)
        except FileNotFoundError:
            return flask.jsonify({"error": "Conversation not found"}), 404

        root_param = root or request.args.get("root", "workspace")
        if root_param not in ("workspace", "attachments"):
            return flask.jsonify(
                {"error": "root must be 'workspace' or 'attachments'"}
            ), 400
        if root_param == "attachments":
            workspace = manager.logdir / "attachments"
            if not workspace.exists():
                workspace.mkdir(parents=True, exist_ok=True)
        else:
            workspace = manager.workspace

        if not workspace.is_dir():
            return flask.jsonify({"error": "Workspace not found"}), 404

        path = safe_workspace_path(workspace, subpath)
        show_hidden = request.args.get("show_hidden", "").lower() == "true"

        if path.is_file():
            # Serve 3D model files as raw bytes so that model-viewer can use
            # the file's natural URL as the base for relative URI resolution
            # (e.g. sibling buffers and textures referenced by .gltf files).
            ext = path.suffix.lower()
            if ext in _MODEL3D_MIME:
                return _send_raw(path, workspace, mimetype=_MODEL3D_MIME[ext])
            # Also serve images and binary buffers (.bin) as raw bytes.
            # model-viewer resolves glTF sibling assets (textures, geometry
            # buffers) via relative URIs against the model's workspace URL,
            # so they must return bytes here, not JSON metadata.
            mime = _guess_mime_type(path.name)
            if mime and mime.startswith("image/"):
                return _send_raw(path, workspace, mimetype=mime)
            if ext == ".bin":
                return _send_raw(path, workspace, mimetype="application/octet-stream")
            # Return single file metadata for other files
            return flask.jsonify(WorkspaceFile(path, workspace).to_dict())
        if not path.exists():
            return flask.jsonify({"error": "File or directory not found"}), 404
        # Return directory listing
        return flask.jsonify(list_directory(path, workspace, show_hidden))

    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400
    except FileNotFoundError:
        return flask.jsonify({"error": "File not found"}), 404
    except OSError as e:
        if e.errno == errno.ENAMETOOLONG:
            return flask.jsonify({"error": str(e)}), 400
        logger.exception("Error browsing workspace")
        return server_error(e)
    except Exception as e:
        logger.exception("Error browsing workspace")
        return server_error(e)


@workspace_api.route(
    "/api/v2/conversations/<string:conversation_id>/workspace/upload",
    methods=["POST"],
)
@require_auth
@api_doc_simple(
    responses={
        200: UploadFileResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        409: ErrorResponse,
        413: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["workspace"],
)
def upload_files(conversation_id: str):
    """Upload files to conversation attachments.

    Upload one or more files to a conversation's attachments directory
    (<logdir>/attachments/). Accepts multipart/form-data with file fields.
    Uploaded files are intended for the agent to read as context; the agent can
    move them into the workspace if it needs to modify them.
    Returns logdir-relative paths (e.g. ``attachments/filename``) for each
    uploaded file. Retrieve a file via
    ``GET /api/v2/conversations/{id}/files/<path>``.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        try:
            manager = _find_conversation(conversation_id)
        except FileNotFoundError:
            return flask.jsonify({"error": "Conversation not found"}), 404
        attachments_dir = manager.logdir / "attachments"

        if not request.files:
            return flask.jsonify({"error": "No files provided"}), 400

        # Size limit: 50MB per file
        max_size = 50 * 1024 * 1024

        # Collect files from all form field names (MultiDict may have duplicates)
        all_files = []
        for key in request.files:
            all_files.extend(request.files.getlist(key))

        # First pass: validate all files before writing any (prevents partial-upload state)
        validated: list[tuple[str, Path, FileStorage]] = []
        reserved_names: set[str] = set()
        for file in all_files:
            if not file.filename:
                continue

            # Sanitize filename (prevent path traversal via filename)
            filename = Path(file.filename).name.strip()
            if not filename or filename.startswith("."):
                continue

            # A NUL byte cannot be opened, and os.path.lexists reports it as
            # absent, so it would only fail later in the write pass. Reject it
            # as the malformed request it is (400) instead of a 409 conflict.
            if "\x00" in filename:
                return flask.jsonify({"error": "Filename contains a NUL byte"}), 400

            if len(filename.encode()) > _NAME_MAX:
                return flask.jsonify(
                    {"error": f"Filename too long (max {_NAME_MAX} bytes)"}
                ), 400

            # Size is read from the (already spooled) stream, never by loading
            # the file: werkzeug keeps >500 kB parts in a temp file on disk.
            size = uploaded_file_size(file)
            if size > max_size:
                return (
                    flask.jsonify(
                        {
                            "error": f"File '{filename}' exceeds 50MB limit "
                            f"({size / 1024 / 1024:.1f}MB)"
                        }
                    ),
                    413,
                )
            try:
                file_path = allocate_attachment_path(
                    attachments_dir, filename, reserved_names
                )
            except ValueError as e:
                return flask.jsonify({"error": str(e)}), 409
            reserved_names.add(file_path.name)
            validated.append((filename, file_path, file))

        if not validated:
            return flask.jsonify({"error": "No valid files uploaded"}), 400

        # Second pass: write all files (only reached if all files passed validation)
        attachments_dir.mkdir(parents=True, exist_ok=True)
        uploaded: list[FileType] = []
        created: list[Path] = []
        try:
            for index, (filename, file_path, upload) in enumerate(validated):
                # Exclusive creation prevents overwriting an entry created after
                # allocation. Losing that race to a concurrent upload must keep the
                # documented duplicate-rename behaviour, not fail the request, so
                # re-allocate against the names this batch already reserved.
                while True:
                    try:
                        with file_path.open("xb") as fh:
                            created.append(file_path)
                            upload.stream.seek(0)
                            shutil.copyfileobj(upload.stream, fh, 1024 * 1024)
                        break
                    except FileExistsError:
                        file_path = allocate_attachment_path(
                            attachments_dir, filename, reserved_names
                        )
                        reserved_names.add(file_path.name)
                        validated[index] = (filename, file_path, upload)
            # Collect the response metadata inside the try: a stat failure after
            # the writes would otherwise leave the batch half-created, which is
            # the partial-upload state the rollback below exists to prevent.
            for _, file_path, _ in validated:
                stat = file_path.stat()
                uploaded.append(
                    {
                        "name": file_path.name,
                        "path": str(
                            file_path.relative_to(manager.logdir)
                        ),  # logdir-relative: "attachments/filename"
                        "type": "file",
                        "size": stat.st_size,
                        "modified": datetime.fromtimestamp(
                            stat.st_mtime, tz=timezone.utc
                        ).isoformat(),
                        "mime_type": _guess_mime_type(file_path),
                    }
                )
        except ValueError as e:
            # Name exhaustion in the write pass is a conflict, same as in the
            # validation pass; report it as 409 rather than the route's generic 400.
            for created_path in created:
                created_path.unlink(missing_ok=True)
            return flask.jsonify({"error": str(e)}), 409
        except BaseException:
            # Best-effort rollback: remove only files this request created, so a
            # failed batch does not leave earlier files behind for a retry to duplicate.
            for created_path in created:
                created_path.unlink(missing_ok=True)
            raise

        return flask.jsonify({"files": uploaded})

    except FileNotFoundError:
        return flask.jsonify({"error": "File not found"}), 404
    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400
    except HTTPException:
        raise  # e.g. 413 from MAX_CONTENT_LENGTH, raised when request.files is read
    except Exception as e:
        logger.exception("Error uploading files")
        return server_error(e)


@workspace_api.route(
    "/api/v2/conversations/<string:conversation_id>/files/<path:filepath>"
)
@require_auth
@api_doc_simple(
    responses={
        200: None,  # raw file content
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["workspace"],
)
def serve_conversation_file(conversation_id: str, filepath: str):
    """Serve a file from a conversation.

    Serves files from the conversation's workspace or logdir (e.g. attachments/).
    Used by the webui to display images and linked files in messages.

    Looks up files relative to the conversation's logdir first, then workspace.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        try:
            manager = _find_conversation(conversation_id)
        except FileNotFoundError:
            return flask.jsonify({"error": "Conversation not found"}), 404
        logdir = manager.logdir
        workspace = manager.workspace

        # Resolve path against logdir (covers workspace/ and attachments/)
        try:
            path = safe_workspace_path(logdir, filepath)
        except ValueError:
            # `<logdir>/workspace` is normally a symlink to the real workspace,
            # so resolving `workspace/x` through it lands outside the logdir.
            # Retry against the workspace itself with the prefix stripped; a
            # path that also escapes the workspace is a real traversal.
            prefix = "workspace/"
            if not filepath.startswith(prefix):
                return flask.jsonify(
                    {"error": "Path escapes conversation directory"}
                ), 400
            try:
                path = safe_workspace_path(workspace, filepath[len(prefix) :])
            except ValueError:
                return flask.jsonify(
                    {"error": "Path escapes conversation directory"}
                ), 400

        # The logdir also holds config.toml (per-conversation MCP secrets that
        # the config API masks), the conversation log and lock files. Only the
        # attachment and snapshot subtrees are meant to be served from it.
        if _is_internal_logdir_file(path, logdir) or not path.exists():
            # Fallback: try workspace-relative (for backwards compat)
            try:
                path = safe_workspace_path(workspace, filepath)
            except ValueError:
                # filepath is valid within logdir but escapes workspace
                # (unusual config); fall through to 404
                pass
            # The logdir can be the workspace (no `workspace` link in it):
            # then serve its ordinary files, but never gptme's own state.
            # With a separate workspace, only the served subtrees stay open.
            refuse = (
                _is_logdir_state_file
                if workspace.resolve() == logdir.resolve()
                else _is_internal_logdir_file
            )
            if refuse(path, logdir):
                return flask.jsonify({"error": "File not found"}), 404

        # An attachment snapshot is stored under its attach-time suffix, which
        # for a symlinked file differs from the suffix of the path clients see.
        if not path.is_file() and (
            snapshot := re.fullmatch(r"files/([0-9a-f]+)(\.\w+)?", filepath)
        ):
            if stored := get_stored_path(
                logdir.resolve(), snapshot[1], snapshot[2] or ""
            ):
                path = stored

        if not path.is_file():
            return flask.jsonify({"error": "File not found"}), 404

        mime_type = _guess_mime_type(path) or "application/octet-stream"
        serve_root = next(
            (r for r in (logdir, workspace) if path.is_relative_to(r.resolve())),
            None,
        )
        if serve_root is None:
            return flask.jsonify({"error": "File not found"}), 404
        return _send_raw(path, serve_root, mimetype=mime_type)

    except FileNotFoundError:
        return flask.jsonify({"error": "File not found"}), 404
    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400
    except OSError as e:
        if e.errno == errno.ENAMETOOLONG:
            return flask.jsonify({"error": str(e)}), 400
        logger.exception("Error serving conversation file")
        return server_error(e)
    except Exception as e:
        logger.exception("Error serving conversation file")
        return server_error(e)


@workspace_api.route(
    "/api/v2/conversations/<string:conversation_id>/workspace/<path:filepath>/preview"
)
@require_auth
@api_doc_simple(
    responses={
        200: FilePreviewResponse,
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["workspace"],
)
def preview_file(conversation_id: str, filepath: str):
    """Preview workspace file.

    Get a preview of a file in the conversation's workspace.

    Currently supports:
    - Text files: returned as JSON with content
    - Images, PDF, sound and film: returned as bytes with their MIME type
    - Binary files: returns metadata only
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        # Find the conversation to get its workspace
        try:
            manager = _find_conversation(conversation_id)
        except FileNotFoundError:
            return flask.jsonify({"error": "Conversation not found"}), 404
        root_param = flask.request.args.get("root", "workspace")
        if root_param not in ("workspace", "attachments"):
            return flask.jsonify(
                {"error": "root must be 'workspace' or 'attachments'"}
            ), 400
        if root_param == "attachments":
            workspace = manager.logdir / "attachments"
            workspace.mkdir(parents=True, exist_ok=True)
        else:
            workspace = manager.workspace

        if not workspace.is_dir():
            return flask.jsonify({"error": "Workspace not found"}), 404

        path = safe_workspace_path(workspace, filepath)
        if path.is_dir():  # what is asked for is an entry called "preview" in it
            return browse_workspace(conversation_id, f"{filepath}/preview")

        wfile = WorkspaceFile(path, workspace)
        mime_type = wfile.mime_type

        # glTF is JSON text, so model dispatch must precede text sniffing.
        # Open through _open_preview first: on a platform without dir_fd or
        # O_NOFOLLOW, _send_raw falls back to send_file(), which raises on a
        # directory named e.g. ``scene.gltf`` instead of returning 404.
        ext = path.suffix.lower()
        if ext in _MODEL3D_MIME:
            return _send_raw(
                path,
                workspace,
                fobj=_open_preview(workspace, path),
                mimetype=_MODEL3D_MIME[ext],
            )

        # Before text sniffing: a small uncompressed PDF looks like text.
        if ext in _MEDIA_MIME:
            fobj = _open_preview(workspace, path)
            st = os.fstat(fobj.fileno())
            if st.st_size <= MAX_MEDIA_PREVIEW_BYTES:
                return _send_raw(path, workspace, fobj=fobj, mimetype=_MEDIA_MIME[ext])
            fobj.close()
            return flask.jsonify({"type": "binary", "metadata": wfile.to_dict(st)})

        # Open once, without following symlinks: the text/binary decision and
        # the bytes returned then come from the file that passed containment.
        # A swapped symlink or a FIFO is a 404 instead of an escape or a hang.
        with _open_preview(workspace, path) as fb:
            st = os.fstat(fb.fileno())
            if _is_text_stream(fb, mime_type):
                # Text files — cap preview to avoid OOM on huge files.
                # Read in binary mode so MAX_PREVIEW_BYTES is a hard byte limit,
                # not a character limit (which would be up to 4× larger for UTF-8).
                # ?max_bytes asks for a shorter start ("Show more" asks again).
                limit = MAX_PREVIEW_BYTES
                if (wanted := request.args.get("max_bytes", type=int)) and wanted > 0:
                    limit = min(wanted, MAX_PREVIEW_BYTES)
                raw = fb.read(limit)
                # The limit can fall inside a character: leave that one out.
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                content = decoder.decode(raw, final=st.st_size <= limit)
                resp: dict = {"type": "text", "content": content}
                if st.st_size > limit:
                    resp["truncated"] = True
                    resp["total_size"] = st.st_size
                return flask.jsonify(resp)

        if mime_type and mime_type.startswith("image/"):
            # Images
            return _send_raw(path, workspace, mimetype=mime_type)
        # Binary files - return only metadata
        return flask.jsonify({"type": "binary", "metadata": wfile.to_dict(st)})

    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400
    except FileNotFoundError:
        return flask.jsonify({"error": "File not found"}), 404
    except OSError as e:
        if e.errno == errno.ENAMETOOLONG:
            return flask.jsonify({"error": str(e)}), 400
        logger.exception("Error previewing file")
        return server_error(e)
    except Exception as e:
        logger.exception("Error previewing file")
        return server_error(e)


@workspace_api.route(
    "/api/v2/conversations/<string:conversation_id>/workspace/<path:filepath>/download"
)
@require_auth
@api_doc_simple(
    responses={
        200: None,  # raw file content, not JSON
        400: ErrorResponse,
        404: ErrorResponse,
        500: ErrorResponse,
    },
    tags=["workspace"],
)
def download_file(conversation_id: str, filepath: str):
    """Download workspace file.

    Download raw file content from the conversation's workspace.
    Returns the file with appropriate Content-Type and Content-Disposition
    headers for direct download.
    """
    if error := _validate_conversation_id(conversation_id):
        return error
    try:
        try:
            manager = _find_conversation(conversation_id)
        except FileNotFoundError:
            return flask.jsonify({"error": "Conversation not found"}), 404
        root_param = flask.request.args.get("root", "workspace")
        if root_param not in ("workspace", "attachments"):
            return flask.jsonify(
                {"error": "root must be 'workspace' or 'attachments'"}
            ), 400
        if root_param == "attachments":
            workspace = manager.logdir / "attachments"
            workspace.mkdir(parents=True, exist_ok=True)
        else:
            workspace = manager.workspace

        if not workspace.is_dir():
            return flask.jsonify({"error": "Workspace not found"}), 404

        path = safe_workspace_path(workspace, filepath)
        if path.is_dir():  # what is asked for is an entry called "download" in it
            return browse_workspace(conversation_id, f"{filepath}/download")
        if not path.is_file():
            return flask.jsonify({"error": "File not found"}), 404

        return _send_raw(
            path,
            workspace,
            mimetype=WorkspaceFile(path, workspace).mime_type
            or "application/octet-stream",
            as_attachment=True,
            download_name=path.name,
        )

    except ValueError as e:
        return flask.jsonify({"error": str(e)}), 400
    except FileNotFoundError:
        return flask.jsonify({"error": "File not found"}), 404
    except OSError as e:
        if e.errno == errno.ENAMETOOLONG:
            return flask.jsonify({"error": str(e)}), 400
        logger.exception("Error downloading file")
        return server_error(e)
    except Exception as e:
        logger.exception("Error downloading file")
        return server_error(e)
