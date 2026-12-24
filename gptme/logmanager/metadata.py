"""User-facing conversation metadata stored in a ``metadata.toml`` sidecar.

Holds the fields the webui edits on a conversation (``starred``,
``description``, ``tags``, ``pinned_order``). They are kept out of
``config.toml`` because they describe the conversation, not how the agent
runs, and changing them must not touch the chat config.
"""

from __future__ import annotations

import errno
import os
import stat
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import tomlkit

METADATA_FILENAME = "metadata.toml"

# Limits on what one edit may store: the conversation list serves these fields
# for every conversation. Reads are not limited.
MAX_DESCRIPTION_LENGTH = 10_000
MAX_TAGS = 100
MAX_TAG_LENGTH = 100

# Failures that mean the sidecar exists but cannot be read or parsed. Editing
# must never overwrite it, and callers (the server) should surface them instead
# of crashing.
METADATA_READ_ERRORS = (OSError, ValueError, tomlkit.exceptions.TOMLKitError)


class MetadataUnreadableError(ValueError):
    """An edit could not read the existing sidecar; no write was attempted."""


@dataclass
class ConversationMetadata:
    starred: bool = False
    description: str | None = None
    tags: list[str] = field(default_factory=list)
    pinned_order: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(data: dict[str, Any]) -> ConversationMetadata:
    """Build metadata from a parsed sidecar, ignoring malformed fields."""
    meta = ConversationMetadata()
    if isinstance(data.get("starred"), bool):
        meta.starred = data["starred"]
    if isinstance(data.get("description"), str):
        meta.description = data["description"]
    tags = data.get("tags")
    if isinstance(tags, list):
        meta.tags = [t for t in tags if isinstance(t, str)]
    pinned = data.get("pinned_order")
    if isinstance(pinned, int) and not isinstance(pinned, bool):
        meta.pinned_order = pinned
    return meta


def _load_document(path: Path) -> tuple[tomlkit.TOMLDocument, int | None]:
    """Load the sidecar for editing, with its permission bits.

    A missing sidecar yields an empty document and ``None``; any other read/parse
    failure propagates so an edit cannot overwrite data it could not read.

    Only a regular file is read. A FIFO would block every conversation listing,
    and an edit through a symlink would copy the target's other keys in here.
    """
    try:
        # Checked before the open too: Windows has no O_NOFOLLOW.
        _require_regular(os.lstat(path).st_mode, path)
        fd = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
        )
    except FileNotFoundError:
        return tomlkit.document(), None
    # utf-8-sig: a sidecar saved by a Windows editor starts with a BOM.
    with open(fd, encoding="utf-8-sig") as f:
        mode = os.fstat(fd).st_mode
        _require_regular(mode, path)
        return tomlkit.parse(f.read()), stat.S_IMODE(mode)


def _require_regular(mode: int, path: Path) -> None:
    if not stat.S_ISREG(mode):
        raise OSError(errno.EINVAL, "Metadata sidecar is not a regular file", str(path))


def read_metadata(logdir: Path, *, strict: bool = False) -> ConversationMetadata:
    """Read the sidecar, tolerating unreadable files unless editing with strict=True.

    A missing sidecar always yields defaults; other read/parse failures must
    propagate on the write path so an edit cannot overwrite unreadable data.
    """
    path = logdir / METADATA_FILENAME
    try:
        return _coerce(_load_document(path)[0].unwrap())
    except METADATA_READ_ERRORS:
        if strict:
            raise
        return ConversationMetadata()


def validate_metadata_patch(patch: dict[str, Any]) -> str | None:
    """Return an error message if ``patch`` is not a valid metadata update."""
    allowed = {"starred", "description", "tags", "pinned_order"}
    if unknown := sorted(set(patch) - allowed):
        return f"Unknown metadata field(s): {', '.join(unknown)}"
    if "starred" in patch and not isinstance(patch["starred"], bool | type(None)):
        return "starred must be a boolean or null"
    # Bind the validated values once so the size checks below cannot see an
    # unvalidated type (a numeric description or a non-string tag would raise
    # TypeError in len() instead of returning the 400 message).
    description = patch.get("description")
    if description is not None and not isinstance(description, str):
        return "description must be a string or null"
    tags = patch.get("tags")
    if tags is not None and (
        not isinstance(tags, list) or not all(isinstance(t, str) for t in tags)
    ):
        return "tags must be a list of strings or null"
    if "pinned_order" in patch:
        pinned = patch["pinned_order"]
        if pinned is not None and (
            not isinstance(pinned, int) or isinstance(pinned, bool)
        ):
            return "pinned_order must be an integer or null"
    if description is not None and len(description) > MAX_DESCRIPTION_LENGTH:
        return f"description must be at most {MAX_DESCRIPTION_LENGTH} characters"
    tags = tags or []
    if len(tags) > MAX_TAGS:
        return f"tags must be a list of at most {MAX_TAGS} items"
    if any(len(tag) > MAX_TAG_LENGTH for tag in tags):
        return f"each tag must be at most {MAX_TAG_LENGTH} characters"
    texts = [description, *tags]
    for text in texts:
        if isinstance(text, str):
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                return "description and tags must be valid Unicode text"
    return None


def update_metadata(logdir: Path, patch: dict[str, Any]) -> ConversationMetadata:
    """Apply a validated partial update and write the sidecar atomically.

    Only the fields named in ``patch`` are touched: keys this version does not
    know about (a newer gptme field, or data another tool stored) and fields
    that parse but fail coercion survive an unrelated edit. ``null`` removes a
    field so it reads back as its default.
    """
    if error := validate_metadata_patch(patch):
        raise ValueError(error)
    path = logdir / METADATA_FILENAME
    try:
        doc, mode = _load_document(path)
    except METADATA_READ_ERRORS as exc:
        raise MetadataUnreadableError(str(exc)) from exc
    for key, value in patch.items():
        if value is None:  # TOML has no null; absence means the default
            doc.pop(key, None)
        else:
            doc[key] = value
    # Stage with O_CREAT and 0o666 so the process umask decides a new file's
    # mode, the same policy as config.toml and conversation.jsonl. mkstemp
    # would force 0o600 and leave the sidecar unreadable to group, sync or
    # backup readers after the first edit. An existing file keeps its bits.
    tmp = logdir / f".metadata-{uuid.uuid4().hex}.toml"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(tomlkit.dumps(doc))
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return _coerce(doc.unwrap())
