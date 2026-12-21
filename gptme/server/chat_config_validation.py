"""Validation of the ``chat`` section of a conversation config.

Shared by conversation create (PUT) and patch (PATCH) in ``api_v2`` so both
routes apply the same guard before any side effects.
"""

import os
from pathlib import PurePath


def _path_component_len(part: str) -> int:
    """Length of a path component in the unit the host's NAME_MAX limits.

    NTFS limits names to 255 UTF-16 code units; POSIX filesystems to 255 bytes.
    Count POSIX names with the filesystem codec, including surrogateescaped
    bytes. Other lone surrogates still reach the later 400 rather than raising.
    """
    if os.name == "nt":
        return len(part.encode("utf-16-le", errors="surrogatepass")) // 2
    try:
        return len(os.fsencode(part))
    except UnicodeEncodeError:
        return len(part.encode(errors="surrogatepass"))


def _validate_chat_config_types(chat: dict) -> str | None:
    """Reject wrongly typed config.chat fields that would otherwise 500.

    ChatConfig.from_dict also rejects wrong-typed model/tools, but checking
    here first returns a field-specific 400 naming the request field.
    """
    model = chat.get("model")
    if model is not None and not isinstance(model, str):
        return "'config.chat.model' must be a string"
    tools = chat.get("tools")
    if tools is not None and not (
        isinstance(tools, list) and all(isinstance(t, str) for t in tools)
    ):
        return "'config.chat.tools' must be a list of strings"
    return _validate_chat_workspace(chat.get("workspace"))


def _validate_chat_workspace(workspace: object) -> str | None:
    """Reject a workspace value that would break every later path operation."""
    if workspace is None:
        return None
    if (
        not isinstance(workspace, str)
        or "\x00" in workspace
        or len(workspace) > 4096
        # A component over NAME_MAX makes every later stat() raise ENAMETOOLONG,
        # which Path.exists() does not swallow, so prompt building 500s.
        or any(_path_component_len(part) > 255 for part in PurePath(workspace).parts)
    ):
        return "'config.chat.workspace' must be a path string (max 4096 chars, 255 bytes per component)"
    return None
