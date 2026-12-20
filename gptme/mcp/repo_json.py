"""Bounded reads of MCP definitions that a repository controls."""

from __future__ import annotations

import json
import logging
import os
import stat
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

# Real files are a few kB. The limit only has to stop a hostile one.
MAX_REPO_JSON_BYTES = 1 << 20


def read_repo_json(path: Path) -> Any | None:
    """Parse a repository's JSON file, or None if it can't be read safely.

    Never cached: preserving mtime/size must not preserve an old trusted
    definition. Git can carry a symlink, so the path may lead to a device that
    never ends (``/dev/zero``) or a FIFO that blocks on open. Open without
    blocking and check the opened file, so replacing the path in between cannot
    get around the check. Bound the read itself rather than trust its size.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                logger.debug(f"Ignoring {path}: not a regular file")
                return None
            data = f.read(MAX_REPO_JSON_BYTES + 1)
        if len(data) > MAX_REPO_JSON_BYTES:
            logger.debug(f"Ignoring {path}: larger than {MAX_REPO_JSON_BYTES} bytes")
            return None
        return json.loads(data)
    except (OSError, ValueError, RecursionError):
        return None
