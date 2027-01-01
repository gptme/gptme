"""Log why an MCP server could not be used, with a pointer to ``mcp test``."""

from __future__ import annotations

import shlex
from builtins import BaseExceptionGroup
from typing import TYPE_CHECKING

from .imports import needs_scrub, scrub_error

if TYPE_CHECKING:
    from logging import Logger

    from ..config import Config, MCPServerConfig


def log_server_failure(
    logger: Logger,
    server: MCPServerConfig,
    error: BaseException,
    connected: bool,
    from_config_files: bool,
    config: Config,
) -> None:
    """Log one error line for a server that failed, scrubbed if it was imported.

    ``from_config_files`` is False when the caller passed the servers itself.
    ``mcp test`` reads the config files, so it does not know a server that a
    protocol host or only this conversation supplied. It can also only explain
    a failed connection, not what came after it. Where it can't help, the error
    keeps its traceback.
    """
    name = server.name
    chat_mcp = config.chat.mcp if config.chat else None
    hint = (
        from_config_files
        and not connected
        and not (chat_mcp and any(s.name == name for s in chat_mcp.servers))
    )
    logger.error(
        "Failed to %s MCP server %s: %s%s",
        "load the tools of" if connected else "connect to",
        name,
        scrub_error(error, name) or type(error).__name__,
        f". To see why, run: gptme-util mcp test {shlex.quote(name)}" if hint else "",
        exc_info=not hint and not needs_scrub(name),
    )
    if hint:  # otherwise the error above has the traceback
        logger.debug("MCP connection failure", exc_info=not needs_scrub(name))


def leaf_errors(error: BaseException) -> list[BaseException]:
    """The single errors inside an exception group, or the error itself."""
    if isinstance(error, BaseExceptionGroup):
        return [leaf for sub in error.exceptions for leaf in leaf_errors(sub)]
    return [error]
