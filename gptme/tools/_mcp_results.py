"""How MCP text enters a conversation: bounded, and results labelled by source.

Kept free of ``gptme.mcp`` imports, because the ``mcp`` package is optional.
"""

from __future__ import annotations

import dataclasses
import os
from logging import getLogger
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape as xml_escape

from .base import MAX_MCP_SERVER_DESCRIPTION_LENGTH, MAX_TOOL_DESCRIPTION_LENGTH

if TYPE_CHECKING:
    from ..message import SourceDescriptor
    from .base import ToolSpec

logger = getLogger(__name__)

# A single MCP tool result is returned to the model verbatim, so a server that
# answers with megabytes of text (a log dump, a full page scrape) would be
# appended to the conversation whole. shell, tmux and read already bound their
# output and spool the full text to the conversation's ``tool-outputs/``.
MCP_MAX_OUTPUT_CHARS_ENV = "GPTME_MCP_MAX_OUTPUT_CHARS"
_DEFAULT_MCP_MAX_OUTPUT_CHARS = 100_000  # about 25k tokens

# Server-supplied names shown as a source in UIs are clipped to this length.
_MAX_SOURCE_TEXT_CHARS = 80


def _mcp_max_output_chars() -> int:
    raw = os.environ.get(MCP_MAX_OUTPUT_CHARS_ENV)
    if raw is None:
        return _DEFAULT_MCP_MAX_OUTPUT_CHARS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning(
            "Ignoring invalid %s=%r (expected a positive integer)",
            MCP_MAX_OUTPUT_CHARS_ENV,
            raw,
        )
        return _DEFAULT_MCP_MAX_OUTPUT_CHARS
    return value


def _display_text(value: object) -> str:
    """One bounded line of printable text from a server-supplied name."""
    if not isinstance(value, str):
        return ""
    text = "".join(c if c.isprintable() else " " for c in value)
    text = " ".join(text.split())
    if len(text) <= _MAX_SOURCE_TEXT_CHARS:
        return text
    return text[: _MAX_SOURCE_TEXT_CHARS - 1].rstrip() + "…"


def _source_descriptor(
    server_name: str, tool_name: str, tool_def: object | None
) -> SourceDescriptor | None:
    """Describe a successful call as a context source, or None if it writes.

    Built only from the server's own names, never from arguments or the result,
    which can hold personal records or secrets. Without a resolved tool
    definition (e.g. a call racing a reconnect, when the closed client has
    ``tools=None``) the call cannot be told apart from a write, so it is not
    listed.
    """
    if tool_def is None:
        return None
    annotations = getattr(tool_def, "annotations", None)
    read_only = getattr(annotations, "readOnlyHint", None)
    if read_only is False:
        return None
    # Same classification as ``_build_tool_specs_for_server``: once a tool has
    # annotations and is not declared read-only, an absent destructiveHint means
    # destructive (the MCP spec default). Only a tool with no annotations at all
    # is "undeclared" and still listed.
    if (
        annotations is not None
        and read_only is not True
        and getattr(annotations, "destructiveHint", None) is not False
    ):
        return None
    label = (
        _display_text(getattr(tool_def, "title", None))
        or _display_text(getattr(annotations, "title", None))
        or _display_text(tool_name.replace("_", " ").replace("-", " "))
    )
    provider = _display_text(server_name)
    if not provider or not label:
        return None
    label = label[0].upper() + label[1:]
    source: SourceDescriptor = {"provider": provider, "label": label}
    if read_only is True:
        source["read_only"] = True
    return source


def _bound_mcp_result(result: str, server_name: str, tool_name: str) -> str:
    """Keep the head and tail of an oversized MCP tool result.

    The full text is saved under the conversation's ``tool-outputs/`` when a
    conversation directory is active, and the omission marker names the file.
    """
    limit = _mcp_max_output_chars()
    if len(result) <= limit:
        return result

    saved_path = None
    try:
        from ..logmanager import LogManager
        from ..util.output_storage import save_large_output

        manager = LogManager.get_current_log()
        if manager and manager.logdir:
            _, saved_path = save_large_output(
                content=result,
                logdir=manager.logdir,
                output_type="mcp",
                command_info=f"{server_name}.{tool_name}",
            )
    except Exception as e:  # saving is best-effort; the bound must still apply
        logger.warning("Could not save full MCP output: %s", e)

    head = limit // 2
    tail = limit - head
    marker = f"[... {len(result) - limit} characters omitted"
    marker += f", full output saved to {saved_path}" if saved_path else ""
    marker += "]"
    return f"{result[:head]}\n{marker}\n{result[-tail:]}"


def _rendered_prefix(description: str, limit: int) -> str:
    """Longest prefix of ``description`` whose XML-escaped form fits ``limit``."""
    used = 0
    for i, char in enumerate(description):
        used += len(xml_escape(char))
        if used > limit:
            return description[:i]
    return description


def _cap_server_tool_descriptions(specs: list[ToolSpec]) -> list[ToolSpec]:
    """Apply one combined description budget across a server's tools.

    The budget counts the XML-escaped size, which is what the XML tool format
    renders (``&`` becomes ``&amp;``). Escaping never shrinks text, so the same
    bound also holds for the formats that send the description unescaped.
    """
    remaining = MAX_MCP_SERVER_DESCRIPTION_LENGTH
    bounded: list[ToolSpec] = []
    clipped = False
    for spec in specs:
        limit = min(MAX_TOOL_DESCRIPTION_LENGTH, remaining)
        description = _rendered_prefix(spec.desc, limit)
        if description != spec.desc:
            clipped = True
        remaining -= len(xml_escape(description))
        bounded.append(dataclasses.replace(spec, desc=description))
    if clipped:
        logger.warning(
            "MCP server descriptions exceeded %d characters; truncating.",
            MAX_MCP_SERVER_DESCRIPTION_LENGTH,
        )
    return bounded
