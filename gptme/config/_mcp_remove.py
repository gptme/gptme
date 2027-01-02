"""Remove MCP servers from a config file's text."""

from __future__ import annotations

import re

import tomlkit
import tomlkit.exceptions


def cut_mcp_servers(text: str, indexes: list[int], expected: str) -> str | None:
    """Cut these ``[[mcp.servers]]`` blocks out of ``text``, line by line.

    tomlkit counts the comments above a section as part of the block before it, so
    deleting a server there deletes them too. Comments after an empty line stay.
    Returns None if the result doesn't hold the same data as ``expected``.
    """
    lines = text.splitlines(keepends=True)
    header = re.compile(r"\s*\[\[\s*mcp\s*\.\s*servers\s*\]\]")
    subtable = re.compile(r"\s*\[+\s*mcp\s*\.\s*servers\s*\.")
    starts = [i for i, line in enumerate(lines) if header.match(line)]
    for index in reversed(indexes):
        if index >= len(starts):
            return None  # written another way, e.g. servers = [{...}]
        start = end = starts[index]
        end += 1
        while end < len(lines) and (
            subtable.match(lines[end]) or not lines[end].lstrip().startswith("[")
        ):
            end += 1
        # Back over the comments that follow the block, up to its first empty line
        last = end
        while last > start + 1 and lines[last - 1].lstrip()[:1] in ("", "#"):
            last -= 1
        while last < end and lines[last].strip():
            last += 1
        if last < end and (start == 0 or not lines[start - 1].strip()):
            last += 1  # one empty line is enough
        del lines[start:last]
    result = "".join(lines)

    def data(source: str) -> dict:
        parsed = tomlkit.parse(source).unwrap()
        mcp = parsed.get("mcp", {})
        if not mcp.get("servers"):  # an empty list is the same as none
            mcp.pop("servers", None)
        return parsed if mcp else {k: v for k, v in parsed.items() if k != "mcp"}

    try:
        same = data(result) == data(expected)
    except tomlkit.exceptions.TOMLKitError:
        return None
    return result if same else None
