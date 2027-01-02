"""Remove MCP servers without taking the next section's comments with them."""

from __future__ import annotations

from io import StringIO

import tomlkit
import tomlkit.exceptions


def _complete(text: str) -> bool:
    """Whether a prefix ends outside a multiline value, array or inline table."""
    try:
        tomlkit.parse(text)
    except tomlkit.exceptions.ParseError:
        return False
    return True


def _headers(lines: list[str]) -> list[tuple[int, tuple[str, ...], bool]]:
    headers = []
    prefix = ""
    for i, line in enumerate(lines):
        # A header-looking line inside a value is not a section. Let the TOML
        # parser decide both that and the spelling of quoted/dotted keys.
        if line.lstrip().startswith("[") and _complete(prefix):
            section = tomlkit.parse(line).unwrap()
            path = []
            while isinstance(section, dict) and len(section) == 1:
                key, section = next(iter(section.items()))
                path.append(key)
                if isinstance(section, list):
                    section = section[0]
            headers.append((i, tuple(path), line.lstrip().startswith("[[")))
        prefix += line
    return headers


def cut_mcp_servers(text: str, indexes: list[int], expected: str) -> str | None:
    """Cut parsed server sections, keeping comments after an empty separator.

    tomlkit attaches comments above a section to the table before it. Only use
    source boundaries confirmed by its parser, and require exact data equality
    with its ordinary removal (including an explicit empty ``servers`` list).
    """
    # Unlike str.splitlines(), TOML does not end comments at U+2028/U+0085.
    lines = StringIO(text).readlines()
    headers = _headers(lines)
    starts = [i for i, path, aot in headers if path == ("mcp", "servers") and aot]
    for index in reversed(indexes):
        if index >= len(starts):
            return None  # written another way, e.g. servers = [{...}]
        start = starts[index]
        end = next(
            (
                i
                for i, path, _ in headers
                if i > start and not (path[:2] == ("mcp", "servers") and len(path) > 2)
            ),
            len(lines),
        )
        # Keep the next section's leading comments, not comments inside a value
        # whose final line happens to start with '#'.
        last = end
        while last > start and (
            not lines[last - 1].strip() or lines[last - 1].lstrip().startswith("#")
        ):
            if not _complete("".join(lines[: last - 1])):
                break
            last -= 1
        while last < end and lines[last].strip():
            last += 1
        if last < end and (start == 0 or not lines[start - 1].strip()):
            last += 1  # one empty line is enough
        del lines[start:last]
    result = "".join(lines)
    try:
        doc = tomlkit.parse(result)
        wanted = tomlkit.parse(expected).unwrap()
        if wanted.get("mcp", {}).get("servers") == []:
            # Insert before the existing table's values, not after its trailing
            # comments (which can introduce the next section). Without an
            # explicit table, use a root dotted key, compatible with other
            # dotted mcp settings as well as implicit tables.
            for i, path, aot in _headers(lines):
                if path == ("mcp",) and not aot:
                    lines.insert(i + 1, "servers = []\n")
                    break
            else:
                lines.insert(0, "mcp.servers = []\n")
            result = "".join(lines)
            doc = tomlkit.parse(result)
        if doc.unwrap() == wanted:
            return result
    except tomlkit.exceptions.ParseError:
        pass
    return None
