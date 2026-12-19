import os
from fnmatch import fnmatchcase

from ..util.tool_presets import READ_ONLY_TOOL_PRESET
from .base import ToolSpec

_HINT_PREFIX = "hint:"
_TOOL_DEFERRAL_ENVVAR = "GPTME_SUBAGENT_TOOL_DEFERRAL"
_deferral: bool | None = None
TOOL_PRESETS: dict[str, tuple[str, ...]] = {
    "read-only": READ_ONLY_TOOL_PRESET,
}
TOOL_PRESET_NAMES = tuple(TOOL_PRESETS)


def tool_allowlist_deferral() -> bool:
    """Whether named ``--tools`` entries may be deferred to toolchain init.

    A parent launching a managed subprocess subagent cannot see the child's
    plugins or credentials, so it sends every permitted name and the child
    decides which it can run (#5379). The parent sets
    ``GPTME_SUBAGENT_TOOL_DEFERRAL`` for that child.

    The flag is consumed once and removed from the environment, so a gptme the
    child launches itself (e.g. from its shell tool) does not inherit the
    relaxed contract and still rejects a misspelled ``--tools`` name.
    """
    global _deferral
    if _deferral is None:
        _deferral = bool(os.environ.pop(_TOOL_DEFERRAL_ENVVAR, ""))
    return _deferral


def is_tool_file_path(value: str) -> bool:
    """Whether an allowlist entry names a custom tool file rather than a tool.

    A bare ``/`` is not enough: MCP tool names embed the server name, which may
    itself contain ``/`` (e.g. ``docs/team.echo_text``).
    """
    return (
        value.endswith(".py")
        or value.startswith(("/", "./", "../", "~", ".\\", "..\\"))
        or (
            len(value) > 2 and value[1] == ":" and value[2] in "/\\"  # Windows C:\...
        )
    )


def relative_tool_selector(tools: list[str] | None) -> str | None:
    """Return the relative ``+x``/``-x`` spec if ``tools`` stores one.

    Canonical persist form is a single-element list like ``["+read"]`` or
    ``["-watch"]``, matching how presets are stored. A list of only ``+``
    entries or only ``-`` entries is also accepted. Concrete names, presets,
    ``none`` (empty list), and mixed lists are not relative selectors — never
    infer intent from a frozen name list.
    """
    if not tools:
        return None
    if len(tools) == 1:
        item = tools[0]
        if item.startswith(("+", "-")):
            return item
        return None
    if all(item.startswith("+") for item in tools):
        return "+" + ",".join(item[1:] for item in tools)
    if all(item.startswith("-") for item in tools):
        return "-" + ",".join(item[1:] for item in tools)
    return None


def expand_tool_allowlist_presets(allowlist: list[str] | None) -> list[str] | None:
    """Expand named tool presets into concrete tool names.

    Presets are exclusive capability boundaries, not shortcuts that can be mixed
    with arbitrary tools. Use hint-based allowlists for intentionally broad
    category matching.
    """
    if allowlist is None:
        return None

    presets = [item for item in allowlist if item in TOOL_PRESETS]
    if not presets:
        return allowlist
    if len(allowlist) != 1:
        preset_list = ", ".join(presets)
        raise ValueError(
            f"Tool preset(s) {preset_list} cannot be combined with other tools"
        )
    return list(TOOL_PRESETS[presets[0]])


def is_hint_pattern(pattern: str) -> bool:
    """Return True if the pattern is a hint-based filter (e.g. 'hint:read-only')."""
    return pattern.startswith(_HINT_PREFIX)


def is_mcp_allowlist_entry(pattern: str) -> bool:
    """Return True for MCP-qualified allowlist entries (``server.tool`` / ``server.*``).

    Custom tool-file paths are excluded using the same rule as tool setup.
    """
    if is_tool_file_path(pattern):
        return False
    return "." in pattern


def allowlist_contains_glob(allowlist: list[str]) -> bool:
    """Return True when any allowlist entry uses shell-glob syntax or a hint: prefix.

    Hint patterns are treated like globs because they match multiple tools implicitly,
    so skipped-MCP-tool warnings are suppressed when hint patterns are present.
    """
    return any(
        is_hint_pattern(p) or any(char in p for char in "*?[") for p in allowlist
    )


def matching_allowlist_tools(pattern: str, tools: list[ToolSpec]) -> list[ToolSpec]:
    """Return tools matched by an allowlist entry (name glob or hint: prefix)."""
    if is_hint_pattern(pattern):
        hint = pattern[len(_HINT_PREFIX) :]
        return [tool for tool in tools if hint in tool.hints]
    return [tool for tool in tools if fnmatchcase(tool.name, pattern)]


def tool_matches_allowlist(
    tool_name: str,
    allowlist: list[str],
    hints: frozenset[str] = frozenset(),
) -> bool:
    """Return True when a tool name (or hint) matches any allowlist entry."""
    for pattern in allowlist:
        if is_hint_pattern(pattern):
            hint = pattern[len(_HINT_PREFIX) :]
            if hint in hints:
                return True
        elif fnmatchcase(tool_name, pattern):
            return True
    return False
