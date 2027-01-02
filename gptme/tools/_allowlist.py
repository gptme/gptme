import os
from collections.abc import Iterable
from fnmatch import fnmatchcase
from pathlib import Path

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


def excludes_complete(spec: str | None) -> bool:
    """Whether a ``-...`` spec names ``complete``, so no mode may add it back."""
    if not spec or not spec.startswith("-"):
        return False
    return "complete" in {tool.strip() for tool in spec[1:].split(",")}


def relative_tool_selector(tools: list[str] | None) -> str | None:
    """Return the relative ``+x``/``-x`` spec if ``tools`` stores one.

    The stored form is a single-element list like ``["+read"]`` or
    ``["-shell,watch"]``, matching how presets are stored. A list with one entry
    per tool is accepted too. ``None`` means the list has no signs: concrete
    names, presets or ``none`` (empty list), which are never relative.

    Raises:
        ValueError: when the signs contradict each other. Such a list is neither
            relative nor a list of names, so it must not pass for either.
    """
    signs = {item[0] for item in tools or [] if item.startswith(("+", "-"))}
    if not tools or not signs:
        return None
    prefix = "+" if "+" in signs else "-"
    parts = [part.strip() for item in tools for part in item.split(",")]
    # ``-a,+b`` is how a ``-`` spec spells an addition, so only ``+`` lists can
    # contradict themselves: a ``-x`` part has no business next to ``+x`` items.
    if prefix == "+" and any(part.startswith("-") for part in parts):
        raise ValueError(
            "Cannot mix '+tool' (additive) and '-tool' (exclusion) syntax "
            f"in tool selection {tools!r}"
        )
    if any(part.lstrip("+-").strip().lower() == "none" for part in parts):
        raise ValueError(
            f"'none' must be used alone without a '+' or '-' prefix in {tools!r}"
        )
    if prefix == "+":
        # A bare entry joins an additive list, as in ``--tools +read,subagent``:
        # the web UI appends the tool a user adds to the saved ``["+read"]``.
        return "+" + ",".join(part.removeprefix("+") for part in parts)
    # In an exclusion list a bare entry is an addition too: the web UI appends the
    # tool a user adds to the saved ``["-watch"]``. ``--tools`` still refuses the
    # mix (see ``parse_tool_specs``), as there it is a typo as often as a choice.
    # The spec spells additions ``+name`` inside the ``-`` spec (``-watch,+subagent``),
    # which is also how a saved selector reads back after a resume.
    excluded: list[str] = []
    added: list[str] = []
    for item in tools:
        item_parts = [part.strip() for part in item.split(",") if part.strip()]
        if item.startswith("-"):
            for part in item_parts:
                if part.startswith("+"):
                    added.append(part.removeprefix("+"))
                else:
                    excluded.append(part.removeprefix("-"))
        else:
            added.extend(item_parts)
    return "-" + ",".join([*excluded, *(f"+{name}" for name in added)])


def relative_spec_additions(spec: str) -> tuple[str, ...]:
    """The tools a ``+x``/``-x`` spec adds to the defaults.

    All names of ``+a,b``; only the ``+c`` parts of ``-a,+c``. Other specs add none.
    """
    if not spec.startswith(("+", "-")):
        return ()
    parts = [part.strip() for part in spec[1:].split(",") if part.strip()]
    if spec.startswith("+"):
        return tuple(parts)
    return tuple(part[1:] for part in parts if part.startswith("+"))


def relative_spec_exclusions(spec: str) -> tuple[str, ...]:
    """The tools a ``-a,+c`` spec removes from the defaults; none for ``+x``."""
    if not spec.startswith("-"):
        return ()
    parts = [part.strip() for part in spec[1:].split(",") if part.strip()]
    return tuple(part for part in parts if not part.startswith("+"))


def canonicalize_relative_spec(spec: str) -> str:
    """Make file-path entries in a ``+x``/``-x`` spec absolute.

    Resume re-resolves the saved spec against the then-current cwd, so a
    relative ``+./mytool.py`` would miss the file. Named tools are unchanged.
    """
    if not spec.startswith(("+", "-")):
        return spec
    prefix = spec[0]
    parts = [p.strip() for p in spec[1:].split(",") if p.strip()]
    canonical = []
    for part in parts:
        # ``-a,+./tool.py``: the ``+`` marks an addition, the path follows it.
        sign = "+" if prefix == "-" and part.startswith("+") else ""
        name = part.removeprefix(sign)
        if is_tool_file_path(name):
            name = str(Path(name).expanduser().resolve())
        canonical.append(sign + name)
    return prefix + ",".join(canonical)


def parse_tool_specs(specs: Iterable[str]) -> str | None:
    """Parse ``--tools`` / ``TOOL_ALLOWLIST`` values into the internal spec string.

    Each spec may itself be comma-separated. Returns ``None`` (use defaults),
    ``""`` (``none``: disable all tools), ``"+a,b"`` (add to defaults),
    ``"-a,b"`` (remove from defaults) or ``"a,b"`` (exact list). Every name in
    ``+``/``-`` mode carries its own prefix, which is stripped here.

    Raises:
        ValueError: on ``none`` combined with other tools, mixed ``+``/``-``
            syntax, bare names mixed with ``-`` exclusions, or an excluded preset.
    """
    tools_list = [t.strip() for spec in specs for t in spec.split(",") if t.strip()]

    if any(
        t.startswith(("+", "-")) and t[1:].strip().lower() == "none" for t in tools_list
    ):
        raise ValueError("'none' must be used alone without a '+' or '-' prefix")

    if any(t.lower() == "none" for t in tools_list):
        non_none = [t for t in tools_list if t.lower() != "none"]
        if non_none:
            raise ValueError(
                f"Cannot combine 'none' with other tools: {', '.join(non_none)}"
            )
        return ""

    additive_mode = any(t.startswith("+") for t in tools_list)
    exclusion_mode = any(t.startswith("-") for t in tools_list)
    if additive_mode and exclusion_mode:
        raise ValueError(
            "Cannot mix '+tool' (additive) and '-tool' (exclusion) syntax. "
            "Use one or the other."
        )

    if additive_mode:
        additional_tools = [t for t in (t.removeprefix("+") for t in tools_list) if t]
        # Just '+' means use defaults
        return "+" + ",".join(additional_tools) if additional_tools else None

    if exclusion_mode:
        # Bare tool names mixed with '-' exclusion tools is ambiguous
        bare_tools = [t for t in tools_list if not t.startswith("-")]
        if bare_tools:
            raise ValueError(
                f"Cannot mix bare tool names ({', '.join(bare_tools)}) with '-tool' exclusion syntax. "
                "Prefix all tools with '-' to exclude them."
            )
        excluded_tools = [t for t in (t.removeprefix("-") for t in tools_list) if t]
        reject_excluded_presets(excluded_tools)
        return "-" + ",".join(excluded_tools) if excluded_tools else None

    return ",".join(tools_list) if tools_list else None


def reject_excluded_presets(excluded: list[str]) -> None:
    """Refuse ``-read-only``: a preset is no default tool, so it would remove nothing."""
    if presets := [t for t in excluded if t in TOOL_PRESETS]:
        raise ValueError(
            f"Cannot exclude preset name '{presets[0]}' with '-' syntax. "
            f"Presets select an exclusive tool boundary — use "
            f"'{presets[0]}' without the '-' to select one."
        )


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


def apply_spec_to_profile_tools(spec: str | None, profile_tools: list[str]) -> str:
    """Resolve a ``+a``/``-a`` spec against a profile's tools.

    Raises:
        ValueError: if the profile's list is invalid, or an exclusion cannot be
            applied without a surviving selector potentially re-adding the tool.
    """
    # Returning '' for an empty profile means no tools, not defaults (None).
    base = parse_tool_specs(profile_tools) or ""
    # parse_tool_specs deliberately treats a bare '+' as a no-op.
    if spec is None:
        return base
    added = relative_spec_additions(spec)
    excluded = relative_spec_exclusions(spec)
    if base.startswith(("+", "-")):
        return _compose_relative_tool_specs(base, spec)
    names = expand_tool_allowlist_presets(base.split(",") if base else []) or []
    # Names only: a pattern such as "p*" in the profile would keep loading the tool
    # 'complete' is mode-added even when the profile does not name it.
    if absent := [t for t in excluded if t not in names and t != "complete"]:
        raise ValueError(
            f"Cannot exclude {', '.join(absent)}: not in the profile's tools "
            f"({', '.join(names) or 'none'})"
        )
    tools = [tool for tool in names if tool not in excluded]
    tools += [tool for tool in added if tool not in tools]
    _reject_overlapping_profile_exclusions(tools, excluded)
    return ",".join(tools)


def _compose_relative_tool_specs(
    base: str, spec: str, *, patterns_override: bool = False
) -> str:
    """Compose two default-relative selectors, with the CLI winning conflicts.

    A base exclusion yields to a CLI addition of its exact name; with
    ``patterns_override`` also to a pattern that matches it. A profile keeps
    refusing that pattern, so only a configured setting passes the option.

    In the stored single-string syntax, ``-shell,save`` excludes both names;
    only an explicit plus (``-shell,+save``) adds save. This is not the CLI
    parser's input syntax, which requires a sign on every exclusion.
    """
    added = relative_spec_additions(spec)
    excluded = relative_spec_exclusions(spec)
    out = [
        t
        for t in relative_spec_exclusions(base)
        if t not in added
        and not (patterns_override and any(fnmatchcase(t, a) for a in added))
    ]
    out += [t for t in excluded if t not in out]
    extra = [t for t in relative_spec_additions(base) if t not in excluded]
    extra += [t for t in added if t not in extra]
    _reject_overlapping_profile_exclusions(extra, out)
    if not out:
        return "+" + ",".join(extra)
    return "-" + ",".join([*out, *(f"+{t}" for t in extra)])


def apply_spec_to_configured_tools(spec: str, configured: str) -> str:
    """Resolve a ``+a``/``-a`` spec against a configured ``TOOL_ALLOWLIST`` value.

    Like :func:`apply_spec_to_profile_tools`, but an excluded tool that the list
    doesn't have is no error, as with an exclusion from the defaults.
    A relative setting is composed by the shared relative-selector helper:
    ``-shell`` with ``+save`` becomes ``-shell,+save``, the saved-selector syntax
    that ``relative_tool_selector`` and the resolver read on resume.

    Raises:
        ValueError: if the value is invalid, or a pattern in it may still match an
            excluded tool.
    """
    if any(
        any(char in name for char in "*?[") for name in relative_spec_exclusions(spec)
    ):
        raise ValueError("Exclusions must name tools exactly, not patterns")
    if any(part.strip() for part in configured.split(",")):
        base = parse_tool_specs([configured])
        if base is None:
            return spec  # a lone sign: the defaults
    else:
        base = ""  # only separators: no tools
    if not base.startswith(("+", "-")):
        names = expand_tool_allowlist_presets(base.split(",") if base else []) or []
        excluded = relative_spec_exclusions(spec)
        kept = [name for name in names if name not in excluded]
        kept += [t for t in relative_spec_additions(spec) if t not in kept]
        _reject_overlapping_profile_exclusions(kept, excluded)
        return ",".join(kept)
    return _compose_relative_tool_specs(base, spec, patterns_override=True)


def apply_spec_to_saved_tools(spec: str, saved: list[str]) -> str:
    """Resolve a ``+a``/``-a`` spec against a conversation's saved tools.

    The saved list is the base the flag changes, exactly as a configured
    ``TOOL_ALLOWLIST`` is for a new conversation: an exact list, a preset
    or ``none`` (``[]``) yields a concrete list, and a saved relative
    selector composes with the flag. An excluded tool the list doesn't
    have is no error, as with an exclusion from the defaults.

    Raises:
        ValueError: if the saved selector is invalid, or a pattern in the
            list may still match an excluded tool.
    """
    if any(
        any(char in name for char in "*?[") for name in relative_spec_exclusions(spec)
    ):
        raise ValueError("Exclusions must name tools exactly, not patterns")
    if base := relative_tool_selector(saved):
        return _compose_relative_tool_specs(base, spec, patterns_override=True)
    names = expand_tool_allowlist_presets(saved) or []
    excluded = relative_spec_exclusions(spec)
    kept = [name for name in names if name not in excluded]
    kept += [t for t in relative_spec_additions(spec) if t not in kept]
    _reject_overlapping_profile_exclusions(kept, excluded)
    return ",".join(kept)


def _reject_overlapping_profile_exclusions(
    selectors: list[str], excluded: Iterable[str]
) -> None:
    for name in excluded:
        for selector in selectors:
            # Hints and file exports need discovery to determine their names.
            # Reject uncertainty rather than start with an ineffective exclusion.
            if (
                fnmatchcase(name, selector)
                or is_hint_pattern(selector)
                or is_tool_file_path(selector)
            ):
                raise ValueError(
                    f"Cannot exclude {name}: selector {selector!r} may still include it; "
                    "use exact tool names instead"
                )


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
