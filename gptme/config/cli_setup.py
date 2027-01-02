"""CLI configuration setup.

Handles initialization of configuration from CLI arguments,
resolving precedence between CLI args, saved configs, env vars, and defaults.
"""

import errno
import logging
from contextlib import nullcontext, suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import click

from ..context.config import parse_context_budget
from ..dirs import create_logs_dir
from ..profiles import get_profile
from ..tools import (
    ToolSettingError,
    get_available_tools,
    get_toolchain,
    resolve_tool_allowlist_spec,
    unavailable_tools,
)
from ..tools._allowlist import (
    TOOL_PRESETS,
    apply_spec_to_configured_tools,
    apply_spec_to_profile_tools,
    apply_spec_to_saved_tools,
    canonicalize_relative_spec,
    excludes_complete,
    expand_tool_allowlist_presets,
    is_hint_pattern,
    matching_allowlist_tools,
    parse_tool_specs,
    relative_spec_additions,
    relative_spec_exclusions,
    relative_tool_selector,
    tool_allowlist_deferral,
)
from ..tools._allowlist import is_tool_file_path as _is_tool_file_path
from .chat import ChatConfig, chat_config_lock
from .core import (
    Config,
    get_config,
    resolve_model_source,
    set_config,
    set_config_from_workspace,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..tools.base import ToolFormat, ToolSpec

logger = logging.getLogger(__name__)

# Seconds a starting or failing run waits for another process's config save.
CONFIG_LOCK_TIMEOUT = 10.0


def _get_model_default_tool_format(model: str | None) -> str | None:
    """Get the model's preferred tool format, if any.

    Returns the default_tool_format from ModelMeta, or None if not set."""
    if not model:
        return None
    try:
        from ..llm.models import get_model

        meta = get_model(model)
        return meta.default_tool_format
    except (ImportError, KeyError, ValueError, AttributeError):
        return None


def _normalize_tool_allowlist(allowlist: list[str] | None) -> list[str] | None:
    """Normalize an allowlist while preserving custom tool file paths and preset names.

    Preset names (e.g. ``"read-only"``) are kept verbatim so that provenance is
    preserved when the config is saved and later resumed.  Expansion into concrete
    tool names happens at toolchain initialisation time (``tools/__init__.py``),
    not here.

    ``get_toolchain()`` validates and expands named tools, but custom tool files
    are loaded later by ``init_tools()`` and must remain as file paths.
    """
    if allowlist is None:
        return None

    # If the allowlist is a single named preset, preserve it as-is so that
    # resumed sessions can still detect it as a preset (not just a tool list
    # that happens to match the preset's expansion).
    if len(allowlist) == 1 and allowlist[0] in TOOL_PRESETS:
        return list(allowlist)

    # Same for a persisted ``+x``/``-x`` selector: expansion happens at the
    # run boundary, not here.
    if relative_tool_selector(allowlist) is not None:
        return list(allowlist)

    allowlist = expand_tool_allowlist_presets(allowlist)
    assert allowlist is not None
    # Validate file paths before named discovery, which may connect to MCP
    # servers or obscure a missing-file error with an unknown-tool error.
    resolved_paths: dict[str, str] = {}
    named_entries: list[str] = []
    for item in allowlist:
        if not _is_tool_file_path(item):
            named_entries.append(item)
            continue
        try:
            resolved = Path(item).expanduser().resolve()
        except (OSError, RuntimeError) as err:
            raise ValueError(f"Invalid tool file path {item!r}: {err}") from err
        if not resolved.exists():
            raise ValueError(f"Tool file does not exist: {item}")
        if not resolved.is_file():
            raise ValueError(f"Tool path is not a file: {item}")
        if resolved.suffix != ".py":
            raise ValueError(f"Tool file must be a .py file: {item}")
        resolved_paths[item] = str(resolved)

    # A managed subprocess subagent gets its allowlist from a parent that
    # cannot see the child's dependencies, credentials or plugins. Skipping
    # unavailable entries only narrows that allowlist. Empty or file-only
    # allowlists never need discovery.
    if named_entries and tool_allowlist_deferral():
        available = get_available_tools()
        permitted_entries: list[str] = []
        for item in named_entries:
            matched = matching_allowlist_tools(item, available)
            if not matched and not is_hint_pattern(item):
                logger.warning(
                    "Tool '%s' is not available in this workspace, skipping", item
                )
                continue
            if matched and not any(tool.is_available for tool in matched):
                logger.warning("Tool '%s' is unavailable here, skipping", item)
                continue
            permitted_entries.append(item)
        named_entries = permitted_entries

    # Resolve named entries together so companions can match any permitted
    # entry. Keep get_toolchain's strict validation and permission checks.
    tools = (
        get_toolchain(named_entries, warn_skipped_mcp=False) if named_entries else []
    )
    named_patterns = set(named_entries)
    normalized: list[str] = []
    for item in allowlist:
        if item in resolved_paths:
            normalized.append(resolved_paths[item])
        elif item in named_patterns:
            normalized.extend(
                tool.name for tool in matching_allowlist_tools(item, tools)
            )

    return list(dict.fromkeys(normalized))


def _saved_form_strict(profile_tools: list[str]) -> list[str] | None:
    """A profile's ``tools``, as saved.

    Patterns become names and file paths absolute. None if they name the
    defaults. Raises ValueError for tools that do not resolve.
    """
    spec = parse_tool_specs(profile_tools or ["none"])
    if spec is None:
        return None
    if spec.startswith(("+", "-")):
        return [canonicalize_relative_spec(spec)]
    return _normalize_tool_allowlist([t for t in spec.split(",") if t])


def _tools_after_leaving(
    saved: list[str] | None,
    profile_tools: list[str],
    profile_tool_spec: str | None,
    before: list[str] | None,
) -> tuple[bool, list[str] | None]:
    """Whether leaving a profile changes the saved tools, and what to save then.

    Only what the profile gave goes: its own list becomes ``before``, the tools
    it replaced (None: the defaults), and a ``+x``/``-x`` typed on top of it
    applies to those. A list the user chose (no ``profile_tool_spec``), or one
    replaced since (``/tools load``), stays: an explicit restriction is never
    widened on a guess.
    """
    if profile_tool_spec is None:
        return False, saved
    try:
        profile_selection = _saved_form_strict(profile_tools)
        if profile_selection is None:
            # "+" means the defaults, and those are stored as None. An empty
            # list would not match, so leaving would keep the defaults instead
            # of the tools the user had chosen.
            expected = (
                [canonicalize_relative_spec(profile_tool_spec)]
                if profile_tool_spec
                else None
            )
        else:
            expected = _apply_to_own_tools(profile_tool_spec, profile_selection)
        if not _same_tools(saved, expected):
            return False, saved
    except ValueError:
        return False, saved
    if not profile_tool_spec:
        return True, before
    if before is None:
        return True, [canonicalize_relative_spec(profile_tool_spec)]
    try:
        return True, _apply_to_own_tools(profile_tool_spec, before)
    except ValueError:
        return False, saved


def _same_tools(a: list[str] | None, b: list[str] | None) -> bool:
    """Whether two saved selections name the same tools, in any order.

    Taking a tool out and adding it again moves it to the end of the list.
    """
    if a is None or b is None:
        return a is b
    spec_a, spec_b = relative_tool_selector(a), relative_tool_selector(b)
    if spec_a is None or spec_b is None:
        return spec_a is spec_b and set(a) == set(b)
    return all(
        set(names(spec_a)) == set(names(spec_b))
        for names in (relative_spec_additions, relative_spec_exclusions)
    )


def _apply_to_own_tools(spec: str, tools: list[str]) -> list[str] | None:
    """``tools`` with a ``+x``/``-x`` applied, in the form they are saved in."""
    if relative_tool_selector(tools) is None:
        # Excluding what the profile had and these tools don't changes nothing.
        # Apply the exclusion first, then the additions. A later ``+r*`` brings
        # an excluded name back; asking the profile resolver to hold both at
        # once rejects that pair and the exit then keeps the profile's list.
        # A preset such as ``read-only`` is one saved name. The exit compares
        # the names it stands for, which is what that resolver saves.
        expanded = expand_tool_allowlist_presets(tools) or []
        names = {*expanded, "complete"}
        excluded = {t for t in relative_spec_exclusions(spec) if t in names}
        added = relative_spec_additions(spec)
        if not excluded and not added:
            return tools
        # Only additions are new input. Existing saved files may have vanished,
        # so the names already here are not validated again.
        base = [t for t in expanded if t not in excluded]
        normalized_added = _normalize_tool_allowlist(list(added)) or []
        return list(
            dict.fromkeys([*base, *(t for t in normalized_added if t not in base)])
        )
    return [canonicalize_relative_spec(apply_spec_to_saved_tools(spec, tools))]


def _merge_profile_adjustments(previous: str, change: str) -> str:
    """Apply a later relative edit without forgetting earlier profile edits."""
    added = relative_spec_additions(change)
    excluded = relative_spec_exclusions(change)
    out = [t for t in relative_spec_exclusions(previous) if t not in added]
    out += [t for t in excluded if t not in out]
    extra = [t for t in relative_spec_additions(previous) if t not in excluded]
    extra += [t for t in added if t not in extra]
    if out:
        return "-" + ",".join([*out, *(f"+{t}" for t in extra)])
    return "+" + ",".join(extra) if extra else ""


def _tools_before_profile(
    existing: ChatConfig, agent_profile: str | None
) -> list[str] | None:
    """The conversation's own tools, now that ``agent_profile`` supplies tools."""
    if agent_profile in (None, existing.agent_profile):
        if existing.profile_tool_spec is not None:
            return existing.tools_before_profile
        # An equal list is still the user's boundary without profile provenance.
        before = existing.tools
    else:
        # From one profile to another: what leaving the first would have saved.
        old = get_profile(existing.agent_profile) if existing.agent_profile else None
        before = existing.tools
        if old and old.tools is not None:
            _, before = _tools_after_leaving(
                before,
                old.tools,
                existing.profile_tool_spec,
                existing.tools_before_profile,
            )
    if before is not None and before is existing.tools and existing.implicit_watch:
        before = [name for name in before if name != "watch"]
    return before


def _is_pattern(name: str) -> bool:
    return is_hint_pattern(name) or (
        not _is_tool_file_path(name) and any(char in name for char in "*?[")
    )


def _parse_tool_setting(value: str) -> str | None:
    """:func:`parse_tool_specs` for a ``TOOL_ALLOWLIST`` value.

    An invalid value is an error, like an unknown name in it: whoever wrote it
    wanted other tools than the defaults, usually fewer.
    """
    try:
        return parse_tool_specs([value])
    except ValueError as e:
        raise ToolSettingError(f"Invalid TOOL_ALLOWLIST {value!r}: {e}") from e


def _add_noninteractive_complete(tools: list[str]) -> list[str]:
    """Append ``complete`` if missing, without mutating ``tools``."""
    return tools if "complete" in tools else [*tools, "complete"]


def tools_from_setting(
    value: str,
    default_tools: "Callable[[], list[ToolSpec]]",
    *,
    keep_relative: bool = False,
    interactive: bool | None = None,
    include_mcp: bool = True,
) -> list[str] | None:
    """The tools a ``TOOL_ALLOWLIST`` value names, or None for the defaults.

    ``default_tools`` is what ``+a`` adds to and ``-a`` removes from. When
    ``interactive`` is given, ``+``/``-`` specs also get the same mode-specific
    defaults as :func:`setup_config_from_cli`: ``interactive_default_tools``
    when ``True``, and ``complete`` when ``False``.
    With ``keep_relative`` a ``+a``/``-a`` value comes back as the one-element
    spec ``["+a"]``, for a caller that expands it itself (see ``init_tools``);
    ``interactive`` and ``include_mcp`` are not used then.

    For callers outside :func:`setup_config_from_cli`, which resolves the value
    itself. Raises :class:`ToolSettingError` for an invalid value.
    """
    if not any(name.strip() for name in value.split(",")):
        return []  # only separators: selects nothing
    spec = _parse_tool_setting(value)
    if spec is None:
        return None
    has_mode = spec.startswith(("+", "-"))
    if has_mode and keep_relative:
        if spec.startswith("+"):
            # The expansion is the defaults plus these names, so a preset among
            # them is mixed with other tools; ``-preset`` was refused by the parse.
            names = [t for t in spec[1:].split(",") if t]
            try:
                expand_tool_allowlist_presets(["<defaults>", *names])
            except ValueError as e:
                raise ToolSettingError(f"Invalid TOOL_ALLOWLIST {value!r}: {e}") from e
        return [spec]
    if has_mode:
        defaults = [t.name for t in default_tools()]
        names, _ = resolve_tool_allowlist_spec(
            spec,
            default_tools=defaults,
            interactive=bool(interactive),
            include_mcp=include_mcp,
        )
    else:
        names = [t for t in spec.split(",") if t]
    try:
        expand_tool_allowlist_presets(names)  # rejects a preset mixed with tools
    except ValueError as e:
        raise ToolSettingError(f"Invalid TOOL_ALLOWLIST {value!r}: {e}") from e
    if has_mode and interactive is False and not excludes_complete(spec):
        names = _add_noninteractive_complete(names)
    return names


def _place(chat: ChatConfig) -> tuple[Path | None, Path | None]:
    """The resolved workspace and agent directory of ``chat``."""
    return (
        chat.workspace.resolve() if chat.workspace else None,
        chat.agent.resolve() if chat.agent else None,
    )


def setup_config_from_cli(
    workspace: Path,
    logdir: Path,
    model: str | None = None,
    tool_allowlist: str | None = None,
    tool_format: "ToolFormat | None" = None,
    prune_tool_output: bool | None = None,
    no_confirm: bool | None = None,
    # None means the flag was not given: keep the conversation's saved value
    # (or the default for a new conversation). An explicit --stream/--no-stream
    # wins in either direction.
    stream: bool | None = None,
    interactive: bool = True,
    agent_path: Path | None = None,
    allow_hosts: list[str] | None = None,
    context_budget: float | int | None = None,
    agent_profile: str | None = None,
    discover_plugins: bool = False,
    # True when the workspace came from an explicit -w/--workspace flag, so a
    # resume honours it even when it equals the cwd (gptme/gptme#5182).
    workspace_explicit: bool = False,
    # True when tool_allowlist came from the environment: it limits this run,
    # but a resumed conversation keeps its saved tools.
    tools_for_this_run: bool = False,
    # True when a plain text answer ends a non-interactive run.
    stop_on_answer: bool = False,
    # A profile supplies its own base, even for a command-line +x/-x override.
    tools_from_profile: bool = False,
    # How tool_allowlist came from agent_profile's tools: "" unchanged, or the
    # ``+x``/``-x`` --tools applied to them. None when the caller chose the list.
    profile_tool_spec: str | None = None,
) -> Config:
    """
    Initialize and return a complete config from CLI arguments and workspace.

    Model precedence is delegated to :func:`resolve_model_source`, which orders
    the layers by specificity: CLI flag -> saved conversation -> ``MODEL`` in the
    environment -> chat/project ``[env].MODEL`` -> ``[models].default`` -> user
    ``[env].MODEL`` -> auto-detection.
    """

    if context_budget is not None:
        context_budget = parse_context_budget(context_budget, "--context-budget")

    # Check if we're resuming an existing conversation. Plugin factories need
    # its environment before they compute tool availability during discovery.
    existing_chat_config = None
    if logdir.exists() and (logdir / "config.toml").exists():
        existing_chat_config = ChatConfig.from_logdir(logdir)
        # A workspace equal to the cwd is only the default, and the resume keeps
        # the saved one (see ChatConfig.load_or_create). Load its gptme.toml.
        if not workspace_explicit:
            with suppress(FileNotFoundError):
                if workspace == Path.cwd():
                    workspace = existing_chat_config.workspace

    # Load base config from workspace
    set_config_from_workspace(workspace)
    config = get_config()

    # Approval must precede model/default resolution and any early tool loading.
    from .trust import approve_project_config

    approve_project_config(interactive, workspace=workspace)

    if discover_plugins and existing_chat_config:
        # With an explicit -w, the saved workspace is not the one in use.
        config.chat = replace(existing_chat_config, workspace=workspace.absolute())

    # The plain CLI initializes tools before init(), and validates additive
    # allowlists below. Discover plugins after trust approval but before either
    # lookup. Other frontends keep discovery in init().
    if discover_plugins:
        from ..init import _init_plugins
        from ..util.env_file import load_user_dotenv

        load_user_dotenv()
        _init_plugins()

    # Resolve the model through the shared layered resolver, so this path and
    # init_model() cannot drift apart again (see #3814).
    #
    # Frontends that defer plugin discovery have not attached the existing
    # chat config yet, so hand the resolver a copy that carries it.
    # Otherwise the chat's own [env].MODEL — a more specific layer than the
    # global default — is invisible, and resuming a conversation that sets it
    # without a saved model would fall through to [models].default.
    resolution_config = (
        replace(config, chat=existing_chat_config) if existing_chat_config else config
    )
    resolution = resolve_model_source(
        resolution_config,
        cli_model=model,
        chat_model=existing_chat_config.model if existing_chat_config else None,
    )
    resolved_model: str | None = resolution[0] if resolution else None
    config._model_source = (
        (resolution[1], resolution[0]) if resolution is not None else None
    )

    # Handle tool allowlist with similar precedence
    resolved_tool_allowlist: list[str] | None = None
    # Saved tools of a resumed conversation; [] (saved --tools none) is a real
    # choice and must stay distinct from None (never set).
    saved_tools = existing_chat_config.tools if existing_chat_config else None
    left_profile_tools = False
    # Entries already on disk when a relative edit rewrites a profile's list.
    # None unless that rewrite happened: only then are they not a new selection.
    preserved_saved_tools: list[str] | None = None
    # Where the tools to save came from (see ChatConfig.profile_tool_spec).
    saved_profile_tool_spec = (
        existing_chat_config.profile_tool_spec if existing_chat_config else None
    )
    if tool_allowlist is not None and not tools_for_this_run:
        # A typed +x/-x changes the list of the profile the conversation has, as it
        # does with --agent-profile, not the defaults.
        if (
            existing_chat_config
            and existing_chat_config.agent_profile
            and agent_profile is None
            and profile_tool_spec is None
            # Only tools that came from the profile are its list plus a change;
            # a typed list, or one saved without provenance, is the user's own.
            and existing_chat_config.profile_tool_spec is not None
            and tool_allowlist.startswith(("+", "-"))
        ):
            own = get_profile(existing_chat_config.agent_profile)
            own_tools = own.tools if own else None
            # The saved list still counts when the profile was deleted or names no
            # tools any more: changing the defaults instead would widen it.
            current = (
                existing_chat_config.tools
                if existing_chat_config.tools is not None
                else own_tools
            )
            if current is not None:
                profile_tool_spec = _merge_profile_adjustments(
                    existing_chat_config.profile_tool_spec, tool_allowlist
                )
                try:
                    if existing_chat_config.implicit_watch:
                        current = [t for t in current if t != "watch"]
                    tool_allowlist = apply_spec_to_profile_tools(
                        tool_allowlist,
                        current,
                        saved=existing_chat_config.tools is not None,
                    )
                    if existing_chat_config.tools is not None:
                        # A relative selection is one entry; its additions count.
                        selector = relative_tool_selector(existing_chat_config.tools)
                        changed_spec = tool_allowlist or ""
                        if selector:
                            kept_names = set(relative_spec_additions(changed_spec))
                            saved_names = list(relative_spec_additions(selector))
                        else:
                            kept_names = set(changed_spec.split(","))
                            saved_names = existing_chat_config.tools
                        preserved_saved_tools = [
                            name for name in saved_names if name in kept_names
                        ]
                except ValueError as e:
                    raise ValueError(
                        f"Profile {existing_chat_config.agent_profile!r}: {e}"
                    ) from e
        # A typed list takes ownership even when it equals the profile's list.
        saved_profile_tool_spec = (
            canonicalize_relative_spec(profile_tool_spec)
            if profile_tool_spec is not None
            else None
        )
    if (
        (tool_allowlist is None or tools_for_this_run)
        and existing_chat_config
        and agent_profile
    ):
        # Entering a profile that names tools saves them, whatever limits this
        # run: an environment override must not leave the conversation with no
        # saved tools (and so the defaults) on the next plain resume.
        # Leaving a profile for one that names none drops what the old one gave.
        old_name = existing_chat_config.agent_profile
        changed = old_name != agent_profile
        old = get_profile(old_name) if old_name and changed else None
        new = get_profile(agent_profile) if changed else None
        if new and new.tools is not None:
            # An environment override skips the CLI's own check of the
            # profile's tools; saving None here would mean "the defaults".
            try:
                saved_tools = _saved_form_strict(new.tools)
            except ValueError as e:
                raise ToolSettingError(
                    f"Invalid tools in profile {agent_profile!r}: {e}"
                ) from e
            left_profile_tools, saved_profile_tool_spec = True, ""
        elif changed:
            if old and old.tools is not None:
                left_profile_tools, saved_tools = _tools_after_leaving(
                    saved_tools,
                    old.tools,
                    existing_chat_config.profile_tool_spec,
                    existing_chat_config.tools_before_profile,
                )
            if (
                old_name
                and not left_profile_tools
                and existing_chat_config.profile_tool_spec is not None
                and saved_tools is not None
            ):
                # Which tools the edited or removed profile brought is unknown.
                # Never widen an explicit restriction on a guess.
                logger.warning(
                    "Keeping this conversation's tools (%s): they no longer match "
                    "what profile %r defines, so gptme cannot tell which of them "
                    "it brought. To change them, resume with --tools and the "
                    "tools you want, e.g. --tools shell,read,save,patch",
                    ", ".join(saved_tools) or "none",
                    old_name,
                )
            # Tools that stay are the conversation's own from here on.
            saved_profile_tool_spec = None
    # TOOL_ALLOWLIST (env or [env]) is documented to accept the same syntax as
    # --tools ("+x", "-x", "none"), so parse it with the same parser. It still
    # ranks below the CLI flag and below a resumed conversation's tools.
    allowlist_spec = tool_allowlist
    if allowlist_spec is not None and allowlist_spec.startswith(("+", "-")):
        try:
            if any(
                any(char in name for char in "*?[")
                for name in relative_spec_exclusions(allowlist_spec)
            ):
                raise ValueError("Exclusions must name tools exactly, not patterns")
            # A preset is an exclusive selection, not an addition to any base.
            if presets := [
                name
                for name in relative_spec_additions(allowlist_spec)
                if name in TOOL_PRESETS
            ]:
                raise ValueError(
                    f"Tool preset(s) {', '.join(presets)} "
                    "cannot be combined with other tools"
                )
        except ValueError as e:
            raise ValueError(f"Invalid tool selection {tool_allowlist!r}: {e}") from e
    if allowlist_spec is None and saved_tools is None:
        if tools_env := config.get_env("TOOL_ALLOWLIST"):
            if not any(token.strip() for token in tools_env.split(",")):
                # A nonempty env value containing only separators selected no
                # tools before the shared parser; it must not enable defaults.
                allowlist_spec = ""
            else:
                allowlist_spec = _parse_tool_setting(tools_env)
    elif (
        allowlist_spec is not None
        and allowlist_spec.startswith(("+", "-"))
        and not tools_for_this_run
        and not tools_from_profile
        and saved_tools is None
    ):
        # ``--tools=-x`` changes the configured tools, not the built-in defaults:
        # those would bring back tools that the setting leaves out. A resumed
        # conversation's own tools outrank the setting, so it is no base there.
        if tools_env := resolution_config.get_env("TOOL_ALLOWLIST"):
            _parse_tool_setting(tools_env)  # names the setting if it is invalid
            try:
                allowlist_spec = apply_spec_to_configured_tools(
                    allowlist_spec, tools_env
                )
            except ValueError as e:
                raise ToolSettingError(
                    f"Cannot apply tool selection {tool_allowlist!r} to "
                    f"TOOL_ALLOWLIST {tools_env!r}: {e}"
                ) from e
    # On a resume, ``+x``/``-x`` changes the tools the conversation has: starting
    # from the defaults would bring back tools that it was limited not to have.
    # Tools that came from a profile are the profile's, not the conversation's.
    changes_saved_tools = (
        tool_allowlist is not None
        and tool_allowlist.startswith(("+", "-"))
        and not tools_for_this_run
        and not tools_from_profile
        and saved_tools is not None
        and existing_chat_config is not None
        and existing_chat_config.profile_tool_spec is None
    )
    if changes_saved_tools:
        assert tool_allowlist is not None
        assert saved_tools is not None
        try:
            allowlist_spec = apply_spec_to_saved_tools(tool_allowlist, saved_tools)
        except ValueError as e:
            raise ValueError(
                f"Cannot apply tool selection {tool_allowlist!r} to this "
                f"conversation's tools ({', '.join(saved_tools) or 'none'}): {e}"
            ) from e
    implicit_watch = (
        existing_chat_config.implicit_watch if existing_chat_config else False
    )
    # Persist ``+x``/``-x`` as that expression (like presets) and re-resolve
    # against current defaults on resume. Exact lists, ``none``, and presets
    # stay frozen. Watch on a relative spec is re-derived each run, so disk
    # ``implicit_watch`` is False for those conversations.
    persist_relative_spec: str | None = None
    resumed_selector = False
    saved_additions: tuple[str, ...] = ()
    not_here: list[str] = []
    if allowlist_spec is None and saved_tools is not None:
        if spec := relative_tool_selector(saved_tools):
            allowlist_spec = spec
            resumed_selector = True
    if allowlist_spec is not None:
        # Resolve registry plugins before expanding relative defaults or
        # validating plugin names; TUI init() otherwise discovers them too late.
        # A flag composed with an exact setting is no longer relative here, but
        # its names still come from the registry.
        if not discover_plugins and (
            allowlist_spec.startswith(("+", "-"))
            or (tool_allowlist or "").startswith(("+", "-"))
        ):
            from ..init import _init_plugins
            from ..util.env_file import load_user_dotenv

            # Match the discover_plugins=True path: plugin factories may read
            # credentials from the user's .env or settings from the saved chat,
            # and their results are cached, so both must be in place first.
            if existing_chat_config is not None:
                config.chat = replace(
                    existing_chat_config, workspace=workspace.absolute()
                )
            load_user_dotenv()
            _init_plugins()
        implicit_watch = False
        resolved_tool_allowlist, implicit_watch = resolve_tool_allowlist_spec(
            allowlist_spec,
            interactive=interactive,
            strict=not (
                resumed_selector
                or changes_saved_tools
                or preserved_saved_tools is not None
            ),
        )
        if allowlist_spec.startswith(("+", "-")):
            persist_relative_spec = canonicalize_relative_spec(allowlist_spec)
        if resumed_selector:
            saved_additions = relative_spec_additions(allowlist_spec)
        elif changes_saved_tools:
            # Only what the conversation already had; what was typed now is checked.
            typed = relative_spec_additions(tool_allowlist or "")
            saved_additions = tuple(
                name
                for name in (
                    relative_spec_additions(allowlist_spec)
                    if allowlist_spec.startswith(("+", "-"))
                    else resolved_tool_allowlist
                )
                if name not in typed
            )
            if (
                existing_chat_config is not None
                and existing_chat_config.implicit_watch
                and "watch" in saved_additions
            ):
                implicit_watch = True  # still one that gptme added by itself
        if saved_additions:
            # init_tools skips a saved ``+x`` that cannot run here, with a warning,
            # like a saved plain name. Set it aside from the validation below; it
            # goes back in the list, so that it may still be enabled when it
            # becomes available during the conversation.
            unavailable = unavailable_tools(saved_additions)
            not_here = [
                name
                for name in saved_additions
                if name in resolved_tool_allowlist
                and (
                    name in unavailable
                    # The validation would freeze a saved pattern to today's names.
                    or (changes_saved_tools and _is_pattern(name))
                )
            ]
            resolved_tool_allowlist = [
                name for name in resolved_tool_allowlist if name not in not_here
            ]
    elif saved_tools is not None:
        # When resuming, use saved conversation tools unless CLI override provided.
        # Copy: the non-interactive 'complete' append below must not mutate
        # the saved config object.
        resolved_tool_allowlist = list(saved_tools)

    # A preset is "selected" if the allowlist is a literal preset name.
    # Preset names are now persisted verbatim (not expanded) so that resumed
    # sessions continue to be recognised here without ambiguity.
    tool_preset_selected = (
        resolved_tool_allowlist is not None
        and len(resolved_tool_allowlist) == 1
        and resolved_tool_allowlist[0] in TOOL_PRESETS
    )

    # Resuming with ``-m <other-model>`` switches models like ``/model`` does,
    # so the tool format follows the new model the same way: its
    # default_tool_format, otherwise the saved one. An explicit --tool-format
    # or TOOL_FORMAT still wins. Without a differing -m, the saved format stays.
    # Full names, so an alias of the saved model is no switch.
    cli_resume_model = existing_chat_config is not None and model is not None
    cli_model_changed = False
    if existing_chat_config is not None and model is not None:
        from ..prompts import _full_model_name  # fmt: skip

        cli_model_changed = _full_model_name(model) != _full_model_name(
            existing_chat_config.model
        )

    # Handle tool_format with similar precedence
    if tool_format is not None:
        # CLI override always takes precedence
        resolved_tool_format = tool_format
    elif (
        cli_model_changed and existing_chat_config and existing_chat_config.tool_format
    ):
        # resolution_config carries the chat's own [env] even where the
        # frontend (TUI) has not attached config.chat yet.
        env_tool_format = resolution_config.get_env("TOOL_FORMAT")
        model_tool_format = _get_model_default_tool_format(resolved_model)
        if env_tool_format:
            resolved_tool_format = cast("ToolFormat", env_tool_format)
        elif model_tool_format:
            resolved_tool_format = cast("ToolFormat", model_tool_format)
        else:
            # /model keeps the current format when the new model has no default.
            resolved_tool_format = existing_chat_config.tool_format
    elif existing_chat_config and existing_chat_config.tool_format:
        # When resuming, use saved conversation tool_format unless CLI override provided
        resolved_tool_format = existing_chat_config.tool_format
    else:
        # Fall back to env/config, then model default, then "markdown"
        env_tool_format = config.get_env("TOOL_FORMAT")
        format_model = resolved_model
        if format_model is None:
            # No configured model: init_model() will auto-detect the provider
            # from available credentials, so pick the format from that same
            # provider. Only the format is derived here; the model itself is
            # still left for init_model() to choose.
            # Same first-available rule as guess_provider_from_config(),
            # without its "Found ... API key" log (init_model() emits it).
            from ..llm import list_available_providers

            available = list_available_providers()
            format_model = available[0][0] if available else None
        model_tool_format = _get_model_default_tool_format(format_model)
        if env_tool_format:
            resolved_tool_format = cast("ToolFormat", env_tool_format)
        elif model_tool_format:
            resolved_tool_format = cast("ToolFormat", model_tool_format)
            logger.info(
                "Using model default tool_format=%s for %s",
                model_tool_format,
                format_model,
            )
        else:
            resolved_tool_format = "markdown"

    resolved_no_confirm = no_confirm

    # Handle agent_path with similar precedence
    resolved_agent_path: Path | None = agent_path
    if agent_path is None and existing_chat_config and existing_chat_config.agent:
        # When resuming, use saved conversation agent unless CLI override provided
        resolved_agent_path = existing_chat_config.agent

    # Run modes describe this run, not the conversation. Remember the
    # conversation's own saved values so a resume does not rewrite them below.
    saved_run_modes = (
        (
            existing_chat_config.stream,
            existing_chat_config.interactive,
            existing_chat_config.no_confirm,
        )
        if existing_chat_config is not None
        else None
    )

    # Create or load chat config with CLI overrides
    create_logs_dir(logdir)
    try:
        config.chat = ChatConfig.load_or_create(
            logdir=logdir,
            cli_config=ChatConfig(
                model=resolved_model,
                tool_format=resolved_tool_format,
                # Dataclass default: load_or_create then leaves a saved stream alone.
                stream=ChatConfig().stream,
                interactive=interactive,
                no_confirm=resolved_no_confirm,
                workspace=workspace,
                agent=resolved_agent_path,
                allow_hosts=allow_hosts,
                context_budget=context_budget,
                agent_profile=agent_profile,
            ),
            workspace_explicit=workspace_explicit,
        )
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        target = e.filename or (logdir / "workspace")
        raise click.ClickException(
            f"No space left on device: can't create {target}. "
            "Free some disk space and try again."
        ) from e
    # stream/interactive/no_confirm describe this run, not the conversation.
    # load_or_create only applies CLI values that differ from the dataclass
    # defaults, so a plain interactive resume of a conversation started with
    # --non-interactive would otherwise keep auto-confirming every tool.
    # stream is only overridden when the flag was actually given.
    config.chat = replace(
        config.chat,
        stream=config.chat.stream if stream is None else stream,
        interactive=interactive,
        no_confirm=resolved_no_confirm,
    )

    if prune_tool_output is not None:
        prune_value = "1" if prune_tool_output else "0"
        config.chat.env = {
            **config.chat.env,
            "PRUNE_TOOL_OUTPUT": prune_value,
        }
        config.env_overrides = {
            **config.env_overrides,
            "PRUNE_TOOL_OUTPUT": prune_value,
        }

    # Set tools if not already set or if a CLI override / relative resume
    # re-resolution was provided. Live tools stay expanded; the persist copy
    # below writes the relative spec.
    if (
        config.chat.tools is None
        or tool_allowlist is not None
        or persist_relative_spec is not None
        or left_profile_tools
    ):
        if (
            left_profile_tools
            and allowlist_spec is None
            and persist_relative_spec is None
        ):
            # Restoring a concrete saved list is like a plain resume: tools that
            # disappeared are reported as unavailable by init_tools, not rejected
            # as a newly typed selection here.
            config.chat.tools = resolved_tool_allowlist
            config.chat._saved_tools = tuple(resolved_tool_allowlist or ())
        elif preserved_saved_tools is not None:
            # The edit is new input; the saved entries are not. A file deleted
            # since the last run must not stop this resume, as a plain one
            # would not. init_tools warns and skips that file.
            resolved = list(resolved_tool_allowlist or [])
            kept = [name for name in resolved if name in preserved_saved_tools]
            fresh = [name for name in resolved if name not in preserved_saved_tools]
            config.chat.tools = list(
                dict.fromkeys([*kept, *(_normalize_tool_allowlist(fresh) or [])])
            )
            config.chat._saved_tools = tuple(kept)
        else:
            config.chat.tools = _normalize_tool_allowlist(resolved_tool_allowlist)
        if saved_additions:
            config.chat.tools = [*(config.chat.tools or []), *not_here]
            config.chat._saved_tools = saved_additions
    config.chat.implicit_watch = implicit_watch
    # ``--tools=-complete`` on an exact configured list is not recorded: the list
    # cannot spell it, so it holds for this run only.
    run_excludes_complete = excludes_complete(tool_allowlist)
    config.chat.profile_tool_spec = saved_profile_tool_spec
    config.chat.tools_before_profile = (
        _tools_before_profile(existing_chat_config, agent_profile)
        if existing_chat_config and saved_profile_tool_spec is not None
        else None
    )
    # Persist hint for later save() of this live object (auto-naming, etc.).
    # Underscore field is excluded from toml; disk ``tools`` remains the store.
    config.chat._relative_tool_spec = persist_relative_spec
    config.chat._relative_tools = tuple(config.chat.tools or ())
    config.chat._tools_before_mode_adjustment = tuple(config.chat.tools or ())

    if tool_format is None and ("chat", "tool_format") in config.chat._preserved:
        # The saved format is unknown to this version. The resolved runtime
        # default is its new stand-in, not an intentional change. Keep that
        # distinction on the live config too: auto-naming can save it later.
        config.chat._preserved = {
            **config.chat._preserved,
            ("chat", "tool_format"): config.chat.tool_format,
        }

    # Persist the user's tool boundary, not this run's completion mechanism.
    # On resume, write the conversation's own run modes back: this run's modes
    # are already applied in memory and were not requested as a change to the
    # saved conversation.
    persist_chat = config.chat
    if saved_run_modes is not None:
        persist_chat = replace(
            config.chat,
            stream=saved_run_modes[0],
            interactive=saved_run_modes[1],
            no_confirm=saved_run_modes[2],
        )
    if existing_chat_config is not None and tools_for_this_run:
        # The environment limits this run only. Keep the saved boundary unless
        # the explicit profile change above retired it, relative spec included.
        saved_implicit_watch = (
            False if left_profile_tools else existing_chat_config.implicit_watch
        )
        persist_chat = replace(
            persist_chat,
            tools=saved_tools,
            implicit_watch=saved_implicit_watch,
            _relative_tool_spec=None,
        )
        # The live config is what later saves write from (``/tools load``
        # updates it). Leaving it without a hint would persist this run's
        # env-limited expansion over the conversation's saved selector, so
        # keep that selector as the hint while ``tools`` stays this run's.
        saved_selector = relative_tool_selector(saved_tools)
        config.chat._relative_tool_spec = saved_selector
        config.chat._tools_for_this_run = True
        if saved_selector is None:
            # Plain defaults or a concrete list have no relative spec to write
            # back, so remember the saved value itself. Otherwise the first save
            # from this env-limited run would freeze its expansion.
            config.chat._saved_tools_to_persist = (
                saved_tools,
                saved_implicit_watch,
            )
            config.chat._saved_tools_baseline = tuple(config.chat.tools or ())
    elif persist_relative_spec is not None:
        persist_chat = replace(
            persist_chat,
            tools=[persist_relative_spec],
            implicit_watch=False,
            _relative_tool_spec=None,
        )
    try:
        # Not in the middle of another process's read-modify-write of this config.
        with (
            chat_config_lock(logdir, timeout=CONFIG_LOCK_TIMEOUT)
            if existing_chat_config
            else nullcontext()
        ):
            persist_chat.save()
    except TimeoutError as e:
        raise click.ClickException(
            f"{e.strerror or e} ({logdir / 'config.toml'}). Try again in a moment."
        ) from e
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        raise click.ClickException(
            f"No space left on device: can't save {logdir / 'config.toml'}. "
            "Free some disk space and try again."
        ) from e
    # save() retires preservation for concrete replacements. Resume writes a
    # run-mode copy, so carry that successful-write metadata back to the live
    # object as well (otherwise clearing an explicit format keeps the old one).
    config.chat._preserved = dict(persist_chat._preserved)
    # Leave unrestricted defaults as None: tool initialization adds 'complete'
    # without turning that default into an operator boundary (which would
    # incorrectly disable ACP delegation). Only an explicit boundary is extended.
    if not interactive and not tool_preset_selected and config.chat.tools is not None:
        # Copy rather than mutate saved lists; preserve hint/glob filters.
        tools = list(config.chat.tools)
        # Without tools, the answer is all there is to wait for. As the only tool,
        # `complete` can get called instead of answering.
        answer_only = stop_on_answer and not tools
        # ``-complete`` on a profile's list is no longer visible in the result.
        # ``--tools=-complete`` on an exact configured list is not recorded either.
        change = profile_tool_spec if tools_for_this_run else saved_profile_tool_spec
        if not answer_only and not (
            excludes_complete(allowlist_spec)
            or excludes_complete(change)
            or run_excludes_complete
        ):
            tools = _add_noninteractive_complete(tools)
        # Only remove a default we actually recorded adding. Saved lists with
        # no provenance predate this feature and remain explicit boundaries.
        if config.chat.implicit_watch:
            tools = [name for name in tools if name != "watch"]
        if tools != list(config.chat.tools):
            # This run's own adjustment, not a caller's replacement. The saved
            # tools hint follows it: otherwise save() would see tools it did not
            # capture and write this run's expansion over the conversation's own
            # value, which is what the hint exists to prevent.
            config.chat = replace(
                config.chat,
                tools=tools,
                _relative_tools=tuple(tools),
                _saved_tools_baseline=tuple(tools),
            )
        logger.debug("Adjusted non-interactive tool allowlist")
    # Runtime-only: a resume that switched models via -m must append a
    # replacement system prompt, as /model does, or the persisted prompt keeps
    # instructions for the previous model and tool format.
    config._cli_resume_model_changed = cli_model_changed if cli_resume_model else None
    # A saved config with an empty log is a first start that failed. There is no
    # conversation to keep on its old model, and no replacement prompt follows.
    log_file = logdir / "conversation.jsonl"
    # A changed profile is saved before startup too (with its tools), so a start
    # that fails must put the old one back like the model.
    profile_changed = bool(
        agent_profile
        and existing_chat_config is not None
        and existing_chat_config.agent_profile != agent_profile
    )
    if (
        (cli_model_changed or profile_changed)
        and existing_chat_config is not None
        and log_file.exists()
        and log_file.stat().st_size > 0
    ):
        # A failed start restores only what no other process has changed since.
        # Not read back from disk: that could already be another process's save.
        config._cli_resume_undo = (existing_chat_config, persist_chat._written)
    # The saved prompt carries the files of the workspace and agent it was made
    # for; a resume elsewhere needs a replacement (logs without the stamp).
    config._cli_resume_place_changed = (
        _place(config.chat) != _place(existing_chat_config)
        if existing_chat_config is not None
        else None
    )
    if existing_chat_config is not None:
        # The server leaves a defaulted format unsaved; name the one it used.
        config._cli_resume_saved_format = (
            existing_chat_config.tool_format
            or _get_model_default_tool_format(existing_chat_config.model)
            or "markdown"
        )
        # Before this run's save: repeating it is not a profile change.
        config._cli_resume_saved_profile = existing_chat_config.agent_profile
        # Repeating the profile with no --tools still loads that profile's
        # tools, which can replace a narrower list saved earlier.
        config._cli_resume_tools_changed = not tools_for_this_run and tuple(
            persist_chat.tools or ()
        ) != tuple(existing_chat_config.tools or ())
    set_config(config)
    return config
