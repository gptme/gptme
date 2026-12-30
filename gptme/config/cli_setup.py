"""CLI configuration setup.

Handles initialization of configuration from CLI arguments,
resolving precedence between CLI args, saved configs, env vars, and defaults.
"""

import errno
import logging
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import click

from ..context.config import parse_context_budget
from ..dirs import create_logs_dir
from ..tools import (
    ToolSettingError,
    get_available_tools,
    get_toolchain,
    interactive_default_tools,
)
from ..tools._allowlist import (
    TOOL_PRESETS,
    expand_tool_allowlist_presets,
    is_hint_pattern,
    matching_allowlist_tools,
    tool_allowlist_deferral,
)
from ..tools._allowlist import is_tool_file_path as _is_tool_file_path
from .chat import ChatConfig
from .core import (
    Config,
    get_config,
    resolve_model_source,
    set_config,
    set_config_from_workspace,
)

if TYPE_CHECKING:
    from ..tools.base import ToolFormat, ToolSpec

logger = logging.getLogger(__name__)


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
        _reject_excluded_presets(excluded_tools)
        return "-" + ",".join(excluded_tools) if excluded_tools else None

    return ",".join(tools_list) if tools_list else None


def _reject_excluded_presets(excluded: list[str]) -> None:
    """Refuse ``-read-only``: a preset is no default tool, so it would remove nothing."""
    if presets := [t for t in excluded if t in TOOL_PRESETS]:
        raise ValueError(
            f"Cannot exclude preset name '{presets[0]}' with '-' syntax. "
            f"Presets select an exclusive tool boundary — use "
            f"'{presets[0]}' without the '-' to select one."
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


def _resolve_relative_allowlist(
    spec: str,
    default_tools: list[str],
    *,
    interactive: bool,
    include_mcp: bool = True,
) -> tuple[list[str], bool]:
    """Resolve a ``+...`` or ``-...`` tool spec against ``default_tools``.

    Returns ``(tools, implicit_watch)`` where ``implicit_watch`` records
    whether ``watch`` was added as an interactive default (so a later
    non-interactive resume can drop it without touching explicit ``watch``).
    """
    names = [t.strip() for t in spec[1:].split(",") if t.strip()]
    if spec.startswith("+"):
        resolved = list(dict.fromkeys([*default_tools, *names]))
        excluded: list[str] = []
    else:
        _reject_excluded_presets(names)
        interactive_tools = (
            interactive_default_tools(default_tools, include_mcp=include_mcp)
            if interactive
            else []
        )
        # Non-interactive runs append ``complete`` after resolving, so it is
        # excludable there even though it is no default tool.
        non_default = [
            t
            for t in names
            if t not in default_tools + interactive_tools
            and t not in TOOL_PRESETS
            and not (t == "complete" and not interactive)
        ]
        # Unknown exclusions warn like --tools does. Validating them here
        # would force a plugin-discovery pass during config setup, which
        # the TUI relies on not happening, and would turn a typo into a
        # hard startup failure rather than the CLI flag's warning.
        if non_default:
            logger.warning(
                "Tool(s) %s are not in the default toolset and cannot be excluded",
                ", ".join(non_default),
            )
        resolved = [tool for tool in default_tools if tool not in names]
        excluded = names

    implicit_watch = False
    if interactive:
        # Recomputed after exclusion so that '-shell' drops watch too.
        extra = [
            tool
            for tool in interactive_default_tools(resolved, include_mcp=include_mcp)
            if tool not in excluded
        ]
        implicit_watch = "watch" in extra
        resolved += extra
    return resolved, implicit_watch


def _add_noninteractive_complete(tools: list[str]) -> list[str]:
    """Append ``complete`` if missing, without mutating ``tools``."""
    return tools if "complete" in tools else [*tools, "complete"]


def _excludes_complete(spec: str | None) -> bool:
    """Whether a ``-...`` spec names ``complete``, so no mode may add it back."""
    if not spec or not spec.startswith("-"):
        return False
    return "complete" in {tool.strip() for tool in spec[1:].split(",")}


def tools_from_setting(
    value: str,
    default_tools: "Callable[[], list[ToolSpec]]",
    *,
    interactive: bool | None = None,
    include_mcp: bool = True,
) -> list[str] | None:
    """The tools a ``TOOL_ALLOWLIST`` value names, or None for the defaults.

    ``default_tools`` is what ``+a`` adds to and ``-a`` removes from. When
    ``interactive`` is given, ``+``/``-`` specs also get the same mode-specific
    defaults as :func:`setup_config_from_cli`: ``interactive_default_tools``
    when ``True``, and ``complete`` when ``False``.

    For callers outside :func:`setup_config_from_cli`, which resolves the value
    itself. Raises :class:`ToolSettingError` for an invalid value.
    """
    if not any(name.strip() for name in value.split(",")):
        return []  # only separators: selects nothing
    spec = _parse_tool_setting(value)
    if spec is None:
        return None
    has_mode = spec.startswith(("+", "-"))
    if has_mode:
        defaults = [t.name for t in default_tools()]
        names, _ = _resolve_relative_allowlist(
            spec,
            defaults,
            interactive=bool(interactive),
            include_mcp=include_mcp,
        )
    else:
        names = [t for t in spec.split(",") if t]
    try:
        expand_tool_allowlist_presets(names)  # rejects a preset mixed with tools
    except ValueError as e:
        raise ToolSettingError(f"Invalid TOOL_ALLOWLIST {value!r}: {e}") from e
    if has_mode and interactive is False and not _excludes_complete(spec):
        names = _add_noninteractive_complete(names)
    return names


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
    # TOOL_ALLOWLIST (env or [env]) is documented to accept the same syntax as
    # --tools ("+x", "-x", "none"), so parse it with the same parser. It still
    # ranks below the CLI flag and below a resumed conversation's tools.
    allowlist_spec = tool_allowlist
    if allowlist_spec is None and saved_tools is None:
        if tools_env := config.get_env("TOOL_ALLOWLIST"):
            if not any(token.strip() for token in tools_env.split(",")):
                # A nonempty env value containing only separators selected no
                # tools before the shared parser; it must not enable defaults.
                allowlist_spec = ""
            else:
                allowlist_spec = _parse_tool_setting(tools_env)
    implicit_watch = (
        existing_chat_config.implicit_watch if existing_chat_config else False
    )
    if allowlist_spec is not None:
        implicit_watch = False
        if allowlist_spec.startswith(("+", "-")):
            default_tools = [tool.name for tool in get_toolchain(None)]
            resolved_tool_allowlist, implicit_watch = _resolve_relative_allowlist(
                allowlist_spec, default_tools, interactive=interactive
            )
        elif allowlist_spec == "":
            # Explicitly empty: disable all tools (--tools none)
            resolved_tool_allowlist = []
        else:
            # Normal mode - CLI override replaces defaults
            resolved_tool_allowlist = [
                tool.strip() for tool in allowlist_spec.split(",") if tool.strip()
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

    # Set tools if not already set or if a CLI override was provided
    if config.chat.tools is None or tool_allowlist is not None:
        config.chat.tools = _normalize_tool_allowlist(resolved_tool_allowlist)
    config.chat.implicit_watch = implicit_watch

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
        persist_chat = replace(
            persist_chat,
            tools=existing_chat_config.tools,
            implicit_watch=existing_chat_config.implicit_watch,
        )
    try:
        persist_chat.save()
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
        if not answer_only and not _excludes_complete(allowlist_spec):
            tools = _add_noninteractive_complete(tools)
        # Only remove a default we actually recorded adding. Saved lists with
        # no provenance predate this feature and remain explicit boundaries.
        if config.chat.implicit_watch:
            tools = [name for name in tools if name != "watch"]
        if tools != list(config.chat.tools):
            config.chat = replace(config.chat, tools=tools)
        logger.debug("Adjusted non-interactive tool allowlist")
    # Runtime-only: a resume that switched models via -m must append a
    # replacement system prompt, as /model does, or the persisted prompt keeps
    # instructions for the previous model and tool format.
    config._cli_resume_model_changed = cli_model_changed if cli_resume_model else None
    # A saved config with an empty log is a first start that failed. There is no
    # conversation to keep on its old model, and no replacement prompt follows.
    log_file = logdir / "conversation.jsonl"
    if cli_model_changed and log_file.exists() and log_file.stat().st_size > 0:
        config._cli_resume_undo = existing_chat_config
    if existing_chat_config is not None:
        # The server leaves a defaulted format unsaved; name the one it used.
        config._cli_resume_saved_format = (
            existing_chat_config.tool_format
            or _get_model_default_tool_format(existing_chat_config.model)
            or "markdown"
        )
    set_config(config)
    return config
