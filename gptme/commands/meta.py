"""
Meta commands: help, setup, plugin, impersonate.
"""

import textwrap
from collections import Counter
from collections.abc import Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ..config import Config
    from ..message import Message
    from ..plugins import GptmePlugin, Plugin

from .base import CommandContext, command

Actions = Literal[
    "log",
    "backtrack",
    "checkpoint",
    "undo",
    "edit",
    "rename",
    "fork",
    "delete",
    "tools",
    "model",
    "models",
    "context",
    "replay",
    "impersonate",
    "summarize",
    "btw",
    "tokens",
    "export",
    "commit",
    "compact",
    "clear",
    "plugin",
    "setup",
    "doctor",
    "permissions",
    "restart",
    "help",
    "exit",
]

action_descriptions: dict[Actions, str] = {
    "undo": "Undo the last action",
    "backtrack": "Rewind conversation to a checkpoint or message index",
    "log": "Show the conversation log",
    "checkpoint": "Manage workspace checkpoints",
    "edit": "Edit the conversation in your editor",
    "rename": "Rename the conversation",
    "fork": "Create a copy of the conversation",
    "delete": "Delete a conversation by ID (alias: /rm)",
    "summarize": "Summarize the conversation",
    "btw": "Ask a side question without saving it: /btw <question>",
    "replay": "Replay tool operations",
    "export": "Export conversation as HTML",
    "model": "Show or switch the current model",
    "models": "List available models",
    "tokens": "Show token usage and costs (alias: /cost)",
    "context": "Show context token breakdown",
    "tools": "Show available tools",
    "commit": "Ask assistant to git commit",
    "compact": "Compact the conversation",
    "impersonate": "Impersonate the assistant",
    "plugin": "Manage plugins",
    "clear": "Clear the terminal screen",
    "setup": "Setup gptme with completions and configuration",
    "doctor": "Run system diagnostics",
    "permissions": "List or remove what this project may do without asking",
    "restart": "Restart gptme, or switch interface: /restart [cli|tui|web]",
    "help": "Show this help message",
    "exit": "Exit the program",
}
COMMANDS = list(action_descriptions.keys())


@command("impersonate", auto_undo=False)
def cmd_impersonate(ctx: CommandContext) -> Generator["Message", None, None]:
    """Impersonate the assistant."""
    from ..message import Message  # fmt: skip
    from ..tools import execute_msg  # fmt: skip

    content = ctx.full_args or input("[impersonate] Assistant: ")
    msg = Message("assistant", content)
    yield msg
    yield from execute_msg(msg)


@command("setup")
def cmd_setup(ctx: CommandContext) -> None:
    """Setup gptme with completions, configuration, and project setup."""
    from ..cli.setup import setup

    setup()


@command("doctor")
def cmd_doctor(ctx: CommandContext) -> None:
    """Run system diagnostics to check gptme health."""
    from ..cli.doctor import doctor

    # Call the plain function, not the click command: the command would parse
    # the chat session's own sys.argv (e.g. `gptme -n ...`) and fail on
    # gptme's options, and its sys.exit() would end the chat. The returned
    # exit code is the health result; Ctrl+C reaches the chat loop as usual.
    doctor()


@command("permissions")
def cmd_permissions(ctx: CommandContext) -> None:
    """List what this project may do without asking, or remove some of it."""
    from ..hooks.project_permissions import describe, forget, load, session_root

    root = session_root()
    entries = describe(load(root))
    if not entries:
        print(f"Nothing is allowed without asking in {root}.")
        return
    if ctx.args and ctx.args[0] == "remove":
        choice = ctx.args[1] if len(ctx.args) == 2 else ""
        if choice == "all":
            chosen = entries
        elif choice.isdecimal() and 0 < int(choice) <= len(entries):
            chosen = [entries[int(choice) - 1]]
        else:
            print("Usage: /permissions remove <number>|all")
            return
        for entry, label in chosen:
            forget(root, entry)
            print(f"gptme asks again before it may {label}.")
        return
    print(f"Allowed without asking in {root}:")
    for number, (_, label) in enumerate(entries, 1):
        print(f"  {number}. {label}")
    print("Remove one with /permissions remove <number>, or all of them with all.")


@command("help")
def cmd_help(ctx: CommandContext) -> None:
    """Show help message."""
    _help()


@dataclass(frozen=True)
class _PluginEntry:
    name: str
    source: Literal["folder", "entrypoint"]
    enabled: bool
    folder: "Plugin | None" = None
    ep_value: str | None = None
    ep_module: str | None = None
    ep_dist: str | None = None
    loaded: "GptmePlugin | None" = None


def _collect_plugin_entries(
    config: "Config",
) -> tuple[list[_PluginEntry], bool, list[str] | None]:
    """Collect folder and entry-point plugins with their enabled status.

    Entry points are inspected purely via importlib.metadata (never calling
    ep.load()) so disabled or unverified packages are never imported.
    Already-loaded GptmePlugin instances are attached from the session
    registry when available.
    """
    from importlib.metadata import entry_points

    from ..plugins import discover_plugins, get_all_plugins
    from ..plugins.entrypoints import ENTRYPOINT_GROUP, _normalize

    plugin_paths, enabled_plugins = config.get_plugin_config()
    enabled_normalized = (
        {_normalize(name) for name in enabled_plugins}
        if enabled_plugins is not None
        else None
    )

    entries: list[_PluginEntry] = []
    folder_status: list[tuple[str, bool]] = []

    if plugin_paths:
        for plugin in discover_plugins(plugin_paths):
            # Folder plugins match like entry-point plugins: hyphen/underscore
            # and case differences are ignored.
            is_enabled = (
                enabled_normalized is None
                or _normalize(plugin.name) in enabled_normalized
            )
            entries.append(
                _PluginEntry(
                    name=plugin.name,
                    source="folder",
                    enabled=is_enabled,
                    folder=plugin,
                )
            )
            folder_status.append((_normalize(plugin.name), is_enabled))

    # Loaded plugins that are not folder plugins, i.e. came from an entry point.
    active_folders = {e.name for e in entries if e.enabled}
    loaded_by_norm = {
        _normalize(p.name): p for p in get_all_plugins() if p.name not in active_folders
    }

    try:
        raw_eps = sorted(entry_points(group=ENTRYPOINT_GROUP), key=lambda ep: ep.name)
    except Exception:
        raw_eps = []

    def ep_module(ep) -> str | None:
        value = str(getattr(ep, "value", ""))
        return getattr(ep, "module", None) or value.split(":")[0].strip() or None

    def ep_aliases(ep) -> set[str]:
        module = ep_module(ep)
        return {_normalize(n) for n in (ep.name, module and module.split(".")[0]) if n}

    alias_counts = Counter(alias for ep in raw_eps for alias in ep_aliases(ep))

    for ep in raw_eps:
        ep_value = str(getattr(ep, "value", ""))
        module = ep_module(ep)
        ep_names = ep_aliases(ep)

        is_enabled = enabled_normalized is None or bool(ep_names & enabled_normalized)

        loaded = None
        if is_enabled:
            loaded = loaded_by_norm.get(_normalize(ep.name))
            # The package name only identifies the plugin if no other entry point
            # uses it; otherwise this could show that one's capabilities.
            for alias in ep_names:
                if loaded is None and alias_counts[alias] == 1:
                    loaded = loaded_by_norm.get(alias)

        # An editable install shows up both as a folder and as an entry point; list
        # it once. Runtime dedups on the manifest name, which is only known after
        # loading, so an entry point that did load separately is kept.
        if loaded is None and any(
            fnorm in ep_names and (fenabled or not is_enabled)
            for fnorm, fenabled in folder_status
        ):
            continue

        dist = getattr(ep, "dist", None)
        ep_dist = None
        if dist is not None:
            # Distribution.name/.version read METADATA lazily and can raise for a
            # damaged install; that must not hide every other plugin.
            try:
                ep_dist = f"{dist.name} {dist.version}"
            except Exception:
                ep_dist = None

        entries.append(
            _PluginEntry(
                name=ep.name,
                source="entrypoint",
                enabled=is_enabled,
                ep_value=ep_value,
                ep_module=module,
                ep_dist=ep_dist,
                loaded=loaded,
            )
        )

    return entries, bool(plugin_paths), enabled_plugins


# An enabled entry point can still be missing from the session: the security scan
# blocked it, its import failed, or its manifest uses an unrelated name.
_PLUGIN_NOT_LOADED_NOTE = (
    "no loaded plugin matches this name (run 'gptme-doctor' to inspect)"
)


def _format_plugin_status(enabled: bool) -> str:
    return "enabled" if enabled else "disabled (not in [plugins].enabled)"


def _find_plugin_entry(
    entries: list[_PluginEntry], plugin_name: str
) -> _PluginEntry | None:
    from ..plugins.entrypoints import _normalize

    for entry in entries:
        if entry.name == plugin_name:
            return entry

    norm = _normalize(plugin_name)
    for entry in entries:
        if _normalize(entry.name) == norm:
            return entry
    # Module aliases last, so they never win over another plugin's own name.
    for entry in entries:
        if (
            entry.source == "entrypoint"
            and entry.ep_module
            and _normalize(entry.ep_module.split(".")[0]) == norm
        ):
            return entry
    return None


def _complete_plugin(partial: str, prev_args: list[str]) -> list[tuple[str, str]]:
    """Complete plugin command subcommands and arguments."""
    completions: list[tuple[str, str]] = []

    if not prev_args:
        # Complete subcommand
        subcommands = [
            ("list", "Show all discovered plugins"),
            ("info", "Show details about a specific plugin"),
        ]
        for cmd, desc in subcommands:
            if cmd.startswith(partial):
                completions.append((cmd, desc))
    elif prev_args[0] == "info":
        # Complete plugin names (folder and entry-point plugins)
        from ..config import get_config

        entries, _, _ = _collect_plugin_entries(get_config())
        for entry in entries:
            if not entry.name.startswith(partial):
                continue
            if entry.source == "folder" and entry.folder is not None:
                desc = str(entry.folder.path)
            else:
                desc = f"entry point: {entry.ep_value}"
            if not entry.enabled:
                desc = f"{desc} (disabled)"
            completions.append((entry.name, desc))

    return completions


@command("plugin", completer=_complete_plugin)
def cmd_plugin(ctx: CommandContext) -> None:
    """Manage plugins - list, show info, check installation status."""
    from ..config import get_config
    from ..util.install import get_plugin_install_command

    config = get_config()

    if not ctx.args:
        print("Usage: /plugin <list|info> [name]")
        print()
        print("Commands:")
        print("  list       Show all discovered plugins")
        print("  info NAME  Show details about a specific plugin")
        return

    subcommand = ctx.args[0]

    if subcommand == "list":
        entries, has_paths, enabled_plugins = _collect_plugin_entries(config)

        if not has_paths and not entries:
            print("No plugin paths configured.")
            print()
            print("Add plugin paths to your config.toml or gptme.toml:")
            print()
            print("[plugins]")
            print('paths = ["path/to/plugin1", "path/to/plugin2"]')
            return

        if not entries:
            print("No plugins discovered in configured paths.")
            return

        if enabled_plugins is not None:
            enabled_count = sum(1 for e in entries if e.enabled)
            disabled_count = len(entries) - enabled_count
            print(
                f"Discovered {len(entries)} plugin(s) "
                f"({enabled_count} enabled, {disabled_count} disabled):"
            )
        else:
            print(f"Discovered {len(entries)} plugin(s):")

        for entry in entries:
            print(f"\n  {entry.name}")
            print(f"    status: {_format_plugin_status(entry.enabled)}")
            if entry.source == "folder" and entry.folder is not None:
                plugin = entry.folder
                print(f"    path: {plugin.path}")
                if plugin.tool_modules:
                    print(f"    tools: {len(plugin.tool_modules)} module(s)")
                if plugin.hook_modules:
                    print(f"    hooks: {len(plugin.hook_modules)} module(s)")
                if plugin.command_modules:
                    print(f"    commands: {len(plugin.command_modules)} module(s)")

                # Check if plugin has dependencies
                pyproject_path = plugin.path.parent / "pyproject.toml"
                if not pyproject_path.exists():
                    # Check one level up for src/ layout
                    pyproject_path = plugin.path.parent.parent / "pyproject.toml"

                if pyproject_path.exists():
                    print("    📦 Has dependencies (needs installation)")
            else:
                print(f"    source: entry point ({entry.ep_value})")
                if entry.ep_dist:
                    print(f"    package: {entry.ep_dist}")
                if entry.loaded is not None:
                    if entry.loaded.provider:
                        print(f"    provider: {entry.loaded.provider.name}")
                    if entry.loaded.tools:
                        print(f"    tools: {len(entry.loaded.tools)} tool(s)")
                    if entry.loaded.tool_modules:
                        print(
                            f"    tool modules: {len(entry.loaded.tool_modules)} module(s)"
                        )
                    if entry.loaded.register_hooks:
                        print("    hooks: provided")
                    if entry.loaded.register_commands:
                        print("    commands: provided")
                elif entry.enabled:
                    print(f"    note: {_PLUGIN_NOT_LOADED_NOTE}")

    elif subcommand == "info":
        if len(ctx.args) < 2:
            print("Usage: /plugin info <plugin_name>")
            return

        plugin_name = ctx.args[1]
        entries, has_paths, _ = _collect_plugin_entries(config)

        if not has_paths and not entries:
            print("No plugin paths configured.")
            return

        selected = _find_plugin_entry(entries, plugin_name)

        if selected is None:
            print(f"Plugin '{plugin_name}' not found.")
            if entries:
                print(f"Available plugins: {', '.join(e.name for e in entries)}")
            return

        print(f"Plugin: {selected.name}")
        if selected.source == "folder" and selected.folder is not None:
            selected_plugin = selected.folder
            print("  Source: folder")
            print(f"  Status: {_format_plugin_status(selected.enabled)}")
            print(f"  Path: {selected_plugin.path}")

            # Check if plugin has dependencies (pyproject.toml)
            pyproject_path = selected_plugin.path.parent / "pyproject.toml"
            if not pyproject_path.exists():
                # Check one level up for src/ layout
                pyproject_path = selected_plugin.path.parent.parent / "pyproject.toml"

            if pyproject_path.exists():
                print(f"\n  📦 Plugin package: {pyproject_path.parent}")

                # Show installation instructions
                install_cmd = get_plugin_install_command(pyproject_path.parent)
                print("\n  To install dependencies, run:")
                print(textwrap.indent(install_cmd, " " * 4))

            if selected_plugin.tool_modules:
                print(f"\n  Tool modules ({len(selected_plugin.tool_modules)}):")
                for module in selected_plugin.tool_modules:
                    print(f"    - {module}")

            if selected_plugin.hook_modules:
                print(f"\n  Hook modules ({len(selected_plugin.hook_modules)}):")
                for module in selected_plugin.hook_modules:
                    print(f"    - {module}")

            if selected_plugin.command_modules:
                print(f"\n  Command modules ({len(selected_plugin.command_modules)}):")
                for module in selected_plugin.command_modules:
                    print(f"    - {module}")
        else:
            print("  Source: entry point (gptme.plugins)")
            print(f"  Target: {selected.ep_value}")
            if selected.ep_dist:
                print(f"  Package: {selected.ep_dist}")
            print(f"  Status: {_format_plugin_status(selected.enabled)}")
            if selected.enabled:
                if selected.loaded is not None:
                    if selected.loaded.provider:
                        print(f"  Provider: {selected.loaded.provider.name}")
                    if selected.loaded.tools:
                        print(f"\n  Tools ({len(selected.loaded.tools)}):")
                        for tool in selected.loaded.tools:
                            print(f"    - {tool.name}")
                    if selected.loaded.tool_modules:
                        print(
                            f"\n  Tool modules ({len(selected.loaded.tool_modules)}):"
                        )
                        for module in selected.loaded.tool_modules:
                            print(f"    - {module}")
                    if selected.loaded.register_hooks:
                        print("  Hooks: provided")
                    if selected.loaded.register_commands:
                        print("  Commands: provided")
                else:
                    print(f"  Note: {_PLUGIN_NOT_LOADED_NOTE}")

    else:
        print(f"Unknown subcommand: {subcommand}")
        print("Available commands: list, info")


def _gen_help(
    incl_langtags: bool = True, *, session: bool = False
) -> Generator[str, None, None]:
    """Generate help text.

    With ``session=True`` (the in-chat ``/help``), list only commands this
    session can run: curated entries whose command is not registered, or whose
    owning tool is not loaded (e.g. ``/commit`` without ``autocommit``), are
    omitted. Without a session (``gptme --help``), every curated entry is shown.
    """
    from .base import get_commands_with_descriptions  # fmt: skip

    # Commands registered outside the curated list above (e.g. /snapshot,
    # /account, and tool-owned ones like /skills or /lesson when their tool is
    # loaded) must show up too, or /help understates what the session can run.
    registered = get_commands_with_descriptions()
    curated = set(action_descriptions)
    extra = [(name, desc) for name, desc in registered if name not in curated]
    curated_entries = list(action_descriptions.items())
    if session:
        from .base import get_user_commands  # fmt: skip

        enabled = {cmd.lstrip("/") for cmd in get_user_commands()}
        curated_entries = [(c, d) for c, d in curated_entries if c in enabled]
    entries = curated_entries + extra

    yield "Available commands:"
    max_cmdlen = max(len(cmd) for cmd, _ in entries)
    for cmd, desc in entries:
        yield f"  /{cmd.ljust(max_cmdlen)}  {desc}"

    yield "\b"
    yield "Keyboard shortcuts:"
    yield "  Ctrl+X Ctrl+E  Edit prompt in your editor"
    yield "  Ctrl+J         Insert a new line without executing the prompt"

    if incl_langtags:
        from ..tools import get_tools  # fmt: skip

        yield ""
        yield "To execute code with supported tools, use the following syntax:"
        yield "  /<langtag> <code>"
        yield ""
        yield "Example:"
        yield "  /shell echo hello"
        yield "  /py print('hello')"
        yield ""
        yield "Supported langtags:"
        for tool in get_tools():
            if tool.block_types:
                yield f"  - {tool.block_types[0]}" + (
                    f"  (alias: {', '.join(tool.block_types[1:])})"
                    if len(tool.block_types) > 1
                    else ""
                )


def _help():
    """Print help message."""
    for line in _gen_help(session=True):
        print(line)
