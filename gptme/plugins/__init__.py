"""
Plugin system for gptme.

Provides a simple folder-based plugin discovery mechanism where each plugin
is a directory containing:

- __init__.py (plugin metadata)
- tools/ (optional: tool modules)
- hooks/ (optional: hook modules)
- commands/ (optional: command modules - future)

Plugins are discovered from configured paths and loaded similarly to how
custom tools currently work via TOOL_MODULES.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

# Use the global console from gptme.util (redirected to stderr in ACP mode)
# instead of creating a separate instance that would default to stdout.
from gptme.util import console

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ..config import Config

logger = logging.getLogger(__name__)

# Cache for discovered plugins to avoid repeated discovery
_plugin_cache: dict[tuple[Path, ...], list[Plugin]] = {}

# Track which plugins have been logged as loaded (to avoid duplicate logs)
_loaded_plugins: set[str] = set()

from .plugin import GptmePlugin, normalize_plugin_name
from .registry import (
    discover_all_plugins,
    get_all_plugins,
)

__all__ = [
    "GptmePlugin",
    "Plugin",
    "discover_all_plugins",
    "discover_plugins",
    "get_all_plugins",
    "get_plugin_tool_modules",
    "register_plugin_hooks",
    "register_plugin_commands",
    "detect_install_environment",
    "get_install_instructions",
]


@dataclass
class Plugin:
    """Represents a discovered plugin with its components."""

    name: str
    path: Path

    # Module names for discovered components
    tool_modules: list[str] = field(default_factory=list)
    hook_modules: list[str] = field(default_factory=list)
    command_modules: list[str] = field(default_factory=list)


# Errors that mean "this entry is not there" rather than "could not look".
_MISSING_ERRNOS = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG}


def _stat(path: Path) -> os.stat_result | None:
    """``os.stat`` that returns None only when the entry is truly missing.

    Any other ``OSError`` (``EACCES``, ``EIO``, a stale mount) propagates so the
    caller can skip the entry *and* decline to cache the result. ``Path.exists()``
    and ``Path.is_dir()`` cannot be used for that: on Python >= 3.14 they return
    False on ``EACCES`` instead of raising, which looks like a missing entry.
    """
    try:
        return os.stat(path)
    except ValueError:  # embedded NUL
        return None
    except OSError as e:
        if e.errno in _MISSING_ERRNOS:
            return None
        raise


def _exists(path: Path) -> bool:
    return _stat(path) is not None


def _is_dir(path: Path) -> bool:
    st = _stat(path)
    return st is not None and stat.S_ISDIR(st.st_mode)


def _py_files(directory: Path) -> list[Path]:
    """``directory.glob("*.py")`` that raises on an unreadable directory."""
    return [f for f in directory.iterdir() if f.name.endswith(".py")]


def discover_plugins(
    plugin_paths: list[Path], *, config: Config | None = None
) -> list[Plugin]:
    """
    Discover plugins from the given search paths with smart src/ layout detection.

    For each path, tries in order:

    1. If path itself is a plugin (has __init__.py + tools/hooks/commands), load it
    2. If path has pyproject.toml + src/ subdirectory, search src/ for plugins
    3. Otherwise search for plugin directories in the path

    A valid plugin is a directory containing:

    - __init__.py (makes it a Python package)
    - At least one of: tools/, hooks/, commands/ subdirectories

    Args:
        plugin_paths: List of paths to search for plugins
        config: Effective configuration, or the global config if omitted

    Returns:
        List of discovered Plugin instances
    """
    # Loading a plugin dir prepends to sys.path, so the off switch has to stop
    # here: an allowlist applied to the results would be too late.
    from ..config import get_config

    if (config if config is not None else get_config()).plugins_disabled():
        return []

    # Check cache first (keyed by resolved paths)
    def _resolve(p: Path) -> Path:
        try:
            return p.resolve()
        except (OSError, RuntimeError, ValueError):  # loop, ENAMETOOLONG, NUL
            return p

    cache_key = tuple(_resolve(p) for p in plugin_paths)
    if cache_key in _plugin_cache:
        return _plugin_cache[cache_key]

    plugins: list[Plugin] = []
    # Set when a path or child is skipped as unreadable: such a result may be
    # transient, so it is not cached (gptme/gptme#6873).
    complete = True

    for search_path in plugin_paths:
        try:
            if not _exists(search_path):
                logger.debug(f"Plugin search path does not exist: {search_path}")
                continue
            if not _is_dir(search_path):
                logger.warning(f"Plugin search path is not a directory: {search_path}")
                continue
        except OSError as e:
            # Could not even stat it (EACCES on a parent, a stale mount): skip it
            # without aborting startup, and without caching the empty result.
            complete = False
            logger.warning(
                f"Plugin search path is not readable, skipping: {search_path} ({e})"
            )
            continue

        logger.debug(f"Searching for plugins in: {search_path}")

        try:
            found, path_complete = _discover_plugins_in(search_path)
            plugins.extend(found)
            complete = complete and path_complete
        except OSError as e:
            complete = False
            # A directory can be stat-able but not searchable (mode 000, no
            # execute bit): os.path.exists/isdir succeed on the directory
            # itself, while listing it or stat-ing a child raises EACCES.
            logger.warning(
                f"Plugin search path is not readable, skipping: {search_path} ({e})"
            )

    # Cache for subsequent calls, unless an unreadable path was skipped: caching
    # that would hide its plugins until restart once it becomes readable again.
    if complete:
        _plugin_cache[cache_key] = plugins
    return plugins


def _discover_plugins_in(search_path: Path) -> tuple[list[Plugin], bool]:
    """Discover plugins inside one configured search path.

    Returns the plugins and whether the search was complete (no child was
    skipped as unreadable).

    The caller has already checked that ``search_path`` exists and is a
    directory. Raises ``OSError`` (e.g. ``EACCES``) if the path itself cannot
    be listed; the caller skips such a path with a warning instead of aborting
    startup. A child that cannot be searched is skipped on its own, so the
    remaining children of the path are still discovered.
    """
    plugins: list[Plugin] = []

    # Strategy 1: Check if path itself is a plugin
    if _is_plugin_dir(search_path):
        plugin = _load_plugin(search_path)
        if plugin:
            plugins.append(plugin)
            logger.debug(f"Discovered plugin: {plugin.name}")
        return plugins, True

    # Strategy 2: Check for src/ layout (pyproject.toml + src/ directory)
    if _exists(search_path / "pyproject.toml") and _exists(search_path / "src"):
        logger.debug(f"Detected src/ layout in {search_path}")
        unreadable: list[Path] = []
        for package in _src_layout_packages(search_path, unreadable):
            plugin = _load_plugin(package)
            if plugin:
                plugin.tool_modules = _src_package_tool_modules(package, plugin)
                plugins.append(plugin)
                logger.debug(f"Discovered plugin: {plugin.name}")
        return plugins, not unreadable

    # Strategy 3: Search for plugin directories in the path
    complete = True
    for plugin_dir in search_path.iterdir():
        # A child can be stat-able but not searchable (mode 000, no execute
        # bit): skip only that entry, so one bad directory does not discard
        # its siblings.
        plugin = None
        skipped: list[Path] = []
        try:
            if not _is_dir(plugin_dir):
                continue
            if _is_plugin_dir(plugin_dir):
                plugin = _load_plugin(plugin_dir)
            elif _is_src_layout_plugin(plugin_dir, skipped):
                # src-layout pip package (e.g. gptme-tts with src/gptme_tts/)
                plugin = _load_src_layout_plugin(plugin_dir, skipped)
        except OSError as e:
            logger.warning(f"Skipping unreadable plugin directory {plugin_dir}: {e}")
            complete = False
            continue
        if skipped:
            complete = False
        if plugin:
            plugins.append(plugin)
            logger.debug(f"Discovered plugin: {plugin.name}")

    return plugins, complete


def _is_plugin_dir(path: Path) -> bool:
    """
    Check if a directory is a valid plugin.

    A valid plugin must be a Python package (__init__.py exists).
    Component directories (tools/, hooks/, commands/) are optional.
    """
    return _exists(path / "__init__.py")


def _src_layout_packages(path: Path, skipped: list[Path] | None = None) -> list[Path]:
    """Return importable packages under a ``src/`` directory, if any.

    Supports the standard src-layout used by pip-installable plugins
    (``pyproject.toml`` + ``src/<package>/__init__.py``).

    With ``skipped`` given, a package that cannot be probed (``EACCES``) is
    appended to it and left out, so readable siblings are still returned and the
    caller can tell the result is incomplete. Without it the error propagates.
    """
    src_dir = path / "src"
    if not _exists(path / "pyproject.toml") or not _is_dir(src_dir):
        return []
    packages = []
    for child in sorted(src_dir.iterdir()):
        try:
            if _is_dir(child) and _exists(child / "__init__.py"):
                packages.append(child)
        except OSError as e:
            if skipped is None:
                raise
            logger.warning(f"Skipping unreadable plugin package {child}: {e}")
            skipped.append(child)
    return packages


def _is_src_layout_plugin(path: Path, skipped: list[Path] | None = None) -> bool:
    """Check if a directory is a src-layout pip package containing packages."""
    return bool(_src_layout_packages(path, skipped))


def _src_package_tool_modules(package: Path, inner: Plugin) -> list[str]:
    """Tool modules for a package of a src-layout plugin.

    Tool discovery walks the package itself, which finds top-level ToolSpecs and
    every regular subpackage. Only modules of a ``tools/`` directory without
    ``__init__.py`` are invisible to that walk and have to be listed.
    """
    walked = f"{package.name}.tools"
    return [package.name, *(m for m in inner.tool_modules if m != walked)]


def _load_src_layout_plugin(
    plugin_path: Path, skipped: list[Path] | None = None
) -> Plugin | None:
    """Load a src-layout plugin (``pyproject.toml`` + ``src/<package>/``).

    Each inner package is registered as a tool module so its top-level
    :class:`~gptme.tools.base.ToolSpec` instances are discovered. The plugin
    keeps the *directory* name (e.g. ``gptme-tts``) so allowlists match, while
    the tool modules use the *package* name (e.g. ``gptme_tts``).
    """
    packages = _src_layout_packages(plugin_path, skipped)
    if not packages:
        return None

    src_dir = plugin_path / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    plugin = Plugin(name=plugin_path.name, path=plugin_path)
    for package in packages:
        logger.debug(f"  Found src-layout package: {package.name}")
        # Also pick up the package's hooks/ and commands/ subpackages, as the
        # direct-path strategy does; otherwise hook-only or hook+tool plugins
        # (e.g. gptme-lsp's post-save hook) load without their hooks.
        inner = _load_plugin(package)
        if inner:
            plugin.tool_modules.extend(_src_package_tool_modules(package, inner))
            plugin.hook_modules.extend(inner.hook_modules)
            plugin.command_modules.extend(inner.command_modules)
    return plugin


def _load_plugin(plugin_path: Path) -> Plugin | None:
    """
    Load a plugin from a directory.

    Inspects the plugin directory structure and discovers available components.
    """
    plugin_name = plugin_path.name

    # Ensure plugin is importable by adding parent to sys.path if needed
    plugin_parent = plugin_path.parent
    if str(plugin_parent) not in sys.path:
        sys.path.insert(0, str(plugin_parent))

    plugin = Plugin(name=plugin_name, path=plugin_path)

    # Discover tools
    tools_dir = plugin_path / "tools"
    if _is_dir(tools_dir):
        if _exists(tools_dir / "__init__.py"):
            # tools/ is a package, check if it contains any tool files
            tool_files = [
                f
                for f in _py_files(tools_dir)
                if f.name != "__init__.py" and not f.name.startswith("_")
            ]
            if tool_files:
                # Has actual tool files, register the package module
                plugin.tool_modules.append(f"{plugin_name}.tools")
                logger.debug(f"  Found tools package: {plugin_name}.tools")
            else:
                logger.debug(f"  Skipping empty tools package: {plugin_name}.tools")
        else:
            # tools/ is a directory with individual modules
            for tool_file in _py_files(tools_dir):
                if tool_file.name.startswith("_"):
                    continue
                module_name = f"{plugin_name}.tools.{tool_file.stem}"
                plugin.tool_modules.append(module_name)
                logger.debug(f"  Found tool module: {module_name}")

    # Discover hooks
    hooks_dir = plugin_path / "hooks"
    if _is_dir(hooks_dir):
        if _exists(hooks_dir / "__init__.py"):
            # hooks/ is a package, check if it contains any hook files
            hook_files = [
                f
                for f in _py_files(hooks_dir)
                if f.name != "__init__.py" and not f.name.startswith("_")
            ]
            if hook_files:
                # Has actual hook files, register the package module
                plugin.hook_modules.append(f"{plugin_name}.hooks")
                logger.debug(f"  Found hooks package: {plugin_name}.hooks")
            else:
                logger.debug(f"  Skipping empty hooks package: {plugin_name}.hooks")
        else:
            # hooks/ is a directory with individual modules
            for hook_file in _py_files(hooks_dir):
                if hook_file.name.startswith("_"):
                    continue
                module_name = f"{plugin_name}.hooks.{hook_file.stem}"
                plugin.hook_modules.append(module_name)
                logger.debug(f"  Found hook module: {module_name}")

    # Discover commands
    commands_dir = plugin_path / "commands"
    if _is_dir(commands_dir):
        if _exists(commands_dir / "__init__.py"):
            # commands/ is a package, check if it contains any command files
            command_files = [
                f
                for f in _py_files(commands_dir)
                if f.name != "__init__.py" and not f.name.startswith("_")
            ]
            if command_files:
                # Has actual command files, register the package module
                plugin.command_modules.append(f"{plugin_name}.commands")
                logger.debug(f"  Found commands package: {plugin_name}.commands")
            else:
                logger.debug(
                    f"  Skipping empty commands package: {plugin_name}.commands"
                )
        else:
            # commands/ is a directory with individual modules
            for command_file in _py_files(commands_dir):
                if command_file.name.startswith("_"):
                    continue
                module_name = f"{plugin_name}.commands.{command_file.stem}"
                plugin.command_modules.append(module_name)
                logger.debug(f"  Found command module: {module_name}")

    return plugin


def _mark_plugin_loaded(plugin: Plugin) -> bool:
    """Mark a plugin as loaded, return True if newly loaded."""
    if plugin.name not in _loaded_plugins:
        _loaded_plugins.add(plugin.name)
        return True
    return False


def _enabled_matcher(enabled_plugins: list[str] | None) -> Callable[[str], bool]:
    """Return a predicate telling whether a folder plugin is in the allowlist.

    Folder plugins are matched like entry-point plugins: hyphen/underscore and
    case differences are ignored (see :func:`~gptme.plugins.plugin.normalize_plugin_name`).
    ``None`` enables every plugin, an empty allowlist enables none.
    """
    if enabled_plugins is None:
        return lambda name: True
    normalized = {normalize_plugin_name(n) for n in enabled_plugins}
    return lambda name: normalize_plugin_name(name) in normalized


def get_plugin_tool_modules(
    plugin_paths: list[Path],
    enabled_plugins: list[str] | None = None,
) -> list[str]:
    """
    Get tool module names from all enabled plugins.

    This integrates with the existing tool discovery system by returning
    module names that can be passed to _discover_tools().

    Args:
        plugin_paths: Paths to search for plugins
        enabled_plugins: Optional allowlist of plugin names (None = all)

    Returns:
        List of module names containing tools (e.g., "my_plugin.tools")
    """
    import importlib
    import time

    plugins = discover_plugins(plugin_paths)
    is_enabled = _enabled_matcher(enabled_plugins)

    tool_modules: list[str] = []
    newly_loaded: list[str] = []
    load_times: dict[str, float] = {}
    for plugin in plugins:
        # Apply allowlist if provided
        if not is_enabled(plugin.name):
            logger.debug(f"Skipping plugin {plugin.name}: not in allowlist")
            continue

        # Track newly loaded plugins
        if _mark_plugin_loaded(plugin):
            newly_loaded.append(plugin.name)
            # Import the plugin's tool modules now so we can attribute import
            # time per plugin; tool discovery later hits sys.modules for free.
            start = time.monotonic()
            for mod in plugin.tool_modules:
                try:
                    importlib.import_module(mod)
                except Exception:
                    # errors are surfaced by tool discovery, which imports again
                    logger.debug("Failed to import %s", mod, exc_info=True)
            load_times[plugin.name] = time.monotonic() - start

        # Add plugin's tool modules
        tool_modules.extend(plugin.tool_modules)

    # Log all newly loaded plugins in one line, with init times for slow ones
    if newly_loaded:

        def _fmt(name: str) -> str:
            label = f"[green]{name}[/green]"
            if (t := load_times.get(name, 0.0)) > 0.2:
                label += f" [yellow]({t:.1f}s)[/yellow]"
            return label

        console.log(f"Using plugins {', '.join(_fmt(p) for p in newly_loaded)}")

    if tool_modules:
        logger.debug(f"Loaded {len(tool_modules)} tool modules")
    return tool_modules


def register_plugin_hooks(
    plugin_paths: list[Path],
    enabled_plugins: list[str] | None = None,
) -> None:
    """
    Register hooks from all enabled plugins.

    Discovers plugins, imports their hook modules, and calls their register()
    functions to register hooks with the gptme hook system.

    Args:
        plugin_paths: Paths to search for plugins
        enabled_plugins: Optional allowlist of plugin names (None = all)
    """
    plugins = discover_plugins(plugin_paths)
    is_enabled = _enabled_matcher(enabled_plugins)

    hooks_registered = 0
    for plugin in plugins:
        # Apply allowlist if provided
        if not is_enabled(plugin.name):
            logger.debug(f"Skipping plugin {plugin.name}: not in allowlist")
            continue

        # Mark plugin as loaded (once across all component types)
        if plugin.hook_modules:
            _mark_plugin_loaded(plugin)

        # Register hooks from each module
        for module_name in plugin.hook_modules:
            try:
                # Import the hook module
                module = __import__(module_name, fromlist=["register"])

                # Call the module's register() function if it exists
                if hasattr(module, "register"):
                    module.register()
                    hooks_registered += 1
                    logger.debug(f"Registered hooks from {module_name}")
                else:
                    logger.warning(
                        f"Hook module {module_name} has no register() function"
                    )

            except Exception as e:
                logger.error(f"Failed to register hooks from {module_name}: {e}")

    if hooks_registered:
        logger.debug(f"Registered {hooks_registered} hook modules from plugins")


def register_plugin_commands(
    plugin_paths: list[Path],
    enabled_plugins: list[str] | None = None,
) -> None:
    """
    Register commands from all enabled plugins.

    Discovers plugins, imports their command modules, and calls their register()
    functions to register commands with the gptme command system.

    Args:
        plugin_paths: Paths to search for plugins
        enabled_plugins: Optional allowlist of plugin names (None = all)
    """
    plugins = discover_plugins(plugin_paths)
    is_enabled = _enabled_matcher(enabled_plugins)

    commands_registered = 0
    for plugin in plugins:
        # Apply allowlist if provided
        if not is_enabled(plugin.name):
            logger.debug(f"Skipping plugin {plugin.name}: not in allowlist")
            continue

        # Mark plugin as loaded (once across all component types)
        if plugin.command_modules:
            _mark_plugin_loaded(plugin)

        # Register commands from each module
        for module_name in plugin.command_modules:
            try:
                # Import the command module
                module = __import__(module_name, fromlist=["register"])

                # Call the module's register() function if it exists
                if hasattr(module, "register"):
                    module.register()
                    commands_registered += 1
                    logger.debug(f"Registered commands from {module_name}")
                else:
                    logger.warning(
                        f"Command module {module_name} has no register() function"
                    )

            except Exception as e:
                logger.error(f"Failed to register commands from {module_name}: {e}")

    if commands_registered:
        logger.debug(f"Registered {commands_registered} command modules from plugins")


def detect_install_environment() -> str:
    """
    Detect how gptme is installed.

    Returns:
        Environment type: 'pipx', 'uvx', 'venv', or 'system'
    """
    import os

    # Check for pipx
    if os.environ.get("PIPX_HOME") or "pipx/venvs" in sys.prefix:
        return "pipx"

    # Check for uvx (comprehensive cross-platform detection to avoid false positives)
    if (
        "/.uv/" in sys.prefix
        or "\\.uv\\" in sys.prefix
        or "/uv/" in sys.prefix
        or "\\uv\\" in sys.prefix
        or sys.prefix.endswith("/.uv")
        or sys.prefix.endswith("\\.uv")
        or sys.prefix.endswith("/uv")
        or sys.prefix.endswith("\\uv")
        or os.environ.get("UV_HOME")
    ):
        return "uvx"

    # Check for virtualenv
    if sys.prefix != sys.base_prefix:
        return "venv"

    return "system"


def get_install_instructions(plugin_path: Path, env_type: str | None = None) -> str:
    """
    Get installation instructions for a plugin based on the environment.

    Args:
        plugin_path: Path to the plugin directory (with pyproject.toml)
        env_type: Environment type ('pipx', 'uvx', 'venv', 'system').
                  If None, auto-detects using detect_install_environment()

    Returns:
        Installation command string
    """
    if env_type is None:
        env_type = detect_install_environment()

    if env_type == "pipx":
        return f"pipx inject gptme {plugin_path}"
    if env_type == "uvx":
        # Note: uvx doesn't have inject yet, may need different approach
        return f"uv pip install --system -e {plugin_path}"
    if env_type == "venv":
        return f"pip install -e {plugin_path}"
    # system
    return f"pip install --user -e {plugin_path}"
