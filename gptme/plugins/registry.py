"""Unified plugin registry.

Merges plugins from all discovery mechanisms into a single list:
1. Folder-based plugins (from configured paths)
2. Entry-point plugins (``gptme.plugins`` group)
3. Legacy provider entry points (``gptme.providers`` group, backward compat)
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import threading
from typing import TYPE_CHECKING

from .entrypoints import discover_entrypoint_plugins
from .plugin import GptmePlugin, normalize_plugin_name

if TYPE_CHECKING:
    from pathlib import Path

    from ..config import Config

logger = logging.getLogger(__name__)

_all_plugins: list[GptmePlugin] = []
_initialized = False
_registry_generation = 0
_initialized_plugins: set[str] = set()
_initializing_plugins: set[str] = set()
# Protects short registry state transitions (plugin scanning, init claims,
# result publication, and resets). Never held while running external
# ``p.init(config)`` callbacks so callbacks can join worker threads that call
# ``discover_all_plugins()`` or ``clear_registry()`` without deadlocking.
_discovery_lock = threading.RLock()


def get_all_plugins() -> list[GptmePlugin]:
    """Return all discovered plugins.

    Returns an empty list if :func:`discover_all_plugins` has not been called.
    """
    with _discovery_lock:
        return list(_all_plugins)


def get_active_plugins(config: Config | None = None) -> list[GptmePlugin]:
    """Return plugins active for *config* (defaults to the current context config).

    Folder-based plugins are resolved from ``config.get_plugin_config()`` so
    revoking a project's trust or switching workspaces in a long-running server
    never leaks startup-cwd or revoked project plugins into later steps.
    Entry-point plugins come from :func:`get_all_plugins` and are filtered by
    the current allowlist.
    """
    if config is None:
        from ..config import get_config

        config = get_config()

    folder_paths, enabled = config.get_plugin_config()
    enabled_norm = (
        frozenset(normalize_plugin_name(name) for name in enabled)
        if enabled is not None
        else None
    )

    plugins: list[GptmePlugin] = []
    if folder_paths:
        from . import discover_plugins

        plugins.extend(
            _folder_plugin_to_gptme_plugin(fp)
            for fp in discover_plugins(folder_paths)
            if enabled_norm is None or normalize_plugin_name(fp.name) in enabled_norm
        )

    folder_names = {p.name for p in plugins}
    for plugin in get_all_plugins():
        if plugin._folder_path is not None:
            continue
        if plugin.name in folder_names:
            continue
        # An entry-point plugin may be enabled by its manifest name, entry-point
        # name or package name (see discover_entrypoint_plugins).
        if enabled_norm is not None and not (
            {normalize_plugin_name(plugin.name), *plugin._entrypoint_names}
            & enabled_norm
        ):
            continue
        plugins.append(plugin)

    return plugins


def discover_all_plugins(
    folder_paths: list[Path] | None = None,
    enabled_plugins: list[str] | None = None,
    errors: list[tuple[str, Exception]] | None = None,
) -> list[GptmePlugin]:
    """Run all discovery mechanisms and merge results.

    Short registry state transitions (descriptor discovery, init claims, and
    result publication) are serialized under the discovery lock, while plugin
    ``init()`` callbacks run outside the lock so callbacks can safely join
    worker threads that call :func:`discover_all_plugins` or
    ``clear_registry()`` without deadlocking.

    Both same-thread reentry and cross-thread concurrent discovery are
    wait-free with respect to in-flight ``init()`` callbacks: any plugin
    already initializing is skipped without blocking or running a second
    ``init()``, is not marked initialized until its callback returns, and
    is omitted from the returned list while its ``init()`` is still
    running. The caller running that ``init()`` publishes the plugin once
    it finishes (or the next :func:`discover_all_plugins` call does after
    a ``clear_registry()`` reset). Calling ``clear_registry()`` advances
    the registry generation without waiting on in-flight callbacks and
    invalidates their stale results.

    Args:
        folder_paths: Paths to search for folder-based plugins.
        enabled_plugins: Optional allowlist (None = all). Entry-point plugins
            match by entry-point or package name, folder plugins by folder name;
            both ignore case and hyphen/underscore differences. Legacy
            ``gptme.providers`` plugins match by exact name.
        errors: Optional sink for per-plugin failures that discovery normally
            tolerates (and only logs): entry points that fail to load or
            coerce, and plugin-level ``init()`` exceptions. Tolerant runtime
            callers omit it; diagnostics (gptme-doctor) pass a list so a
            broken plugin is reported instead of silently omitted from the
            returned list.

    Returns:
        List of all discovered :class:`GptmePlugin` instances.
    """
    global _initialized
    from ..config import get_config

    with _discovery_lock:
        generation = _registry_generation
        plugins = _collect_plugins_locked(folder_paths, enabled_plugins, errors)
        config = get_config()
        if generation != _registry_generation:
            return list(_all_plugins)

    for p in plugins:
        if not p.init:
            continue

        with _discovery_lock:
            if generation != _registry_generation:
                return list(_all_plugins)
            if p.name in _initialized_plugins or p.name in _initializing_plugins:
                continue
            # Claim initialization outside the lock so concurrent/reentrant
            # callers skip this plugin without blocking or double-initializing.
            _initializing_plugins.add(p.name)

        init_succeeded = False
        aborted_by_reset = False
        try:
            p.init(config)
            init_succeeded = True
        except Exception as exc:
            logger.warning("Plugin %r init failed: %s", p.name, exc)
            if errors is not None:
                errors.append((p.name, exc))
        finally:
            with _discovery_lock:
                _initializing_plugins.discard(p.name)
                if generation != _registry_generation:
                    aborted_by_reset = True
                elif init_succeeded:
                    _initialized_plugins.add(p.name)

        # A reset during init invalidates this discovery, including its init
        # success. Do not continue initializing or overwrite post-reset state.
        if aborted_by_reset:
            with _discovery_lock:
                return list(_all_plugins)

    with _discovery_lock:
        if generation != _registry_generation:
            return list(_all_plugins)
        ready = [p for p in plugins if p.name not in _initializing_plugins]
        _all_plugins[:] = ready
        _initialized = True
        return list(ready)


def _collect_plugins_locked(
    folder_paths: list[Path] | None,
    enabled_plugins: list[str] | None,
    errors: list[tuple[str, Exception]] | None,
) -> list[GptmePlugin]:
    plugins: list[GptmePlugin] = []
    enabled_set = frozenset(enabled_plugins) if enabled_plugins is not None else None
    # Folder plugins match the allowlist like entry-point plugins do:
    # hyphen/underscore and case differences are ignored.
    enabled_normalized = (
        frozenset(normalize_plugin_name(name) for name in enabled_plugins)
        if enabled_plugins is not None
        else None
    )

    # 1. Folder plugins
    if folder_paths:
        from . import discover_plugins

        plugins.extend(
            _folder_plugin_to_gptme_plugin(fp)
            for fp in discover_plugins(folder_paths)
            if enabled_normalized is None
            or normalize_plugin_name(fp.name) in enabled_normalized
        )

    # 2. Entry-point plugins (new gptme.plugins group)
    # Pass the allowlist down so disabled plugins are never imported — loading
    # an entry point imports its whole package, which can take seconds for
    # plugins with heavy dependencies.
    # Dedup against folder plugins — an editable-install (pip install -e .) will
    # register the same plugin both as a folder plugin and an entry-point plugin.
    folder_names = {p.name for p in plugins}
    for ep_plugin in discover_entrypoint_plugins(enabled_set, errors=errors):
        if ep_plugin.name in folder_names:
            # Warn if the entry-point version has capabilities the folder adapter doesn't carry
            if ep_plugin.provider or ep_plugin.tools:
                logger.debug(
                    "Folder plugin %r shadows entry-point plugin with non-empty "
                    "provider/tools — those capabilities will be skipped. "
                    "If this is not an editable-install, update your plugin manifest.",
                    ep_plugin.name,
                )
        else:
            plugins.append(ep_plugin)

    # 3. Legacy provider entry points (gptme.providers)
    # Only include if not already registered via gptme.plugins
    # An empty allowlist (``[plugins] enabled = []``) loads nothing, so skip
    # discovery: it imports every installed provider package via ``ep.load()``.
    if enabled_set is None or enabled_set:
        known_names = {p.name for p in plugins}
        plugins.extend(
            p
            for p in _discover_legacy_provider_plugins()
            if p.name not in known_names
            and (enabled_set is None or p.name in enabled_set)
        )

    return plugins


def clear_registry() -> None:
    """Clear the plugin registry.  Useful in tests.

    Takes the discovery lock briefly to advance the registry generation and
    clear published state without waiting on any in-flight plugin ``init()``
    callbacks (which execute outside the lock). Any in-progress init markers
    remain until their callbacks return so concurrent/nested discovery does
    not re-enter an active callback; their pre-reset results are discarded and
    later discovery retries initialization in the new registry generation.
    """
    global _initialized, _registry_generation
    from .entrypoints import clear_entrypoint_cache

    with _discovery_lock:
        _registry_generation += 1
        _all_plugins.clear()
        _initialized_plugins.clear()
        _initialized = False
        # Clear the discovery cache before another caller can repopulate the
        # registry from its pre-reset entries.
        clear_entrypoint_cache()


def _folder_plugin_to_gptme_plugin(plugin: Plugin) -> GptmePlugin:
    """Adapt a folder-based Plugin to the unified GptmePlugin interface."""
    return GptmePlugin(
        name=plugin.name,
        _folder_path=plugin.path,
        tool_modules=list(plugin.tool_modules),
        register_hooks=_make_hook_registrar(plugin.hook_modules)
        if plugin.hook_modules
        else None,
        register_commands=_make_command_registrar(plugin.command_modules)
        if plugin.command_modules
        else None,
    )


def register_component(module_name: str, kind: str) -> bool:
    """Import a plugin's hook or command module and call its ``register()``.

    A package without its own ``register()`` (e.g. an empty ``__init__.py``) has
    the ``register()`` of each of its modules called instead. Returns whether
    anything was registered; problems are logged, not raised.
    """
    try:
        module = importlib.import_module(module_name)
    except Exception as e:
        logger.error("Failed to register %ss from %s: %s", kind, module_name, e)
        return False

    if hasattr(module, "register"):
        try:
            module.register()
        except Exception as e:
            logger.error("Failed to register %ss from %s: %s", kind, module_name, e)
            return False
        logger.debug("Registered %ss from %s", kind, module_name)
        return True

    registered = False
    failed = False
    for info in pkgutil.iter_modules(getattr(module, "__path__", [])):
        if info.name.startswith("_"):
            continue
        name = f"{module_name}.{info.name}"
        try:
            submodule = importlib.import_module(name)
            if hasattr(submodule, "register"):
                submodule.register()
                registered = True
                logger.debug("Registered %ss from %s", kind, name)
        except Exception as e:
            failed = True
            logger.error("Failed to register %ss from %s: %s", kind, name, e)
    if not registered and not failed:
        logger.warning(
            "%s module %s has no register() function", kind.capitalize(), module_name
        )
    return registered


def _make_hook_registrar(hook_modules: list[str]):
    """Create a callable that registers hooks from the given module names."""
    hook_modules = list(hook_modules)  # defensive copy

    def registrar():
        for module_name in hook_modules:
            register_component(module_name, "hook")

    return registrar


def _make_command_registrar(command_modules: list[str]):
    """Create a callable that registers commands from the given module names."""
    command_modules = list(command_modules)  # defensive copy

    def registrar():
        for module_name in command_modules:
            register_component(module_name, "command")

    return registrar


def _discover_legacy_provider_plugins() -> list[GptmePlugin]:
    """Bridge: wrap legacy ``gptme.providers`` entry points as GptmePlugin."""
    from ..llm.provider_plugins import _discover_provider_plugins_raw

    return [
        GptmePlugin(name=pp.name, provider=pp)
        for pp in _discover_provider_plugins_raw()
    ]


# Avoid circular import: Plugin is only used in type hints for the adapter
if TYPE_CHECKING:
    from . import Plugin
