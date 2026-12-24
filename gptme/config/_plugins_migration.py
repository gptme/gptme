"""Notice for configs written when ``[plugins] enabled = []`` meant "all"."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from .core import Config

logger = logging.getLogger(__name__)

# Files in which gptme, not the user, wrote ``enabled = []``: the project's by its
# workspace, the user's under None.
_generated: dict[Path | None, str] = {}


def note_generated_empty_enabled(
    workspace: Path | None,
    layers: list[tuple[str, dict[str, Any]]],
    has_runtime: bool = False,
) -> None:
    """Find and remember in one go, for a config that is parsed on every load.

    ``has_runtime`` says that the first layer is the runtime defaults. An operator
    wrote those, never gptme, so they don't count.
    """
    if has_runtime:
        layers = layers[1:]
    remember_generated(workspace, find_generated_empty_enabled(layers))


def remember_generated(workspace: Path | None, source: str | None) -> None:
    """Remember the file with gptme's empty allowlist, or that there is none (any more)."""
    if source is None:
        _generated.pop(workspace, None)
    else:
        _generated[workspace] = source


def find_generated_empty_enabled(
    layers: list[tuple[str, dict[str, Any]]],
) -> str | None:
    """The file whose empty allowlist gptme wrote, if that is the one that counts.

    gptme <= 0.39 wrote ``paths = []`` and ``enabled = []`` into every new
    config.toml, and ``gptme-agent create`` into project ``gptme.toml`` files.
    ``enabled = []`` without ``paths`` was never generated: it is a deliberate "none".

    ``layers`` are the ``(name, contents)`` config files, lowest precedence first.
    Only the file that decides ``enabled`` counts, not the merged result.
    """
    for source, doc in reversed(layers):
        plugins = doc.get("plugins")
        if not isinstance(plugins, dict) or "enabled" not in plugins:
            continue
        if plugins["enabled"] == [] and "paths" in plugins:
            return source
        return None
    return None


def _plugins_kept_out(config: Config) -> list[str]:
    """What an empty allowlist keeps from loading, without importing any of it."""
    from ..plugins import contains_plugins
    from ..util import path_with_tilde

    paths, _ = config.get_plugin_config()
    names = [str(path_with_tilde(path)) for path in paths if contains_plugins(path)]
    settings = {*config.user.plugin, *(config.project.plugin if config.project else ())}
    for group in ("gptme.plugins", "gptme.providers"):
        for ep in entry_points(group=group):
            # gptme's own plugins do nothing until they are switched on. The
            # variable wins over a [plugin.<name>] section, as in the plugins.
            if ep.dist is not None and ep.dist.name == "gptme":
                default = "1" if ep.name in settings else ""
                switch = os.environ.get(f"GPTME_{ep.name.upper()}", default)
                if switch.lower() not in ("1", "true", "yes", "on"):
                    continue
            names.append(ep.name)
    return list(dict.fromkeys(names))


def warn_plugins_kept_out(config: Config) -> None:
    """Name the plugins that don't load because gptme once wrote an empty allowlist.

    Says nothing when no plugin is affected, or when someone chose "none" themselves.
    """
    if not config.plugins_disabled():
        return
    files = []
    if config.user.plugins.enabled == []:
        files.append(_generated.get(None))
    if config.project and config.project.plugins.enabled == []:
        files.append(_generated.get(config.project._workspace))
    if None in files:
        return
    if names := _plugins_kept_out(config):
        _warn_once(", ".join(names), " and ".join(map(str, files)))


@lru_cache
def _warn_once(names: str, files: str) -> None:
    """The CLI initializes plugins twice, both times after the trust check."""
    logger.warning(
        "Plugins not loaded: %s. `enabled = []` under [plugins] used to load all "
        "plugins and now loads none. An older gptme wrote that line into %s. Remove it "
        "to load them, or remove `paths` to keep them off without this message.",
        names,
        files,
    )
