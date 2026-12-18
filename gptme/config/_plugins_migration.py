"""Notice for configs written when ``[plugins] enabled = []`` meant "all"."""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Config files already warned about, so reloads don't repeat the message
_warned: set[Path] = set()


def warn_legacy_empty_enabled(
    config_file: Path, layers: list[tuple[str, dict[str, Any]]]
) -> None:
    """Warn once per config file that an empty allowlist now loads no plugins.

    gptme <= 0.39 wrote ``paths = []`` and ``enabled = []`` into every new
    config.toml, so those users would silently lose their plugins. ``enabled = []``
    without ``paths`` was never generated: it is a deliberate "none".
    ``gptme-agent create`` wrote the same pair into project ``gptme.toml`` files.

    ``layers`` are the ``(name, contents)`` config files, lowest precedence first.
    Only the file that decides ``enabled`` counts, not the merged result.
    """
    if config_file in _warned:
        return
    for source, doc in reversed(layers):
        plugins = doc.get("plugins")
        if not isinstance(plugins, dict) or "enabled" not in plugins:
            continue
        if plugins["enabled"] == [] and "paths" in plugins:
            _warned.add(config_file)
            logger.warning(
                f"When trusted, this file enables no plugins on its own: {source} has "
                "plugins.enabled = [], which now means none (it used to mean all). "
                "Other config scopes may still enable plugins; an unapproved project "
                "list is ignored. Remove the `enabled` line to request all plugins, "
                "or remove `paths` to keep this empty list and hide this warning."
            )
        return
