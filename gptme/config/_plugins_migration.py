"""Notice for configs written when ``[plugins] enabled = []`` meant "all"."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Config files already warned about, so reloads don't repeat the message
_warned: set[Path] = set()


def warn_legacy_empty_enabled(config_file: Path, source: str, plugins: dict) -> None:
    """Warn once per config file that an empty allowlist now loads no plugins.

    gptme <= 0.39 wrote ``paths = []`` and ``enabled = []`` into every new
    config.toml, so those users would silently lose their plugins. ``enabled = []``
    without ``paths`` was never generated: it is a deliberate "none".
    """
    if plugins.get("enabled") != [] or "paths" not in plugins:
        return
    if config_file in _warned:
        return
    _warned.add(config_file)
    logger.warning(
        f"Your user config enables no plugins: {source} has plugins.enabled = [], "
        "which now means none (it used to mean all). Remove the `enabled` line to "
        "load all plugins, or remove `paths` to keep plugins off and hide this "
        "warning."
    )
