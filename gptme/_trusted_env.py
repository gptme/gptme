"""Pre-.env snapshot of trusted environment settings (stdlib os only).

Imported by ``gptme/__init__.py`` before any workspace ``.env`` is loaded so
repository files cannot redirect lesson selector execution or cache paths,
without pulling in ``gptme.lessons.selector`` on every ``import gptme``.
"""

from __future__ import annotations

import os as _os

_SELECTOR_ENV_KEYS = (
    "GPTME_LESSONS_SELECTOR_COMMAND",
    "GPTME_LESSONS_SELECTOR_GUARDS",
    "GPTME_LESSONS_SELECTOR_MODEL",
    "GPTME_LESSONS_SELECTOR_MAX_CALLS",
    "GPTME_LESSONS_SELECTOR_TIMEOUT",
    "GPTME_LESSONS_ITEM_RECEIPTS_DIR",
)

_trusted_selector_env: dict[str, str | None] = {
    key: _os.environ.get(key) for key in _SELECTOR_ENV_KEYS
}

_cache_base = _os.environ.get("XDG_CACHE_HOME", "")
if not _os.path.isabs(_cache_base):
    _cache_base = _os.path.join(_os.path.expanduser("~"), ".cache")
_trusted_cache_base: str = _cache_base
