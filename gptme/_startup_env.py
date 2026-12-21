"""Environment values snapshotted at ``import gptme``, before any ``.env`` loads.

A repository must not be able to enable command execution, or move a trusted
cache, by writing these keys to its ``.env``. This module is imported by every
``gptme`` process, including per-command guard hooks, so it only needs ``os``.
"""

import os

SELECTOR_ENV_KEYS = (
    "GPTME_LESSONS_SELECTOR_COMMAND",
    "GPTME_LESSONS_SELECTOR_GUARDS",
    "GPTME_LESSONS_SELECTOR_MODEL",
    "GPTME_LESSONS_SELECTOR_MAX_CALLS",
    "GPTME_LESSONS_SELECTOR_TIMEOUT",
    "GPTME_LESSONS_ITEM_RECEIPTS_DIR",
)
selector_env = {key: os.environ.get(key) for key in SELECTOR_ENV_KEYS}

cache_base = os.environ.get("XDG_CACHE_HOME", "")
if not os.path.isabs(cache_base):
    cache_base = os.path.join(os.path.expanduser("~"), ".cache")
