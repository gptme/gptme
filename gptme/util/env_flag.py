"""Parse boolean environment flags the way the rest of gptme does."""

import os

_TRUE = ("1", "true", "yes", "on")


def env_flag(name: str) -> bool:
    """True only for 1/true/yes/on (case-insensitive); unset, empty, 0, false, no, off are False.

    Plain truthiness of the string (``if os.environ.get(X)``) treats ``X=0`` and
    ``X=false`` as enabled.
    """
    return os.environ.get(name, "").strip().lower() in _TRUE
