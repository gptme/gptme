"""Compatibility alias for :mod:`gptme.guards._credential_words`."""

import sys

from ..guards import _credential_words as _impl

sys.modules[__name__] = _impl
