"""Compatibility alias for :mod:`gptme.guards._credential_shells`."""

import sys

from ..guards import _credential_shells as _impl

sys.modules[__name__] = _impl
