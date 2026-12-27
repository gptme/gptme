"""Compatibility alias for :mod:`gptme.guards._credential_budget`."""

import sys

from ..guards import _credential_budget as _impl

sys.modules[__name__] = _impl
