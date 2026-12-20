"""Compatibility alias for :mod:`gptme.guards._credential_output`."""

import sys

from ..guards import _credential_output as _impl

sys.modules[__name__] = _impl
