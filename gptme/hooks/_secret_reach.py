"""Compatibility alias for :mod:`gptme.guards._secret_reach`."""

import sys

from ..guards import _secret_reach as _impl

sys.modules[__name__] = _impl
