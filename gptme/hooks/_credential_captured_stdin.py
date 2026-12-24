"""Compatibility alias for :mod:`gptme.guards._credential_captured_stdin`."""

import sys

from ..guards import _credential_captured_stdin as _impl

sys.modules[__name__] = _impl
