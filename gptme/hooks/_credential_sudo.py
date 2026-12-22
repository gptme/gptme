"""Compatibility alias for :mod:`gptme.guards._credential_sudo`."""

import sys

from ..guards import _credential_sudo as _impl

sys.modules[__name__] = _impl
