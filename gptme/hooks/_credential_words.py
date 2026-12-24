"""Compatibility alias for :mod:`gptme.guards._credential_words`."""

import sys

from ..guards import _credential_words as _impl
from ..guards._credential_words import _decode_ansi_c as _decode_ansi_c

sys.modules[__name__] = _impl
