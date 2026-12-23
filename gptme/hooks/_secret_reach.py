"""Compatibility alias for :mod:`gptme.guards._secret_reach`."""

import sys

from ..guards import _secret_reach as _impl
from ..guards._secret_reach import (
    _check_with_share as _check_with_share,
)
from ..guards._secret_reach import (
    find_secret_reach as find_secret_reach,
)
from ..guards._secret_reach import (
    os as os,
)

sys.modules[__name__] = _impl
