"""Compatibility alias for :mod:`gptme.guards._credential_output`."""

import sys

from ..guards import _credential_output as _impl
from ..guards._credential_output import (
    _WRAPPER_LONG_OPTIONS as _WRAPPER_LONG_OPTIONS,
)
from ..guards._credential_output import (
    _parallel_runs_inputs as _parallel_runs_inputs,
)
from ..guards._credential_output import (
    _xargs_replacement as _xargs_replacement,
)
from ..guards._credential_output import (
    credential_output_reason as credential_output_reason,
)

sys.modules[__name__] = _impl
