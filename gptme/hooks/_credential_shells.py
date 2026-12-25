"""Compatibility alias for :mod:`gptme.guards._credential_shells`."""

import sys

from ..guards import _credential_shells as _impl
from ..guards._credential_shells import (
    _fish_export_names_computed as _fish_export_names_computed,
)
from ..guards._credential_shells import (
    _fish_function_headers as _fish_function_headers,
)
from ..guards._credential_shells import (
    csh_statement_args as csh_statement_args,
)
from ..guards._credential_shells import (
    csh_statement_args_at as csh_statement_args_at,
)

sys.modules[__name__] = _impl
