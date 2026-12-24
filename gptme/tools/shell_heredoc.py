"""Compatibility re-export of :mod:`gptme.guards._shell_heredoc`.

The heredoc and shell-quoting scanners now live in ``gptme.guards`` so the
denylist rule can run without importing ``gptme.tools``.
"""

import sys

from ..guards import _shell_heredoc as _impl
from ..guards._shell_heredoc import (
    _ANSI_C,
    _COMMENT,
    _DOUBLE,
    _HEREDOC_HEADER,
    _SINGLE,
    _UNQUOTED,
    _blank_heredoc_bodies,
    _blank_heredoc_headers,
    _char_before,
    _find_heredoc_regions,
    _find_quotes,
    _has_multiple_heredoc_openers,
    _heredoc_delimiter,
    _is_in_quoted_region,
    _position_in_shell_comment,
    _scan_nesting,
    _shell_context,
    _skip_line_continuations,
    _starts_shell_comment,
)

__all__ = [
    "_ANSI_C",
    "_COMMENT",
    "_DOUBLE",
    "_HEREDOC_HEADER",
    "_SINGLE",
    "_UNQUOTED",
    "_blank_heredoc_bodies",
    "_blank_heredoc_headers",
    "_char_before",
    "_find_heredoc_regions",
    "_find_quotes",
    "_has_multiple_heredoc_openers",
    "_heredoc_delimiter",
    "_is_in_quoted_region",
    "_position_in_shell_comment",
    "_scan_nesting",
    "_shell_context",
    "_skip_line_continuations",
    "_starts_shell_comment",
]

# Preserve module identity for legacy callers that monkeypatch scanner helpers.
sys.modules[__name__] = _impl
