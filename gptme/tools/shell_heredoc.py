"""Compatibility re-export of :mod:`gptme.guards._shell_heredoc`.

The heredoc and shell-quoting scanners now live in ``gptme.guards`` so the
denylist rule can run without importing ``gptme.tools``.
"""

from ..guards._shell_heredoc import (
    _ANSI_C,
    _COMMENT,
    _DOUBLE,
    _SINGLE,
    _UNQUOTED,
    _blank_heredoc_bodies,
    _blank_heredoc_headers,
    _find_heredoc_regions,
    _find_quotes,
    _has_multiple_heredoc_openers,
    _is_in_quoted_region,
    _shell_context,
    _skip_line_continuations,
    _starts_shell_comment,
)

__all__ = [
    "_ANSI_C",
    "_COMMENT",
    "_DOUBLE",
    "_SINGLE",
    "_UNQUOTED",
    "_blank_heredoc_bodies",
    "_blank_heredoc_headers",
    "_find_heredoc_regions",
    "_find_quotes",
    "_has_multiple_heredoc_openers",
    "_is_in_quoted_region",
    "_shell_context",
    "_skip_line_continuations",
    "_starts_shell_comment",
]
