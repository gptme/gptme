"""Shared keyword matching utilities for lessons and context selectors.

This module contains the core keyword/pattern matching logic used by both
the lesson matcher and context selector systems.

Security Note: Regex patterns in lessons come from trusted sources (lesson files
in the codebase or user-configured directories). While custom regex patterns
could theoretically cause ReDoS if maliciously crafted, the risk is mitigated
by the trust model - users control which lessons are loaded.
"""

import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)


def _keyword_to_pattern(keyword: str) -> re.Pattern[str] | None:
    """Convert a keyword (possibly with wildcards) to a compiled regex pattern.

    Wildcards:
    - '*' matches zero or more word characters (\\w*)

    All matching is case-insensitive. Input is normalized to lowercase
    for cache efficiency (different cases map to the same pattern).

    Args:
        keyword: Keyword string, optionally containing * wildcards

    Returns:
        Compiled regex pattern for matching, or None if keyword is empty

    Note: Wildcards use \\w* which matches zero or more word characters
    (a-z, A-Z, 0-9, underscore). This means * will NOT match across
    spaces, hyphens, or punctuation. For example, "error*message" will
    NOT match "error - message" or "error: message".

    Examples:
        "error" -> matches "error" literally
        "process killed at * seconds" -> matches "process killed at 120 seconds"
        "timeout*" -> matches "timeout", "timeout30s", "timeouts"
        "*" -> returns None (single wildcard disabled to prevent over-matching)
        "" -> returns None (empty keyword)
    """
    # Handle empty keyword
    if not keyword or not keyword.strip():
        return None

    # Single wildcard matches everything - return None to avoid over-matching
    if keyword.strip() == "*":
        return None

    # Normalize before caching for efficiency
    return _keyword_to_pattern_cached(keyword.lower().strip())


# Lesson matching scans the corpus cyclically. If it outgrows either LRU,
# entries are evicted before reuse and every scan recompiles them. Wildcard
# and non-ASCII keywords use the keyword regex cache; keep bounded headroom
# for large corpora (~3k lessons / ~2k patterns).
_KEYWORD_CACHE_SIZE = 16384
_PATTERN_CACHE_SIZE = 2048


@lru_cache(maxsize=_KEYWORD_CACHE_SIZE)
def _keyword_to_pattern_cached(keyword: str) -> re.Pattern[str]:
    """Internal cached implementation - receives normalized keyword."""
    if "*" in keyword:
        # Escape special regex chars except *, then replace * with \w*
        # First escape everything, then un-escape \* and replace with \w*
        escaped = re.escape(keyword)
        # re.escape converts * to \*, so we replace \* with \w*
        pattern_str = escaped.replace(r"\*", r"\w*")
    else:
        # Literal match - escape for safety
        pattern_str = re.escape(keyword)

    return re.compile(pattern_str, re.IGNORECASE)


def _compile_pattern(pattern: str) -> re.Pattern[str] | None:
    """Compile a regex pattern string with error handling.

    Security Note: Patterns come from lesson files which should be trusted.
    Users adding custom lessons are responsible for safe pattern design.

    Args:
        pattern: Raw regex pattern string

    Returns:
        Compiled pattern or None if invalid or empty
    """
    # Handle empty pattern
    if not pattern or not pattern.strip():
        return None

    # Normalize before caching
    return _compile_pattern_cached(pattern.strip())


@lru_cache(maxsize=_PATTERN_CACHE_SIZE)
def _compile_pattern_cached(pattern: str) -> re.Pattern[str] | None:
    """Internal cached implementation - receives normalized pattern."""
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        logger.warning(f"Invalid regex pattern '{pattern}': {e}")
        return None


def _match_keyword(keyword: str, text: str) -> bool:
    """Check if a keyword matches the text.

    Performs substring matching - the keyword pattern may match anywhere
    in the text. This means "err" will match "error" and "berry".
    Case-insensitive matching via compiled pattern.

    Note: Wildcards use \\w* which matches zero or more word characters
    (a-z, A-Z, 0-9, underscore) but NOT spaces, hyphens, or punctuation.

    Args:
        keyword: Keyword to search for (may contain wildcards)
        text: Text to search in

    Returns:
        True if keyword is found in text
    """
    if not keyword or not keyword.strip():
        return False
    normalized = keyword.lower().strip()
    if "*" not in normalized and normalized.isascii():
        # Literal ASCII keyword in any Unicode text: substring search over
        # _ascii_folded(text) matches re.compile(re.escape(normalized),
        # re.IGNORECASE) identically without compiling a regex per keyword.
        # Wildcards and non-ASCII keywords keep the regex path (e.g. Greek
        # final sigma, German ß, Turkish dotless ı).
        return normalized in _ascii_folded(text)
    pattern = _keyword_to_pattern(keyword)
    if pattern is None:
        return False
    return pattern.search(text) is not None


# Every non-ASCII code point that Python's re.IGNORECASE matches against an
# ASCII letter (checked on Python 3.11-3.15 / Unicode 14.0-17.0):
# U+0130 (İ) -> i, U+0131 (ı) -> i, U+017F (ſ) -> s, U+212A (K) -> k.
_ASCII_FOLD_TABLE = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ\u0130\u0131\u017f\u212a",
    "abcdefghijklmnopqrstuvwxyziisk",
)


@lru_cache(maxsize=16)
def _ascii_folded(text: str) -> str:
    """``text`` folded so ASCII literal substring search matches ``re.IGNORECASE``."""
    return text.lower() if text.isascii() else text.translate(_ASCII_FOLD_TABLE)


def _match_pattern(pattern_str: str, text: str) -> bool:
    """Check if a regex pattern matches the text.

    Args:
        pattern_str: Regex pattern string
        text: Text to search in

    Returns:
        True if pattern matches text
    """
    pattern = _compile_pattern(pattern_str)
    if pattern is None:
        return False
    return pattern.search(text) is not None
