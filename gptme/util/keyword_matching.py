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

# A letter or digit of a script that puts spaces between words (Latin, Greek,
# Cyrillic). Chinese, Japanese, Thai and others are written without spaces, so
# the character before a word says nothing about where the word starts there.
# (?-i:) keeps IGNORECASE from widening the ranges; U+212A is the Kelvin sign,
# which _ascii_folded turns into "k".
# U+0300-U+036F are accents stored as their own character, as in macOS file names.
_WORD_CHAR = r"(?-i:(?=[\x00-\u052f\u1e00-\u1fff\u212a])[^\W_]|[\u0300-\u036f])"
_is_word_char = re.compile(_WORD_CHAR).match


def _at_word_start(text: str, start: int) -> bool:
    """Whether no letter or digit comes right before offset ``start``."""
    return start == 0 or _is_word_char(text, start - 1) is None


def _find_word_start(needle: str, text: str) -> bool:
    """Whether ``needle`` occurs in ``text``, not inside a word.

    A needle that does not start with a letter or digit matches anywhere.
    """
    start = text.find(needle)
    if start <= 0 or not _is_word_char(needle):
        return start != -1
    while start != -1:
        if _at_word_start(text, start):
            return True
        start = text.find(needle, start + 1)
    return False


def _keyword_to_pattern(keyword: str) -> re.Pattern[str] | None:
    """Convert a keyword (possibly with wildcards) to a compiled regex pattern.

    Wildcards:
    - '*' matches zero or more word characters (\\w*)

    A keyword that starts with a letter or digit matches only at the start of a
    word. A leading '*' makes it match inside words too.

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
        "error" -> matches "error" and "errors", not "terror"
        "*error" -> matches "error" and "terror"
        "process killed at * seconds" -> matches "process killed at 120 seconds"
        "timeout*" -> matches "timeout", "timeout30s", "timeouts"
        "*" / "**" -> returns None (wildcard-only keywords over-match)
        "" -> returns None (empty keyword)
    """
    stripped = keyword.strip()
    # Empty, or only * after strip: "*" / "**" / " *** " would compile
    # ``\\w*`` / ``\\w*\\w*`` and match every word.
    if not stripped or not stripped.strip("*"):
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
def _keyword_to_pattern_cached(
    keyword: str, word_start: bool = True
) -> re.Pattern[str]:
    """Internal cached implementation - receives normalized keyword.

    word_start=False lets the keyword match inside words.
    """
    if "*" in keyword:
        # Escape special regex chars except *, then replace * with \w*
        # First escape everything, then un-escape \* and replace with \w*
        escaped = re.escape(keyword)
        # re.escape converts * to \*, so we replace \* with \w*
        pattern_str = escaped.replace(r"\*", r"\w*")
    else:
        # Literal match - escape for safety
        pattern_str = re.escape(keyword)

    if word_start and _is_word_char(keyword):
        pattern_str = f"(?<!{_WORD_CHAR}){pattern_str}"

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

    A keyword that starts with a letter or digit matches only at the start of
    a word: "err" matches "error" and "my_err", but not "berry". It may end
    inside a word, so "script" matches "scripts". Write "*err" to match inside
    words too. In scripts written without spaces, such as Chinese, a keyword
    matches anywhere. Matching is case-insensitive.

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
        # _ascii_folded(text) matches _keyword_to_pattern(normalized)
        # identically without compiling a regex per keyword.
        # Wildcards and non-ASCII keywords keep the regex path (e.g. Greek
        # final sigma, German ß, Turkish dotless ı).
        return _find_word_start(normalized, _ascii_folded(text))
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


# Below this many characters a plain substring scan per keyword is already
# cheap, so the prompt-side trigram index is not worth building.
_TRIGRAM_INDEX_MIN_CHARS = 2048
# Building the index costs about as much as ~350 plain substring scans at any
# prompt length (measured 2k-50k chars), so fewer expected lookups never repay it.
_TRIGRAM_MIN_EXPECTED_LOOKUPS = 350


class PromptKeywordMatcher:
    """Match many keywords against one text, exactly like :func:``_match_keyword``.

    ``PromptKeywordMatcher(text)(keyword) == _match_keyword(keyword, text)`` for
    every keyword. Build one per prompt; it holds no state across prompts, so it
    also speeds up callers that construct a fresh lesson matcher every turn.

    Scanning a long prompt once per keyword costs O(keywords x prompt length):
    ~280 ms for ~8,500 keywords over a 50k-char prompt. Instead:

    - Each distinct keyword is evaluated once per prompt (lessons share many).
    - For a long prompt, literal ASCII keywords (the substring-search path of
      ``_match_keyword``) are found via an index from each 3-character slice of
      the folded prompt to its start offsets. ``needle`` occurs at offset ``p``
      iff ``folded.startswith(needle, p)``, and then each of its trigrams
      ``needle[j:j+3]`` starts at ``p + j``. So a trigram missing from the
      index proves no match, and otherwise checking ``startswith`` at the
      offsets of the needle's rarest trigram finds every occurrence.
    - Wildcard and non-ASCII keywords keep the regex path of ``_match_keyword``,
      run only when each of their ASCII runs is in the prompt.
    """

    __slots__ = ("_text", "_folded", "_cache", "_trigrams", "_short")

    def __init__(self, text: str, expected_lookups: int | None = None) -> None:
        """Build a matcher for text.

        expected_lookups, when the caller knows it (e.g. the total keyword count
        of the lessons it is about to check), lets a long prompt skip the
        trigram index if too few keywords will be looked up to repay it.
        """
        self._text = text
        self._folded: str | None = None
        self._cache: dict[str, bool] = {}
        self._trigrams: dict[str, list[int]] | None = None
        self._short = len(text) < _TRIGRAM_INDEX_MIN_CHARS or (
            expected_lookups is not None
            and expected_lookups < _TRIGRAM_MIN_EXPECTED_LOOKUPS
        )

    def _folded_text(self) -> str:
        folded = self._folded
        if folded is None:
            folded = self._folded = _ascii_folded(self._text)
        return folded

    def _match_slow(self, keyword: str) -> bool:
        hit = self._cache.get(keyword)
        if hit is None:
            hit = self._cache[keyword] = self._match(keyword)
        return hit

    def __call__(self, keyword: str) -> bool:
        if self._short:
            # Short prompt: one substring scan per keyword is cheaper than the
            # per-keyword bookkeeping below (same result as _match_keyword).
            normalized = keyword.lower().strip()
            if "*" not in normalized and normalized.isascii():
                if not normalized:
                    return False
                return _find_word_start(normalized, self._folded_text())
            return self._match_slow(keyword)
        hit = self._cache.get(keyword)
        if hit is None:
            hit = self._cache[keyword] = self._match(keyword)
        return hit

    def _match(self, keyword: str) -> bool:
        normalized = keyword.lower().strip()
        # A leading or trailing "*" (\w*) can match the empty string, so it
        # never decides whether the pattern occurs: "deploy*" occurs iff
        # "deploy" does. (A keyword of only "*"s keeps its special cases.)
        core = normalized.strip("*")
        # A leading "*" is what allows a match inside a word.
        word_start = not normalized.startswith("*")
        if core and "*" not in core and core.isascii():
            return self._contains(core, word_start)
        # Regex path. Every match of the pattern contains each ASCII run of
        # the keyword between wildcards and non-ASCII characters, matched
        # case-insensitively, i.e. as a substring of the folded text. A
        # missing run rules out a match without running the regex.
        for piece in _ASCII_PIECE.findall(normalized):
            if not self._contains(piece):
                return False
        if core and core.isascii():
            return self._match_ascii_wildcard(core, word_start)
        return _match_keyword(keyword, self._text)

    def _match_ascii_wildcard(self, core: str, word_start: bool) -> bool:
        """Match ASCII ``core`` with inner wildcards, e.g. ``error*message``.

        A match must start with the literal run before the first ``*``, so
        try the regex anchored at each offset where that run occurs in the
        folded text (folding keeps offsets) instead of scanning everywhere.
        """
        pattern = _keyword_to_pattern_cached(core, word_start)
        head = core.split("*", 1)[0]
        folded = self._folded
        assert folded is not None  # set by _contains() for the pieces above
        budget = len(folded) >> 7
        start = folded.find(head)
        while start != -1:
            if pattern.match(self._text, start):
                return True
            budget -= 1
            if budget < 0:
                return pattern.search(self._text, start) is not None
            start = folded.find(head, start + 1)
        return False

    def _contains(self, needle: str, word_start: bool = False) -> bool:
        """Whether ASCII lowercase ``needle`` occurs in the folded text.

        With word_start, only where ``_find_word_start`` would find it.
        """
        folded = self._folded
        if folded is None:
            folded = self._folded = _ascii_folded(self._text)
        if self._short or len(needle) < 3 or len(folded) < _TRIGRAM_INDEX_MIN_CHARS:
            return _find_word_start(needle, folded) if word_start else needle in folded
        trigrams = self._trigrams
        if trigrams is None:
            trigrams = self._trigrams = _trigram_offsets(folded)
        best_j, best = 0, None
        for j in range(len(needle) - 2):
            offsets = trigrams.get(needle[j : j + 3])
            if offsets is None:
                return False
            if best is None or len(offsets) < len(best):
                best_j, best = j, offsets
        assert best is not None
        # Past this many candidates, one substring scan beats startswith() calls.
        if len(best) > len(folded) >> 7:
            return _find_word_start(needle, folded) if word_start else needle in folded
        startswith = folded.startswith
        anywhere = not word_start or not _is_word_char(needle)
        return any(
            startswith(needle, q - best_j)
            and (anywhere or _at_word_start(folded, q - best_j))
            for q in best
            if q >= best_j
        )


# Maximal runs of ASCII characters other than the "*" wildcard.
_ASCII_PIECE = re.compile(r"[\x00-\x29\x2b-\x7f]+")


def _trigram_offsets(text: str) -> dict[str, list[int]]:
    """Map each 3-character slice of ``text`` to its start offsets, ascending."""
    index: dict[str, list[int]] = {}
    get = index.get
    for i in range(len(text) - 2):
        gram = text[i : i + 3]
        offsets = get(gram)
        if offsets is None:
            index[gram] = [i]
        else:
            offsets.append(i)
    return index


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
