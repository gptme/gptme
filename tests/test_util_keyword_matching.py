"""Tests for gptme.util.keyword_matching module.

Tests the core keyword and pattern matching logic used by the lesson matcher
and context selector systems.
"""

import re
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

from gptme.util.keyword_matching import (
    PromptKeywordMatcher,
    _compile_pattern,
    _compile_pattern_cached,
    _keyword_to_pattern,
    _keyword_to_pattern_cached,
    _match_keyword,
    _match_pattern,
)


class TestKeywordToPattern:
    """Tests for _keyword_to_pattern — converting keywords to regex patterns."""

    def test_simple_keyword(self):
        """Simple keyword compiles to a case-insensitive pattern."""
        pattern = _keyword_to_pattern("error")
        assert pattern is not None
        assert pattern.search("error") is not None
        assert pattern.search("ERROR") is not None
        assert pattern.search("Error") is not None

    def test_empty_keyword_returns_none(self):
        assert _keyword_to_pattern("") is None

    def test_whitespace_only_returns_none(self):
        assert _keyword_to_pattern("   ") is None

    def test_single_wildcard_returns_none(self):
        """Single * returns None to prevent over-matching."""
        assert _keyword_to_pattern("*") is None
        assert _keyword_to_pattern(" * ") is None

    def test_wildcard_only_keywords_return_none(self):
        """A keyword that is only * after strip over-matches, same as '*'."""
        for keyword in ("**", "***", " **** ", " *** "):
            assert _keyword_to_pattern(keyword) is None, keyword
            assert not _match_keyword(keyword, "hello world"), keyword
        # A literal space between stars is a real pattern, not wildcard-only.
        assert _keyword_to_pattern("* *") is not None

    def test_wildcard_in_middle(self):
        """* matches zero or more word characters between literal spaces.

        The pattern `at * seconds` becomes `at \\w* seconds` — the spaces
        flanking the wildcard are literal, so zero-width \\w* expansion
        produces `at  seconds` (two spaces). Single-space `at seconds`
        does NOT match because the wildcard's surrounding spaces are both
        required.
        """
        pattern = _keyword_to_pattern("process killed at * seconds")
        assert pattern is not None
        assert pattern.search("process killed at 120 seconds") is not None
        assert pattern.search("PROCESS KILLED AT 5 SECONDS") is not None
        # Zero-width wildcard still leaves both literal spaces → "at  seconds"
        assert pattern.search("process killed at  seconds") is not None
        # Single space omits the wildcard slot entirely → no match
        assert pattern.search("process killed at seconds") is None

    def test_wildcard_at_end(self):
        pattern = _keyword_to_pattern("timeout*")
        assert pattern is not None
        assert pattern.search("timeout") is not None
        assert pattern.search("timeout30s") is not None
        assert pattern.search("timeouts") is not None

    def test_wildcard_at_start(self):
        pattern = _keyword_to_pattern("*error")
        assert pattern is not None
        assert pattern.search("RuntimeError") is not None
        assert pattern.search("error") is not None

    def test_wildcard_does_not_match_spaces(self):
        """Wildcard uses \\w* which does not match spaces."""
        pattern = _keyword_to_pattern("error*message")
        assert pattern is not None
        # \w* doesn't match spaces or punctuation
        assert pattern.search("error - message") is None
        assert pattern.search("error: message") is None
        # But matches word characters
        assert pattern.search("error_message") is not None
        assert pattern.search("errorXmessage") is not None

    def test_multiple_wildcards(self):
        pattern = _keyword_to_pattern("*test*")
        assert pattern is not None
        assert pattern.search("mytest123") is not None
        assert pattern.search("test") is not None

    def test_case_insensitive(self):
        pattern = _keyword_to_pattern("Hello World")
        assert pattern is not None
        assert pattern.search("hello world") is not None
        assert pattern.search("HELLO WORLD") is not None
        assert pattern.search("hElLo WoRlD") is not None

    def test_special_regex_chars_escaped(self):
        """Special regex characters in keywords are escaped."""
        pattern = _keyword_to_pattern("error (code)")
        assert pattern is not None
        assert pattern.search("error (code)") is not None
        # Should NOT treat parens as regex groups
        assert pattern.search("error code") is None

    def test_dot_escaped(self):
        pattern = _keyword_to_pattern("file.py")
        assert pattern is not None
        assert pattern.search("file.py") is not None
        # Dot should be literal, not regex "any char"
        assert pattern.search("fileXpy") is None

    def test_bracket_escaped(self):
        pattern = _keyword_to_pattern("[error]")
        assert pattern is not None
        assert pattern.search("[error]") is not None

    def test_leading_trailing_whitespace_stripped(self):
        """Keywords are stripped before processing."""
        pattern = _keyword_to_pattern("  error  ")
        assert pattern is not None
        assert pattern.search("error") is not None

    def test_case_normalization_for_cache(self):
        """Different cases produce the same pattern (cache hit)."""
        p1 = _keyword_to_pattern("Error")
        p2 = _keyword_to_pattern("error")
        p3 = _keyword_to_pattern("ERROR")
        # All should match the same things
        assert p1 is not None and p2 is not None and p3 is not None
        assert p1.search("test error here") is not None
        assert p2.search("test error here") is not None
        assert p3.search("test error here") is not None


class TestKeywordToPatternCached:
    """Tests for the cached inner function."""

    def test_returns_compiled_pattern(self):
        pattern = _keyword_to_pattern_cached("hello")
        assert isinstance(pattern, re.Pattern)

    def test_wildcard_pattern(self):
        pattern = _keyword_to_pattern_cached("test*case")
        assert isinstance(pattern, re.Pattern)
        assert pattern.search("testXcase") is not None

    def test_literal_pattern(self):
        pattern = _keyword_to_pattern_cached("exact match")
        assert isinstance(pattern, re.Pattern)
        assert pattern.search("exact match") is not None
        assert pattern.search("exact  match") is None


class TestCompilePattern:
    """Tests for _compile_pattern — regex pattern compilation."""

    def test_valid_pattern(self):
        pattern = _compile_pattern(r"error\d+")
        assert pattern is not None
        assert pattern.search("error42") is not None
        assert pattern.search("error") is None

    def test_empty_pattern_returns_none(self):
        assert _compile_pattern("") is None

    def test_whitespace_only_returns_none(self):
        assert _compile_pattern("   ") is None

    def test_invalid_regex_returns_none(self):
        """Invalid regex patterns return None instead of raising."""
        assert _compile_pattern("[unclosed") is None

    def test_case_insensitive(self):
        pattern = _compile_pattern("Error")
        assert pattern is not None
        assert pattern.search("error") is not None
        assert pattern.search("ERROR") is not None

    def test_complex_regex(self):
        pattern = _compile_pattern(r"(timeout|error)\s+in\s+\w+")
        assert pattern is not None
        assert pattern.search("timeout in module") is not None
        assert pattern.search("error in handler") is not None
        assert pattern.search("warning in handler") is None

    def test_stripped_before_compile(self):
        pattern = _compile_pattern("  error  ")
        assert pattern is not None
        assert pattern.search("error") is not None


class TestCompilePatternCached:
    """Tests for the cached inner function."""

    def test_returns_compiled_pattern(self):
        pattern = _compile_pattern_cached(r"\d+")
        assert isinstance(pattern, re.Pattern)

    def test_invalid_returns_none(self):
        result = _compile_pattern_cached("[bad")
        assert result is None

    def test_caching_returns_same_object(self):
        """Cache returns the exact same compiled pattern object."""
        # Use a unique pattern unlikely to collide with other tests
        unique = r"cache_test_\d+_unique_sentinel"
        p1 = _compile_pattern_cached(unique)
        p2 = _compile_pattern_cached(unique)
        assert p1 is p2


class TestMatchKeyword:
    """Tests for _match_keyword — keyword-in-text matching."""

    def test_basic_match(self):
        assert _match_keyword("error", "An error occurred")

    def test_no_match(self):
        assert not _match_keyword("error", "Everything is fine")

    @pytest.mark.parametrize("long", [False, True])
    @pytest.mark.parametrize(
        ("keyword", "text", "expected"),
        [
            ("err", "error", True),
            ("err", "berry", False),
            ("kill", "use the skill", False),
            ("kill", "use the skill to kill it", True),
            ("kill*", "use the skill", False),
            ("*kill", "use the skill", True),
            ("*kill*", "all skills", True),
            ("script", "two scripts", True),
            ("deploy", "the deployment", True),
            ("commit", "git-commit", True),
            ("error", "my_error", True),
            ("2 files", "12 files", False),
            ("a*c", "xabc", False),
            ("*a*c", "xabc", True),
            # Keywords that do not start with a letter or digit
            (".py", "main.py", True),
            ("--force", "x--force", True),
            # Accented letters and Cyrillic are letters too
            ("tat", "état", False),
            ("tat", "e\u0301tat", False),
            ("шибка", "ошибка", False),
            # No spaces between words: matches anywhere
            ("错误", "出现错误了", True),
            ("gptme", "使用gptme工具", True),
            ("エラー", "接続エラー", True),
        ],
    )
    def test_word_start(self, keyword, text, expected, long):
        """Keywords match at the start of a word, or anywhere with a leading *."""
        if long:
            text = " - " * 1000 + text
        assert _match_keyword(keyword, text) is expected
        assert PromptKeywordMatcher(text)(keyword) is expected

    def test_word_start_agrees_for_every_preceding_character(self):
        """The substring path and the regex path see the same word starts."""
        pattern = _keyword_to_pattern_cached("err")
        differing = [
            hex(code)
            for code in range(0x110000)
            if _match_keyword("err", chr(code) + "err")
            is not (pattern.search(chr(code) + "err") is not None)
        ]
        assert differing == []

    def test_case_insensitive_match(self):
        assert _match_keyword("ERROR", "an error occurred")
        assert _match_keyword("error", "AN ERROR OCCURRED")

    def test_empty_keyword_no_match(self):
        assert not _match_keyword("", "some text")

    def test_wildcard_match(self):
        assert _match_keyword("test*case", "testXcase")
        assert not _match_keyword("test*case", "test case")  # space not matched

    def test_empty_text(self):
        assert not _match_keyword("error", "")

    def test_multi_word_keyword(self):
        assert _match_keyword(
            "failed to connect", "The system failed to connect to the server"
        )
        assert not _match_keyword("failed to connect", "connection failed")

    def test_special_chars_in_keyword(self):
        """Special regex chars in keywords are treated literally."""
        assert _match_keyword("error (code)", "got error (code) 42")
        assert not _match_keyword("error (code)", "got error code 42")

    def test_keyword_in_long_text(self):
        text = "Lorem ipsum " * 100 + "specific keyword here" + " dolor sit" * 100
        assert _match_keyword("specific keyword", text)


class TestMatchPattern:
    """Tests for _match_pattern — regex pattern matching."""

    def test_basic_regex_match(self):
        assert _match_pattern(r"error\d+", "found error42 in logs")

    def test_no_match(self):
        assert not _match_pattern(r"error\d+", "found error in logs")

    def test_empty_pattern_no_match(self):
        assert not _match_pattern("", "some text")

    def test_invalid_pattern_no_match(self):
        """Invalid regex patterns don't raise, just return False."""
        assert not _match_pattern("[unclosed", "some text")

    def test_case_insensitive(self):
        assert _match_pattern("ERROR", "an error occurred")

    def test_complex_pattern(self):
        assert _match_pattern(
            r"(warn|error):\s+\w+",
            "2026-03-26 error: timeout",
        )

    def test_anchored_pattern(self):
        assert _match_pattern(r"^start", "start of line")
        assert not _match_pattern(r"^start", "not at start")

    def test_empty_text(self):
        assert not _match_pattern(r"something", "")

    def test_pattern_with_groups(self):
        """Patterns with capture groups work correctly."""
        assert _match_pattern(r"(timeout|error) in (\w+)", "timeout in handler")


class TestEdgeCases:
    """Edge cases and integration scenarios."""

    def test_keyword_with_newlines_in_text(self):
        """Keywords can match across a single line in multi-line text."""
        text = "line one\nerror occurred\nline three"
        assert _match_keyword("error occurred", text)

    def test_unicode_keyword(self):
        pattern = _keyword_to_pattern("café")
        assert pattern is not None
        assert pattern.search("I love café") is not None

    def test_unicode_text(self):
        assert _match_keyword("error", "日本語 error メッセージ")

    def test_very_long_keyword(self):
        """Long keywords don't cause issues."""
        keyword = "this is a very long keyword " * 10
        text = "prefix " + keyword + " suffix"
        assert _match_keyword(keyword.strip(), text)

    def test_pattern_none_keyword(self):
        """None-producing keywords (empty, single *) return False in match."""
        assert not _match_keyword("", "any text")
        assert not _match_keyword("*", "any text")

    def test_keyword_with_plus(self):
        """Plus sign is escaped (not regex +)."""
        assert _match_keyword("c++", "I write c++ code")
        assert not _match_keyword("c++", "I write c code")

    def test_keyword_with_question_mark(self):
        """Question mark is escaped (not regex ?)."""
        assert _match_keyword("what?", "what? really")

    def test_keyword_with_pipe(self):
        """Pipe is escaped (not regex alternation)."""
        assert _match_keyword("a|b", "choose a|b")
        assert not _match_keyword("a|b", "choose a or b")

    def test_keyword_with_caret(self):
        """Caret is escaped (not regex anchor)."""
        assert _match_keyword("^start", "the ^start marker")

    def test_keyword_with_dollar(self):
        """Dollar is escaped (not regex anchor)."""
        assert _match_keyword("$var", "expand $var here")


@pytest.mark.parametrize("kind", ["keyword", "pattern"])
def test_cyclic_lesson_scan_reuses_compiled_patterns(kind: str) -> None:
    """A second corpus scan must hit, including the non-ASCII regex path."""
    cache = _keyword_to_pattern_cached if kind == "keyword" else _compile_pattern_cached
    match: Callable[[str, str], bool]
    if kind == "keyword":
        match = _match_keyword
        entries = [f"corpus*keyword {i}" for i in range(5000)]
    else:
        match = _match_pattern
        entries = [rf"error in module{i}\b" for i in range(600)]
    text = "“error in module5” — corpusXkeyword 4999"
    cache.cache_clear()
    try:
        first = [match(entry, text) for entry in entries]
        cold = cache.cache_info()
        second = [match(entry, text) for entry in entries]
        warm = cache.cache_info()
        assert first == second
        assert any(first)
        assert cold.misses == len(entries)
        assert warm.misses == cold.misses
        assert warm.hits - cold.hits == len(entries)
    finally:
        cache.cache_clear()


def test_ascii_literal_fast_path_skips_regex_cache_on_non_ascii_text() -> None:
    """Literal ASCII keywords must not compile regexes even on non-ASCII text."""
    entries = [f"corpus keyword {i:04d}" for i in range(500)]
    text = "“error” — åäö corpus keyword 0499 日本語"
    _keyword_to_pattern_cached.cache_clear()
    try:
        matches = [_match_keyword(entry, text) for entry in entries]
        info = _keyword_to_pattern_cached.cache_info()
        assert matches[-1] is True
        assert sum(matches) == 1
        assert info.misses == 0
        assert info.currsize == 0
    finally:
        _keyword_to_pattern_cached.cache_clear()


def test_ascii_fast_path_matches_re_ignorecase_across_all_unicode() -> None:
    """_ascii_folded matches re.IGNORECASE identically across all Unicode code points."""
    non_ascii = "".join(chr(u) for u in range(128, 0x110000))
    # Verify no new Unicode version added a non-ASCII char matching [a-z] under re.IGNORECASE
    # outside our fold table.
    re_hits = re.compile(r"[a-z]", re.IGNORECASE).findall(non_ascii)
    assert re_hits == ["\u0130", "\u0131", "\u017f", "\u212a"]

    # Verify tricky multi-char and single-char pairs against raw re.IGNORECASE.
    tricky_texts = [
        "İstanbul",
        "Diyarbakır",
        "ſimple",
        "100K",
        "straße",
        "ﬁle",
        "ﬂow",
        "Fix the CI timeout — check why åäö fails",
        "Σίγμα ς",
        "日本語テスト ERROR",
    ]
    tricky_keywords = [
        "istanbul",
        "bakir",
        "simple",
        "100k",
        "strasse",
        "file",
        "flow",
        "timeout",
        "error",
        "ss",
        "k",
        "i",
        "s",
        "K",
        "İ",
        "ı",
        "ſ",
        "σ",
        "ς",
        "ß",
        "åäö",
    ]
    for text in tricky_texts:
        for kw in tricky_keywords:
            pat = _keyword_to_pattern(kw)
            expected = pat.search(text) is not None if pat is not None else False
            assert _match_keyword(kw, text) is expected, (
                f"mismatch for kw={kw!r}, text={text!r}"
            )


# --- PromptKeywordMatcher: batch matching, exactly equal to _match_keyword ---

_PKM_KEYWORDS = [
    "",
    " ",
    "*",
    "**",
    "* *",
    "error",
    "ERROR",
    "err",
    "git commit",
    " git commit ",
    "pull request",
    "foo-bar",
    "foo_bar",
    "foo.bar",
    "foo/bar",
    "c++",
    "/api/v1",
    "error (code)",
    "deploy*",
    "*ment",
    "* deploy *",
    "error*message",
    "a*b*c",
    "test*case",
    "aaa",
    "aab",
    "aaaa",
    "ab",
    "a",
    "k",
    "s",
    "i",
    "ss",
    "is",
    "İ",
    "İs",
    "ß",
    "straße",
    "ſ",
    "ſtatus",
    "\u212a",
    "\u212aelvin",
    "ı",
    "café",
    "naïve*",
    "σ",
    "ς",
    "日本",
    "ошибка*",
]
_PKM_TEXTS = [
    "",
    "a",
    "I need to git commit my changes",
    "Error: foo-bar failed at /api/v1 (c++ build); deploying error_xmessage",
    "STRASSE Straße İstanbul ſtatus \u212aelvin ıdea café naïveté ΣΊΣΥΦΟΣ 日本語",
    "aaaaaaaaab abab testXcase test case errormessage error message",
]


def _pkm_long(text: str) -> str:
    # Pad past the trigram-index threshold, keeping the interesting text
    # at the start, the middle and the very end.
    filler = "lorem ipsum dolor sit amet, " * 120
    return text + filler + text + filler + text


@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize("text", _PKM_TEXTS)
def test_prompt_keyword_matcher_equals_match_keyword(text, long):
    from gptme.util.keyword_matching import (
        _TRIGRAM_INDEX_MIN_CHARS,
        PromptKeywordMatcher,
    )

    text = (_pkm_long(text) if long else text).lower()
    assert (len(text) >= _TRIGRAM_INDEX_MIN_CHARS) == long
    matcher = PromptKeywordMatcher(text)
    for kw in _PKM_KEYWORDS + [kw.upper() for kw in _PKM_KEYWORDS]:
        assert matcher(kw) == _match_keyword(kw, text), (kw, long)
        assert matcher(kw) == _match_keyword(kw, text), (kw, "cached")


def test_prompt_keyword_matcher_needles_from_text():
    """Every substring of a long text matches; mutated ones agree with _match_keyword."""
    import random

    from gptme.util.keyword_matching import PromptKeywordMatcher

    rng = random.Random(0)
    text = _pkm_long(_PKM_TEXTS[3] + " " + _PKM_TEXTS[4]).lower()
    matcher = PromptKeywordMatcher(text)
    for _ in range(2000):
        a = rng.randrange(len(text))
        needle = text[a : a + rng.randint(1, 15)]
        if needle.strip():
            assert matcher("*" + needle.strip())
        assert matcher(needle) == _match_keyword(needle, text), needle
        mutated = needle[:-1] + rng.choice("xq*-İß ")
        assert matcher(mutated) == _match_keyword(mutated, text), mutated


def test_prompt_keyword_matcher_repetitive_text_fallback():
    """Very common trigrams fall back to one substring scan, still exact."""
    from gptme.util.keyword_matching import PromptKeywordMatcher

    text = "a" * 10000 + "b"
    matcher = PromptKeywordMatcher(text)
    for kw in ["aaa", "aaab", "aaaa" * 10, "aab", "abb", "ba", "a*b", "b*a", "a*c"]:
        assert matcher(kw) == _match_keyword(kw, text), kw


def test_lesson_matcher_long_prompt_matches_per_keyword_reference():
    """LessonMatcher.match on a long prompt equals per-keyword _match_keyword scoring."""
    from pathlib import Path

    from gptme.lessons.matcher import LessonMatcher, MatchContext
    from gptme.lessons.parser import Lesson, LessonMetadata

    lessons = [
        Lesson(
            title=f"L{i}",
            description="",
            category="t",
            body="",
            path=Path(f"/tmp/pkm-test/l{i}.md"),
            metadata=LessonMetadata(keywords=kws),
        )
        for i, kws in enumerate(
            [_PKM_KEYWORDS[j : j + 4] for j in range(0, len(_PKM_KEYWORDS), 3)]
        )
    ]
    message = _pkm_long(" ".join(_PKM_TEXTS))
    results = LessonMatcher().match(lessons, MatchContext(message=message))
    got = {r.lesson.title: r.matched_by for r in results}
    lower = message.lower()
    expected = {}
    for lesson in lessons:
        hits = [k for k in lesson.metadata.keywords if _match_keyword(k, lower)]
        if hits:
            expected[lesson.title] = [f"keyword:{k}" for k in hits]
    assert got == expected


@pytest.mark.parametrize(
    "keyword",
    [
        "git",
        "Git commit",
        "  ",
        "",
        "*",
        "deploy*",
        "error*message",
        "straße",
        "İ",
        "c++",
        "k",
    ],
)
@pytest.mark.parametrize(
    "text",
    [
        "",
        "git commit now",
        "GIT COMMIT",
        "deploying errors: message",
        "strasse straße",
        "K kelvin",
    ],
)
def test_short_prompt_fast_path_matches_match_keyword(keyword, text):
    """Prompts below the trigram threshold skip the per-keyword cache; same result."""
    from gptme.util.keyword_matching import PromptKeywordMatcher

    assert len(text) < 2048
    assert PromptKeywordMatcher(text.lower())(keyword) == _match_keyword(
        keyword, text.lower()
    )
    assert PromptKeywordMatcher(text)(keyword) == _match_keyword(keyword, text)


def test_few_expected_lookups_skip_trigram_index_on_long_prompt():
    """A long prompt checked against few keywords never builds the trigram index."""
    from gptme.util.keyword_matching import PromptKeywordMatcher

    text = ("lorem ipsum dolor sit amet " * 200) + "needle phrase here"
    few = PromptKeywordMatcher(text, expected_lookups=10)
    many = PromptKeywordMatcher(text, expected_lookups=10_000)
    default = PromptKeywordMatcher(text)
    for kw in ["needle phrase", "dolor sit", "absent words", "ip*um", "lorem"]:
        expected = _match_keyword(kw, text)
        assert few(kw) == many(kw) == default(kw) == expected
    assert few._trigrams is None
    assert many._trigrams is not None
    assert default._trigrams is not None
