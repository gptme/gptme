"""Tests for BM25 z-score semantic scoring in HybridLessonMatcher.

Verifies parity with the CC hook's BM25 gate (gptme-contrib#1371):
- _bm25_zscores standardizes against per-query distribution
- _bm25_min_z scales down for small corpora
- HybridLessonMatcher falls back to BM25+keyword (not keyword-only) when
  sentence_transformers are unavailable
"""

import math
import random
from collections import Counter
from pathlib import Path

import pytest

from gptme.lessons.hybrid_matcher import (
    _BM25_B,
    _BM25_K1,
    _BM25_MIN_Z,
    _BM25_STANDOUT_FRACTION,
    HybridConfig,
    HybridLessonMatcher,
    _bm25_min_z,
    _bm25_score,
    _bm25_zscores,
    _build_bm25_index,
)
from gptme.lessons.matcher import MatchContext
from gptme.lessons.parser import Lesson, LessonMetadata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_lesson(
    name: str,
    description: str = "",
    keywords: list[str] | None = None,
    title: str = "",
) -> Lesson:
    return Lesson(
        path=Path(f"/fake/lessons/{name}.md"),
        metadata=LessonMetadata(
            keywords=keywords or [],
            description=description,
        ),
        title=title or name,
        description=description,
        category="test",
        body=f"# {name}\n{description}",
    )


def make_matcher_no_embedder() -> HybridLessonMatcher:
    """Return a HybridLessonMatcher with embeddings forcibly disabled."""
    m = HybridLessonMatcher(HybridConfig(enable_semantic=False, use_bm25_scoring=True))
    m.embedder = None  # ensure embedder is None regardless of env
    return m


# ---------------------------------------------------------------------------
# _bm25_zscores
# ---------------------------------------------------------------------------


class TestBm25Zscores:
    def test_empty(self):
        assert _bm25_zscores([]) == []

    def test_all_zero(self):
        # No nonzero scores → all z = 0.0
        assert _bm25_zscores([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]

    def test_single_nonzero(self):
        # Only one nonzero → degenerate, all z = 0.0
        result = _bm25_zscores([5.0, 0.0, 0.0])
        assert result == [0.0, 0.0, 0.0]

    def test_two_nonzero_ordered(self):
        # Two nonzero: z-scores are ±1 (symmetric). Higher raw → higher z.
        scores = [10.0, 2.0, 0.0]
        zs = _bm25_zscores(scores)
        assert zs[0] > zs[1]  # stronger match ranks higher
        assert zs[2] == 0.0  # zero-score gets 0.0

    def test_three_nonzero_standout(self):
        # The clear outlier should have a large positive z-score.
        scores = [100.0, 3.0, 3.0]
        zs = _bm25_zscores(scores)
        assert zs[0] > 0.0
        assert zs[0] > zs[1]
        assert zs[1] == zs[2]  # equal raw → equal z

    def test_all_equal_nonzero(self):
        # All equal non-zero → standard deviation is 0 → all z = 0.0
        result = _bm25_zscores([5.0, 5.0, 5.0])
        assert result == [0.0, 0.0, 0.0]

    def test_zero_scores_get_zero_z(self):
        scores = [50.0, 30.0, 0.0, 0.0]
        zs = _bm25_zscores(scores)
        assert zs[2] == 0.0
        assert zs[3] == 0.0


# ---------------------------------------------------------------------------
# _bm25_min_z
# ---------------------------------------------------------------------------


class TestBm25MinZ:
    def test_zero_nonzero(self):
        # n<3 → -inf (admit anything that passes the raw floor)
        assert _bm25_min_z(0) == -math.inf

    def test_one_nonzero(self):
        assert _bm25_min_z(1) == -math.inf

    def test_two_nonzero(self):
        assert _bm25_min_z(2) == -math.inf

    def test_three_nonzero_below_fixed(self):
        # With n=3, max attainable z = sqrt(3-1) ≈ 1.41, well below _BM25_MIN_Z=4.
        # _bm25_zscores uses population SD, whose ceiling is sqrt(n-1).
        result = _bm25_min_z(3)
        max_attainable = math.sqrt(3 - 1)
        assert result == pytest.approx(_BM25_STANDOUT_FRACTION * max_attainable)
        assert result < _BM25_MIN_Z

    def test_max_attainable_uses_population_sd_bound(self):
        """max_attainable must be sqrt(n-1), not (n-1)/sqrt(n).

        _bm25_zscores standardizes against a *population* SD (variance divided
        by n, see _bm25_zscores). Under population SD the largest reachable
        z-score from n values is sqrt(n-1); the (n-1)/sqrt(n) bound only holds
        for *sample* SD (variance / (n-1)), which this code does not use.

        Regression guard for the admission-threshold bug: pushing one outlier
        against n-1 equal lows yields an empirical max z of sqrt(n-1), and
        _bm25_min_z must scale that exact value (not the sample-SD bound).
        """
        for n in range(3, 12):
            scores = [100.0] + [1.0] * (n - 1)  # one clear standout
            empirical_max = max(_bm25_zscores(scores))
            # Empirical max z hits the population-SD ceiling sqrt(n-1).
            assert empirical_max == pytest.approx(math.sqrt(n - 1), abs=1e-9)
            # And it is NOT the sample-SD bound (n-1)/sqrt(n) the bug used.
            assert empirical_max != pytest.approx((n - 1) / math.sqrt(n), abs=1e-3)

            # n<26 keeps the standout term below the _BM25_MIN_Z cap, so
            # _bm25_min_z must reflect the raw sqrt(n-1) bound, scaled.
            assert _bm25_min_z(n) == pytest.approx(
                _BM25_STANDOUT_FRACTION * math.sqrt(n - 1)
            )

    def test_large_corpus_caps_at_min_z(self):
        # With n=1000, max attainable ≫ _BM25_MIN_Z; result should be _BM25_MIN_Z.
        result = _bm25_min_z(1000)
        assert result == pytest.approx(_BM25_MIN_Z)

    def test_monotone(self):
        # Threshold should be non-decreasing with corpus size.
        thresholds = [_bm25_min_z(n) for n in range(3, 50)]
        for a, b in zip(thresholds, thresholds[1:]):
            assert a <= b + 1e-9


# ---------------------------------------------------------------------------
# _bm25_score
# ---------------------------------------------------------------------------


class TestBm25Score:
    def _index_from_docs(self, docs: list[str]) -> dict:
        """Build a minimal BM25 index from raw text strings."""
        import re

        corpus = [re.findall(r"[a-z0-9]+", d.lower()) for d in docs]
        N = len(corpus)
        avg_dl = sum(len(d) for d in corpus) / max(N, 1)
        df: dict[str, int] = {}
        for tokens in corpus:
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1
        return {"corpus": corpus, "df": df, "N": N, "avg_dl": avg_dl}

    def test_empty_query(self):
        idx = self._index_from_docs(["hello world"])
        assert _bm25_score([], ["hello", "world"], idx) == 0.0

    def test_empty_doc(self):
        idx = self._index_from_docs([""])
        assert _bm25_score(["hello"], [], idx) == 0.0

    def test_exact_match_scores_positive(self):
        idx = self._index_from_docs(["git commit amend workflow"])
        score = _bm25_score(["git", "commit"], ["git", "commit", "amend"], idx)
        assert score > 0.0

    def test_no_overlap_zero(self):
        idx = self._index_from_docs(["database schema migration"])
        score = _bm25_score(["git", "commit"], ["database", "schema", "migration"], idx)
        assert score == 0.0

    def test_more_overlap_higher_score(self):
        idx = self._index_from_docs(["git commit amend", "database schema"])
        s1 = _bm25_score(["git", "commit"], ["git", "commit", "amend"], idx)
        s2 = _bm25_score(["git", "commit"], ["database", "schema"], idx)
        assert s1 > s2

    def test_counter_matches_per_token_reference(self):
        """A precomputed Counter and a token list score like the per-token loop."""
        rng = random.Random(0)
        vocab = [f"w{i}" for i in range(80)]
        docs = [" ".join(rng.choices(vocab, k=rng.randint(1, 25))) for _ in range(30)]
        idx = self._index_from_docs(docs)
        for size in (1, 50, 3000):
            query = rng.choices([*vocab[:40], "oov1", "oov2"], k=size)
            for doc in idx["corpus"]:
                expected = 0.0
                for term in set(query) & set(doc):
                    tf, df = doc.count(term), idx["df"][term]
                    idf = math.log((idx["N"] - df + 0.5) / (df + 0.5) + 1)
                    norm = _BM25_K1 * (
                        1 - _BM25_B + _BM25_B * len(doc) / max(idx["avg_dl"], 1)
                    )
                    weight = 1 + math.log(query.count(term))
                    expected += weight * idf * tf * (_BM25_K1 + 1) / (tf + norm)
                assert _bm25_score(query, doc, idx) == pytest.approx(expected)
                assert _bm25_score(Counter(query), doc, idx) == pytest.approx(expected)

    def test_term_order_in_lesson_does_not_break_ties(self):
        """Equal lessons must tie exactly: the z-score gate separates them otherwise."""
        idx = self._index_from_docs(
            ["alpha beta gamma delta", "delta gamma beta alpha"]
        )
        for counts in ((1, 2, 4, 8), (1, 2, 3, 5), (7, 3, 2, 1), (1, 3, 9, 6)):
            query = Counter(dict(zip(("alpha", "beta", "gamma", "delta"), counts)))
            first, second = (_bm25_score(query, doc, idx) for doc in idx["corpus"])
            assert first == second

    def test_query_is_counted_once_per_match(self, monkeypatch):
        """Prompt tokens must not be re-scanned for every lesson."""
        from gptme.lessons import hybrid_matcher

        seen: list[object] = []

        def record(query, doc, index):
            seen.append(query)
            return 0.0

        monkeypatch.setattr(hybrid_matcher, "_bm25_score", record)
        lessons = [make_lesson(f"l{i}", description="git commit") for i in range(3)]
        make_matcher_no_embedder()._match_with_bm25(
            lessons, MatchContext(message="git commit git")
        )
        assert len(seen) == 3
        assert all(q is seen[0] for q in seen)
        assert seen[0] == {"git": 2, "commit": 1}


# ---------------------------------------------------------------------------
# _build_bm25_index
# ---------------------------------------------------------------------------


class TestBuildBm25Index:
    def test_returns_expected_keys(self):
        lessons = [make_lesson("a", description="git commit amend guard")]
        idx = _build_bm25_index(lessons)
        assert "corpus" in idx
        assert "df" in idx
        assert "N" in idx
        assert "avg_dl" in idx

    def test_corpus_length_matches_lesson_count(self):
        lessons = [make_lesson(f"l{i}") for i in range(5)]
        idx = _build_bm25_index(lessons)
        assert idx["N"] == 5
        assert len(idx["corpus"]) == 5

    def test_keywords_included_in_index(self):
        lessons = [make_lesson("a", keywords=["amend", "git"])]
        idx = _build_bm25_index(lessons)
        assert "amend" in idx["df"]
        assert "git" in idx["df"]

    def test_empty_lessons(self):
        idx = _build_bm25_index([])
        assert idx["N"] == 0
        assert idx["corpus"] == []


# ---------------------------------------------------------------------------
# HybridLessonMatcher BM25 fallback (no embedder)
# ---------------------------------------------------------------------------


class TestHybridMatcherBm25Fallback:
    """When embeddings are unavailable, match() must use BM25+keyword scoring."""

    def _make_corpus(self) -> list[Lesson]:
        """A small diverse corpus for integration tests."""
        return [
            make_lesson(
                "git-amend",
                description="guard git commit amend shared worktree index sweep",
                keywords=["git commit --amend", "amend guard"],
            ),
            make_lesson(
                "bm25-scoring",
                description="bm25 relevance ranking term frequency inverse document frequency",
                keywords=[],
            ),
            make_lesson(
                "unrelated-topic",
                description="kubernetes pod resource limits memory cpu quota",
                keywords=[],
            ),
            make_lesson(
                "another-unrelated",
                description="ansible playbook idempotent deployment automation",
                keywords=[],
            ),
            make_lesson(
                "yet-another",
                description="docker image layer caching build performance",
                keywords=[],
            ),
        ]

    def test_no_embedder_calls_bm25_not_keyword_only(self):
        """BM25-matched lesson should appear even when it has no matching keyword."""
        corpus = self._make_corpus()
        matcher = make_matcher_no_embedder()
        context = MatchContext(
            message="bm25 term frequency relevance ranking lesson system"
        )
        results = matcher.match(corpus, context)
        slugs = [r.lesson.path.stem for r in results]
        # bm25-scoring has no keywords but IS the topic; it should surface via BM25
        assert "bm25-scoring" in slugs

    def test_bm25_tag_in_matched_by(self):
        """BM25-matched lessons should have a bm25:* tag in matched_by."""
        corpus = self._make_corpus()
        matcher = make_matcher_no_embedder()
        context = MatchContext(
            message="bm25 term frequency relevance ranking lesson system"
        )
        results = matcher.match(corpus, context)
        bm25_hit = next(
            (r for r in results if r.lesson.path.stem == "bm25-scoring"), None
        )
        assert bm25_hit is not None
        assert any(tag.startswith("bm25:") for tag in bm25_hit.matched_by)

    def test_keyword_match_still_works(self):
        """Keyword-backed lessons should still surface in the BM25 path."""
        corpus = self._make_corpus()
        matcher = make_matcher_no_embedder()
        context = MatchContext(message="I need to git commit --amend the last commit")
        results = matcher.match(corpus, context)
        slugs = [r.lesson.path.stem for r in results]
        assert "git-amend" in slugs

    def test_unrelated_prompt_suppresses_weak_matches(self):
        """A very focused prompt should not return every lesson in the corpus."""
        corpus = self._make_corpus()
        matcher = make_matcher_no_embedder()
        context = MatchContext(message="amend the last git commit safely")
        results = matcher.match(corpus, context)
        # Should NOT surface kubernetes or ansible lessons
        slugs = [r.lesson.path.stem for r in results]
        assert "unrelated-topic" not in slugs
        assert "another-unrelated" not in slugs

    def test_bm25_index_cached_across_calls(self):
        """Index should be rebuilt only when the lesson set changes."""
        corpus = self._make_corpus()
        matcher = make_matcher_no_embedder()
        ctx = MatchContext(message="git commit amend guard")
        matcher.match(corpus, ctx)
        index_id_first = id(matcher._bm25_index)
        matcher.match(corpus, ctx)
        assert id(matcher._bm25_index) == index_id_first  # same object reused

    def test_bm25_index_rebuilt_when_content_changes_at_same_path(self):
        """An edited lesson must not keep the scores of its old text."""
        matcher = make_matcher_no_embedder()
        ctx = MatchContext(message="git commit amend guard workflow")
        old = make_lesson("same", description="docker container volume network")
        new = make_lesson("same", description="git commit amend guard workflow")
        assert old.path == new.path
        assert matcher.match([old], ctx) == []
        assert [r.lesson for r in matcher.match([new], ctx)] == [new]

    def test_bm25_index_rebuilt_on_lesson_change(self):
        """Index should rebuild when a different lesson set is passed."""
        corpus = self._make_corpus()
        matcher = make_matcher_no_embedder()
        ctx = MatchContext(message="test query")
        matcher.match(corpus, ctx)
        new_corpus = corpus[:-1]  # remove one lesson
        matcher.match(new_corpus, ctx)
        assert matcher._bm25_index is not None
        assert matcher._bm25_index["N"] == len(new_corpus)

    def test_two_lesson_corpus_both_returned(self):
        """With only 2 highly relevant lessons, both should surface (n<3 gate)."""
        corpus = [
            make_lesson("a", description="git commit amend rewrite history"),
            make_lesson("b", description="git commit message conventional format"),
        ]
        matcher = make_matcher_no_embedder()
        ctx = MatchContext(message="how to write a git commit message")
        results = matcher.match(corpus, ctx)
        assert len(results) == 2

    def test_skill_name_match_in_bm25_path(self):
        """Skills matched by metadata.name must surface in the no-embedder path.

        Regression guard for the P1 Greptile finding: _match_with_bm25 previously
        omitted the name-variant matching present in LessonMatcher.match, causing
        name-only skills to score 0 and disappear from auto-injected lessons.
        """
        skill_lesson = Lesson(
            path=Path("/fake/lessons/python-repl.md"),
            metadata=LessonMetadata(keywords=[], name="python-repl"),
            title="Python REPL",
            description="",
            category="test",
            body="# Python REPL",
        )
        corpus = [skill_lesson] + self._make_corpus()
        matcher = make_matcher_no_embedder()

        # Plain name
        results = matcher.match(
            corpus, MatchContext(message="use the python-repl skill")
        )
        slugs = [r.lesson.path.stem for r in results]
        assert "python-repl" in slugs, "name match (hyphen) failed"

        # Hyphen→space variant
        results = matcher.match(corpus, MatchContext(message="run python repl now"))
        slugs = [r.lesson.path.stem for r in results]
        assert "python-repl" in slugs, "name match (space variant) failed"

        # Matched_by tag must reflect skill: prefix
        hit = next(r for r in results if r.lesson.path.stem == "python-repl")
        assert any(tag.startswith("skill:") for tag in hit.matched_by)

    def test_result_count_capped_by_max_lessons(self):
        """Should not exceed config.max_lessons even with a broad query."""
        corpus = [
            make_lesson(f"l{i}", description=f"lesson about topic {i} with details")
            for i in range(30)
        ]
        config = HybridConfig(max_lessons=5)
        matcher = make_matcher_no_embedder()
        matcher.config = config
        ctx = MatchContext(message="lesson about topic with details")
        results = matcher.match(corpus, ctx)
        assert len(results) <= 5

    def test_short_natural_language_prompt_surfaces_topical_lesson(self):
        """Short paraphrased prompts (no literal keywords) should match via BM25
        when >= 3 background lessons share single query words (so the z-gate +
        raw-floor path actually executes rather than small_corpus bypass)."""
        corpus = [
            make_lesson(
                "browser-verification",
                title="Browser Verification",
                description="Verify web frontend CSS changes visually in Chrome before pushing a PR",
                keywords=["push without browser check"],
            ),
            # Background lessons sharing one common word each so bm_n_nonzero >= 4
            make_lesson(
                "bg-changes",
                title="Changelog Formatting",
                description="Track breaking changes in release notes before tagging",
                keywords=[],
            ),
            make_lesson(
                "bg-pushing",
                title="Remote Branch Hygiene",
                description="Avoid force pushing shared release branches to origin",
                keywords=[],
            ),
            make_lesson(
                "bg-check",
                title="Preflight Verification",
                description="Always check disk quota and clean logs before running backups",
                keywords=[],
            ),
            *[
                make_lesson(
                    f"bg-{i}",
                    title=f"Background Topic {i}",
                    description=f"unrelated workflow note number {i} covering storage network index",
                    keywords=[],
                )
                for i in range(15)
            ],
        ]
        matcher = make_matcher_no_embedder()
        ctx = MatchContext(
            message="How do I visually check my frontend CSS changes in Chrome before pushing?"
        )
        results = matcher.match(corpus, ctx)
        slugs = [r.lesson.path.stem for r in results]
        assert "browser-verification" in slugs
        assert "bg-changes" not in slugs
        assert "bg-pushing" not in slugs
        assert "bg-check" not in slugs

    def test_small_corpus_bm25_scales_raw_floor_with_idf(self):
        """A small 3-lesson corpus must still match multi-term on-topic prompts
        despite lower max IDF than a 100-lesson corpus."""
        corpus = [
            make_lesson(
                "git-commit-format",
                title="Git Commit Message Format",
                description="Write conventional git commit message format with clear scopes",
                keywords=[],
            ),
            make_lesson(
                "docker-builds",
                title="Docker Cache Layers",
                description="Order Dockerfile instructions to maximize layer cache hits",
                keywords=[],
            ),
            make_lesson(
                "sqlite-wal",
                title="SQLite WAL Mode",
                description="Enable write-ahead logging for concurrent sqlite readers",
                keywords=[],
            ),
        ]
        matcher = make_matcher_no_embedder()
        results = matcher.match(
            corpus, MatchContext(message="git commit message format")
        )
        assert [r.lesson.path.stem for r in results] == ["git-commit-format"]

    def test_long_repeated_offtopic_prompt_does_not_false_inject(self):
        """Sublinear query-TF + stopword + overlap gating prevent repeated common
        words in long off-topic prompts from triggering false BM25 injections."""
        corpus = [
            make_lesson(
                "git-safety",
                title="Shared Checkout Git Safety",
                description="Never stash or reset in a shared git checkout edited by another session",
                keywords=["git stash"],
            ),
            *[
                make_lesson(
                    f"bg-{i}",
                    title=f"Agent Pattern {i}",
                    description=f"autonomous agent task selection workflow pattern {i} with checks",
                    keywords=[],
                )
                for i in range(20)
            ],
        ]
        matcher = make_matcher_no_embedder()
        long_offtopic = (
            "Write a SQL query joining orders, customers, and shipments with window "
            "functions for rolling 30-day revenue totals by region and product category. "
        ) * 15
        results = matcher.match(corpus, MatchContext(message=long_offtopic))
        assert results == []
