"""Tests for lesson matcher."""

from pathlib import Path

import pytest

from gptme.lessons.matcher import (
    LessonMatcher,
    MatchContext,
    MatchResult,
)
from gptme.lessons.parser import Lesson, LessonMetadata, parse_lesson


@pytest.fixture
def sample_lessons():
    """Create sample lessons for testing."""
    return [
        Lesson(
            title="Patch Lesson",
            category="tools",
            description="Patch best practices",
            body="# Patch Lesson\n\nContent",
            metadata=LessonMetadata(keywords=["patch", "file", "edit"]),
            path=Path("/lessons/patch.md"),
        ),
        Lesson(
            title="Shell Lesson",
            category="tools",
            description="Shell commands",
            body="# Shell Lesson\n\nContent",
            metadata=LessonMetadata(keywords=["shell", "command", "terminal"]),
            path=Path("/lessons/shell.md"),
        ),
        Lesson(
            title="Browser Lesson",
            category="tools",
            description="Browser usage",
            body="# Browser Lesson\n\nContent",
            metadata=LessonMetadata(keywords=["browser", "web", "http"]),
            path=Path("/lessons/browser.md"),
        ),
    ]


class TestMatchContext:
    """Tests for MatchContext dataclass."""

    def test_match_context_creation(self):
        """Test creating MatchContext."""
        context = MatchContext(message="test message")
        assert context.message == "test message"
        assert context.tools_used is None

    def test_match_context_with_tools(self):
        """Test MatchContext with tools."""
        context = MatchContext(message="test", tools_used=["shell", "patch"])
        assert context.tools_used == ["shell", "patch"]


class TestMatchResult:
    """Tests for MatchResult dataclass."""

    def test_match_result_creation(self, sample_lessons):
        """Test creating MatchResult."""
        result = MatchResult(
            lesson=sample_lessons[0],
            score=1.0,
            matched_by=["keyword:patch"],
        )
        assert result.lesson == sample_lessons[0]
        assert result.score == 1.0
        assert result.matched_by == ["keyword:patch"]


class TestLessonMatcher:
    """Tests for LessonMatcher class."""

    def test_matcher_single_keyword_match(self, sample_lessons):
        """Test matching with single keyword."""
        matcher = LessonMatcher()
        context = MatchContext(message="How do I use the patch tool?")

        results = matcher.match(sample_lessons, context)

        assert len(results) == 1
        assert results[0].lesson.title == "Patch Lesson"
        assert results[0].score == 1.0
        assert "keyword:patch" in results[0].matched_by

    def test_matcher_multiple_keyword_match(self, sample_lessons):
        """Test matching with multiple keywords."""
        matcher = LessonMatcher()
        context = MatchContext(message="Use patch to edit the file")

        results = matcher.match(sample_lessons, context)

        assert len(results) == 1
        assert results[0].lesson.title == "Patch Lesson"
        assert results[0].score == 3.0  # patch, file, edit
        assert len(results[0].matched_by) == 3

    def test_matcher_no_matches(self, sample_lessons):
        """Test matching with no keyword matches."""
        matcher = LessonMatcher()
        context = MatchContext(message="Something completely unrelated")

        results = matcher.match(sample_lessons, context)

        assert len(results) == 0

    def test_matcher_multiple_lessons_match(self, sample_lessons):
        """Test matching multiple lessons."""
        matcher = LessonMatcher()
        context = MatchContext(message="Use shell and browser tools")

        results = matcher.match(sample_lessons, context)

        assert len(results) == 2
        # Results should be sorted by score
        assert results[0].score >= results[1].score

    def test_matcher_case_insensitive(self, sample_lessons):
        """Test that matching is case insensitive."""
        matcher = LessonMatcher()
        context = MatchContext(message="PATCH the FILE")

        results = matcher.match(sample_lessons, context)

        assert len(results) == 1
        assert results[0].lesson.title == "Patch Lesson"

    def test_matcher_with_threshold(self, sample_lessons):
        """Test matching with score threshold."""
        matcher = LessonMatcher()
        context = MatchContext(message="patch file edit")

        # With threshold 2.0, should only include lessons with 2+ matches
        results = matcher.match(sample_lessons, context, threshold=2.0)

        assert len(results) == 1
        assert results[0].score > 2.0

    def test_matcher_sorting_by_score(self):
        """Test that results are sorted by score descending."""
        lessons = [
            Lesson(
                title="Lesson A",
                category="tools",
                description="Description A",
                body="Body A",
                metadata=LessonMetadata(keywords=["one"]),
                path=Path("/a.md"),
            ),
            Lesson(
                title="Lesson B",
                category="tools",
                description="Description B",
                body="Body B",
                metadata=LessonMetadata(keywords=["one", "two", "three"]),
                path=Path("/b.md"),
            ),
            Lesson(
                title="Lesson C",
                category="tools",
                description="Description C",
                body="Body C",
                metadata=LessonMetadata(keywords=["one", "two"]),
                path=Path("/c.md"),
            ),
        ]

        matcher = LessonMatcher()
        context = MatchContext(message="one two three")

        results = matcher.match(lessons, context)

        # Should be sorted: B (3), C (2), A (1)
        assert len(results) == 3
        assert results[0].lesson.title == "Lesson B"
        assert results[1].lesson.title == "Lesson C"
        assert results[2].lesson.title == "Lesson A"

    def test_match_keywords_explicit(self, sample_lessons):
        """Test match_keywords method."""
        matcher = LessonMatcher()
        keywords = ["shell", "terminal"]

        results = matcher.match_keywords(sample_lessons, keywords)

        assert len(results) == 1
        assert results[0].lesson.title == "Shell Lesson"
        assert results[0].score == 2.0
        assert len(results[0].matched_by) == 2

    def test_match_keywords_no_matches(self, sample_lessons):
        """Test match_keywords with no matches."""
        matcher = LessonMatcher()
        keywords = ["nonexistent", "missing"]

        results = matcher.match_keywords(sample_lessons, keywords)

        assert len(results) == 0

    def test_match_keywords_sorting(self):
        """Test that match_keywords sorts by score."""
        lessons = [
            Lesson(
                title="Lesson A",
                category="tools",
                description="Description A",
                body="Body A",
                metadata=LessonMetadata(keywords=["key1"]),
                path=Path("/a.md"),
            ),
            Lesson(
                title="Lesson B",
                category="tools",
                description="Description B",
                body="Body B",
                metadata=LessonMetadata(keywords=["key1", "key2", "key3"]),
                path=Path("/b.md"),
            ),
        ]

        matcher = LessonMatcher()
        keywords = ["key1", "key2", "key3"]

        results = matcher.match_keywords(lessons, keywords)

        assert len(results) == 2
        assert results[0].lesson.title == "Lesson B"  # Higher score
        assert results[1].lesson.title == "Lesson A"  # Lower score


class TestSkillMatching:
    """Tests for Anthropic skill format matching (name and description)."""

    @pytest.fixture
    def sample_skills(self):
        """Create sample skills for testing."""
        return [
            Lesson(
                title="Python REPL Skill",
                category="skills",
                description="Interactive Python REPL automation",
                body="# Python REPL Skill\n\nContent",
                metadata=LessonMetadata(
                    name="python-repl",
                    description="Interactive Python REPL automation with common helpers and best practices",
                ),
                path=Path("/skills/python-repl/SKILL.md"),
            ),
            Lesson(
                title="Context Optimization",
                category="skills",
                description="Optimize context window usage",
                body="# Context Optimization\n\nContent",
                metadata=LessonMetadata(
                    name="context-optimization",
                    description="Techniques for optimizing context window usage and token efficiency",
                ),
                path=Path("/skills/context-optimization/SKILL.md"),
            ),
            Lesson(
                title="Tool Design Skill",
                category="skills",
                description="Design effective tools",
                body="# Tool Design Skill\n\nContent",
                metadata=LessonMetadata(
                    name="tool-design",
                    description="Best practices for designing effective AI assistant tools",
                ),
                path=Path("/skills/tool-design/SKILL.md"),
            ),
        ]

    def test_skill_name_match_exact(self, sample_skills):
        """Test matching skill by exact name."""
        matcher = LessonMatcher()
        context = MatchContext(message="I need help with python-repl")

        results = matcher.match(sample_skills, context)

        assert len(results) == 1
        assert results[0].lesson.title == "Python REPL Skill"
        assert "skill:python-repl" in results[0].matched_by
        assert results[0].score >= 1.5  # name match weight

    def test_skill_name_match_with_spaces(self, sample_skills):
        """Test matching skill name with spaces instead of hyphens."""
        matcher = LessonMatcher()
        context = MatchContext(message="How do I use python repl?")

        results = matcher.match(sample_skills, context)

        assert len(results) == 1
        assert results[0].lesson.title == "Python REPL Skill"
        assert "skill:python-repl" in results[0].matched_by

    def test_skill_name_match_no_separator(self, sample_skills):
        """Test matching skill name without any separator."""
        matcher = LessonMatcher()
        context = MatchContext(message="pythonrepl tips")

        results = matcher.match(sample_skills, context)

        assert len(results) == 1
        assert results[0].lesson.title == "Python REPL Skill"

    def test_skill_description_match(self, sample_skills):
        """Test that description matching is disabled.

        Description-based word matching was removed because common words
        (e.g., "context", "agent", "model") caused 100% trigger rates.
        See: https://github.com/gptme/gptme-contrib/issues/139
        """
        matcher = LessonMatcher()
        # Use words from description: "token efficiency"
        context = MatchContext(
            message="I need to improve token efficiency in my prompts"
        )

        results = matcher.match(sample_skills, context)

        # Description matching is disabled - no results expected
        # Skills should use explicit keywords: in frontmatter
        assert len(results) == 0

    def test_skill_matches_by_name_only(self, sample_skills):
        """Test that skills match by name (description matching is disabled)."""
        matcher = LessonMatcher()
        context = MatchContext(message="python-repl usage")

        results = matcher.match(sample_skills, context)

        # Name match should work
        assert len(results) >= 1
        assert results[0].lesson.title == "Python REPL Skill"
        # Should only match by skill name
        matched_types = [m.split(":")[0] for m in results[0].matched_by]
        assert "skill" in matched_types

    def test_mixed_lessons_and_skills(self, sample_lessons, sample_skills):
        """Test matching with both lessons and skills."""
        matcher = LessonMatcher()
        all_content = sample_lessons + sample_skills
        context = MatchContext(message="I need to patch a file and use python-repl")

        results = matcher.match(all_content, context)

        # Should match both lesson (patch) and skill (python-repl)
        assert len(results) >= 2
        titles = [r.lesson.title for r in results]
        assert "Patch Lesson" in titles
        assert "Python REPL Skill" in titles

    def test_skill_no_match_when_unrelated(self, sample_skills):
        """Test that skills don't match on unrelated content."""
        matcher = LessonMatcher()
        context = MatchContext(message="What is the weather like today?")

        results = matcher.match(sample_skills, context)

        # Should have no matches
        assert len(results) == 0

    @staticmethod
    def _skill(name: str) -> Lesson:
        return Lesson(
            title=f"{name} skill",
            category="skills",
            description="",
            body="content",
            metadata=LessonMetadata(name=name),
            path=Path(f"/skills/{name}/SKILL.md"),
        )

    @pytest.mark.parametrize(
        "message",
        [
            "send the email",
            "the backend is down",
            "this will depend on CI",
            "the PR is pending review",
            "end",
            "we reached the end of the file",
            "path/to/end",
            "use /endpoint here",
        ],
    )
    def test_short_skill_name_needs_explicit_invocation(self, message):
        """A short common-word name never matches as a substring or plain word (#4869)."""
        results = LessonMatcher().match([self._skill("end")], MatchContext(message))
        assert results == []

    @pytest.mark.parametrize(
        "message",
        ["/end", "please /end now", "/skill:end", "skill:end", "run the end skill"],
    )
    def test_short_skill_name_explicit_invocation_matches(self, message):
        results = LessonMatcher().match([self._skill("end")], MatchContext(message))
        assert len(results) == 1
        assert results[0].matched_by == ["skill:end"]

    @pytest.mark.parametrize(
        ("name", "message"),
        [
            ("ship", "a long relationship"),
            ("spec", "inspect the logs"),
            ("auth", "the commit author"),
            ("plan", "an explanation"),
            ("python-repl", "mypython-repl wrapper"),
            ("python-repl", "notpythonrepl"),
            ("debugging", "the debuggingtools package"),
        ],
    )
    def test_skill_name_not_matched_inside_words(self, name, message):
        results = LessonMatcher().match([self._skill(name)], MatchContext(message))
        assert results == []

    def test_long_skill_name_matches_on_word_boundary(self):
        results = LessonMatcher().match(
            [self._skill("debugging")], MatchContext("start debugging, please")
        )
        assert len(results) == 1

    def test_deduplication_by_resolved_path(self, tmp_path):
        """Test that duplicate lessons (same resolved path) are deduplicated.

        This tests the fix for issue #1059 where lessons matching multiple
        keywords could appear multiple times in results.
        """
        # Create a lesson file
        lesson_dir = tmp_path / "lessons"
        lesson_dir.mkdir()
        lesson_file = lesson_dir / "test-lesson.md"
        lesson_file.write_text(
            """---
match:
  keywords:
    - "keyword one"
    - "keyword two"
status: active
---
# Test Lesson

Test content.
"""
        )

        # Parse the lesson twice (simulating duplicate entries in index)
        from gptme.lessons.parser import parse_lesson

        lesson1 = parse_lesson(lesson_file)
        lesson2 = parse_lesson(lesson_file)

        # Both should have the same resolved path
        assert lesson1.path == lesson2.path

        # Create list with duplicates (simulating a bug in indexing)
        lessons_with_duplicates = [lesson1, lesson2]

        # Match should deduplicate
        matcher = LessonMatcher()
        context = MatchContext(message="This contains keyword one and keyword two")

        results = matcher.match(lessons_with_duplicates, context)

        # Should only return ONE result despite two entries in input
        assert len(results) == 1
        assert results[0].lesson.title == "Test Lesson"
        # Should have both keywords in matched_by
        assert "keyword:keyword one" in results[0].matched_by
        assert "keyword:keyword two" in results[0].matched_by

    def test_match_keywords_deduplication(self, tmp_path):
        """Test that match_keywords also deduplicates by resolved path.

        Ensures consistency between match() and match_keywords() methods.
        """
        # Create a lesson file
        lesson_dir = tmp_path / "lessons"
        lesson_dir.mkdir()
        lesson_file = lesson_dir / "test-lesson.md"
        lesson_file.write_text(
            """---
match:
  keywords:
    - "keyword one"
    - "keyword two"
status: active
---
# Test Lesson

Test content.
"""
        )

        # Parse the lesson twice (simulating duplicate entries)
        from gptme.lessons.parser import parse_lesson

        lesson1 = parse_lesson(lesson_file)
        lesson2 = parse_lesson(lesson_file)

        # Create list with duplicates
        lessons_with_duplicates = [lesson1, lesson2]

        # match_keywords should also deduplicate
        matcher = LessonMatcher()
        results = matcher.match_keywords(
            lessons_with_duplicates, ["keyword one", "keyword two"]
        )

        # Should only return ONE result despite two entries in input
        assert len(results) == 1
        assert results[0].lesson.title == "Test Lesson"


class TestToolMatching:
    """Tests for tool-based lesson matching."""

    def test_tool_match_exact_case(self):
        """Test tool matching with exact case."""
        lessons = [
            Lesson(
                title="Shell Guide",
                category="tools",
                description="Shell tips",
                body="# Shell\n\nContent",
                metadata=LessonMetadata(keywords=["shell"], tools=["shell"]),
                path=Path("/lessons/shell-guide.md"),
            ),
        ]
        matcher = LessonMatcher()
        context = MatchContext(message="running a command", tools_used=["shell"])
        results = matcher.match(lessons, context)

        assert len(results) == 1
        assert "tool:shell" in results[0].matched_by

    def test_tool_match_case_insensitive(self):
        """Test tool matching is case-insensitive."""
        lessons = [
            Lesson(
                title="Patch Guide",
                category="tools",
                description="Patch tips",
                body="# Patch\n\nContent",
                metadata=LessonMetadata(keywords=[], tools=["Patch"]),
                path=Path("/lessons/patch-guide.md"),
            ),
        ]
        matcher = LessonMatcher()
        # Context has lowercase tool name (from code blocks)
        context = MatchContext(message="editing a file", tools_used=["patch"])
        results = matcher.match(lessons, context)

        assert len(results) == 1
        assert "tool:Patch" in results[0].matched_by

    def test_tool_match_case_insensitive_reverse(self):
        """Test tool matching when lesson has lowercase but context has mixed case."""
        lessons = [
            Lesson(
                title="IPython Guide",
                category="tools",
                description="IPython tips",
                body="# IPython\n\nContent",
                metadata=LessonMetadata(keywords=[], tools=["ipython"]),
                path=Path("/lessons/ipython-guide.md"),
            ),
        ]
        matcher = LessonMatcher()
        context = MatchContext(message="analyzing data", tools_used=["IPython"])
        results = matcher.match(lessons, context)

        assert len(results) == 1
        assert "tool:ipython" in results[0].matched_by

    def test_tool_no_match(self):
        """Test tool matching returns nothing for unmatched tools."""
        lessons = [
            Lesson(
                title="Browser Guide",
                category="tools",
                description="Browser tips",
                body="# Browser\n\nContent",
                metadata=LessonMetadata(keywords=[], tools=["browser"]),
                path=Path("/lessons/browser-guide.md"),
            ),
        ]
        matcher = LessonMatcher()
        context = MatchContext(message="something", tools_used=["shell"])
        results = matcher.match(lessons, context)

        assert len(results) == 0


# --- realpath resolver (dedupe without per-file realpath) ---------------------


def _tree(tmp_path):
    import os

    real = tmp_path / "real"
    real.mkdir()
    (real / "a.md").write_text("a")
    (real / "b.md").write_text("b")
    (tmp_path / "dirlink").symlink_to(real, target_is_directory=True)
    (tmp_path / "filelink.md").symlink_to(real / "a.md")
    (tmp_path / "dangling.md").symlink_to(tmp_path / "missing.md")
    os.makedirs(tmp_path / "x" / "..", exist_ok=True)
    return [
        real / "a.md",
        real / "b.md",
        tmp_path / "dirlink" / "a.md",  # via directory symlink
        tmp_path / "filelink.md",  # file symlink
        tmp_path / "dangling.md",  # dangling link
        tmp_path / "x" / ".." / "real" / "a.md",  # non-normalized
        tmp_path / "real" / "nonexistent.md",
    ]


def test_realpath_resolver_equals_os_realpath(tmp_path):
    import os

    from gptme.lessons.matcher import _RealpathResolver

    resolve = _RealpathResolver()
    for path in _tree(tmp_path):
        assert resolve(path) == os.path.realpath(path), path
        assert resolve(str(path)) == os.path.realpath(path), path


def test_realpath_resolver_resolves_each_directory_once(tmp_path, monkeypatch):
    import os

    from gptme.lessons.matcher import _RealpathResolver

    d = tmp_path / "lessons"
    d.mkdir()
    files = []
    for i in range(50):
        (d / f"l{i}.md").write_text("x")
        files.append(d / f"l{i}.md")
    calls: list[str] = []
    real = os.path.realpath

    def counting_realpath(p, **kw):
        calls.append(p)
        return real(p, **kw)

    monkeypatch.setattr(os.path, "realpath", counting_realpath)
    resolve = _RealpathResolver()
    for f in files:
        resolve(f)
    assert len(calls) == 1


def test_match_dedupes_symlinked_duplicates(tmp_path):
    from gptme.lessons.matcher import LessonMatcher, MatchContext
    from gptme.lessons.parser import Lesson, LessonMetadata

    paths = _tree(tmp_path)[:4]

    def mk(p):
        return Lesson(
            path=p,
            metadata=LessonMetadata(keywords=["alpha"]),
            title="t",
            description="",
            category="c",
            body="",
        )

    lessons = [mk(p) for p in paths]
    results = LessonMatcher().match(lessons, MatchContext(message="alpha"))
    # a.md (3 aliases) and b.md -> two distinct physical files
    assert len(results) == 2
    assert [r.lesson.path for r in results] == [paths[0], paths[1]]


@pytest.mark.parametrize(
    "name",
    ["end", "spec", "python-repl", "code-review", "Pre-Commit", "İstanbul", "straße"],
)
@pytest.mark.parametrize(
    "message",
    [
        "",
        "please /end now",
        "use skill:end please",
        "the end skill",
        "send the backend",
        "run python repl here",
        "run pythonrepl here",
        "run python-repl here",
        "do a code review of this",
        "xcode-review",
        "code-reviews",
        "pre commit hook",
        "precommit",
        "/skill:spec and /spec",
        "spec",
        "i̇stanbul trip",
        "STRASSE and straße",
    ],
)
def test_skill_name_mentioned_equals_regex(name, message):
    """The literal prefilter must never change the regex result."""
    from gptme.lessons.matcher import _skill_name_mentioned, _skill_name_pattern

    lowered = message.lower()
    assert _skill_name_mentioned(name, lowered) == bool(
        _skill_name_pattern(name).search(lowered)
    )


def test_skill_name_mentioned_literals_cover_every_form():
    from gptme.lessons.matcher import _skill_name_literals, _skill_name_pattern

    for name in ["end", "python-repl", "Code-Review"]:
        for literal in _skill_name_literals(name):
            assert literal in name.lower() or literal in {
                name.lower().replace("-", " "),
                name.lower().replace("-", ""),
            }
    assert _skill_name_pattern("python-repl").search("python repl")


class TestAlwaysApply:
    """Cursor `alwaysApply: true` rules match whatever the message says."""

    def _rule(self) -> Lesson:
        return Lesson(
            title="Reply in Chinese",
            category="rules",
            description="",
            body="# Reply in Chinese\n\nAlways reply in Simplified Chinese.",
            metadata=LessonMetadata(
                keywords=["code", "development", "project"], always_apply=True
            ),
            path=Path("/proj/.cursor/rules/index.mdc"),
        )

    def test_matches_a_message_without_its_keywords(self):
        results = LessonMatcher().match(
            [self._rule()],
            MatchContext(message="Hello. What can you help me with here?"),
        )
        assert [r.lesson.title for r in results] == ["Reply in Chinese"]
        assert results[0].matched_by == ["always_apply"]

    def test_comes_before_higher_scoring_keyword_matches(self, sample_lessons):
        results = LessonMatcher().match(
            [*sample_lessons, self._rule()],
            MatchContext(message="patch the file, edit it"),
        )
        assert results[0].lesson.title == "Reply in Chinese"
        assert results[1].lesson.title == "Patch Lesson"
        assert results[1].score > results[0].score

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("true", True), ('"true"', True), ("false", False), ('"false"', False)]
        + [("", False), ("[1]", False)],
    )
    def test_the_value_is_read_as_a_bool(self, tmp_path, value, expected):
        rule = tmp_path / "rule.mdc"
        rule.write_text(f"---\nalwaysApply: {value}\n---\n# Rule\n", encoding="utf-8")
        assert parse_lesson(rule).metadata.always_apply is expected
