"""Unquoted numbers and yes/no words in a lesson's ``match`` lists must still match."""

from pathlib import Path

import pytest

from gptme.lessons.index import LessonIndex
from gptme.lessons.matcher import LessonMatcher, MatchContext
from gptme.lessons.parser import parse_lesson


def _lesson(tmp_path: Path, frontmatter: str, filename: str = "lesson.md") -> Path:
    path = tmp_path / filename
    path.write_text(f"---\n{frontmatter}\n---\n# Lesson\nbody\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("key", ["keywords", "patterns"])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[404, 502]", ["404", "502"]),
        ("404", ["404"]),
        ("[3.10, 010, 0x1F]", ["3.10", "010", "0x1F"]),
        ("[no, Yes]", ["no", "Yes"]),
        ("[2026-01-01]", ["2026-01-01"]),
        ("[git, 404, null, '', [a], {b: 1}]", ["git", "404"]),
        ("false", []),
        ("null", []),
        ("{a: 1}", []),
    ],
)
def test_match_values_keep_their_spelling(
    tmp_path: Path, key: str, raw: str, expected: list[str]
):
    lesson = parse_lesson(_lesson(tmp_path, f"match:\n  {key}: {raw}"))
    assert getattr(lesson.metadata, key) == expected


def test_values_through_alias_and_merge(tmp_path: Path):
    aliased = _lesson(tmp_path, "codes: &c [404]\nmatch:\n  keywords: *c")
    assert parse_lesson(aliased).metadata.keywords == ["404"]
    # The plain-text reading has no merged keys: the text entries must survive
    merged = _lesson(
        tmp_path, "base: &b\n  keywords: [git, 404]\nmatch:\n  <<: *b", "merged.md"
    )
    assert "git" in parse_lesson(merged).metadata.keywords


def test_number_keyword_triggers_the_lesson(tmp_path: Path):
    _lesson(tmp_path, "match:\n  keywords: [404]")
    lessons = LessonIndex(lesson_dirs=[tmp_path]).lessons
    context = MatchContext(message="the server answers 404 here")
    assert len(LessonMatcher().match(lessons, context)) == 1


def test_number_in_globs_does_not_lose_the_rule(tmp_path: Path):
    rule = _lesson(tmp_path, "globs: ['*.py', 1]", "rule.mdc")
    metadata = parse_lesson(rule).metadata
    assert metadata.globs == ["*.py"]
    assert "python" in metadata.keywords
