"""Non-string frontmatter ``description`` (YAML int/bool) must not crash search or /skill."""

from pathlib import Path

import pytest

from gptme.lessons.index import LessonIndex
from gptme.lessons.parser import parse_lesson
from gptme.lessons.skill_commands import _make_skill_handler


@pytest.mark.parametrize(("raw", "expected"), [("12345", "12345"), ("true", "True")])
def test_non_string_description_is_coerced(tmp_path: Path, raw: str, expected: str):
    f = tmp_path / "SKILL.md"
    f.write_text(f"---\nname: s\ndescription: {raw}\n---\nbody\n")
    assert parse_lesson(f).metadata.description == expected


@pytest.mark.parametrize(("raw", "expected"), [("12345", "12345"), ("true", "True")])
def test_cursor_mdc_non_string_description_is_coerced(
    tmp_path: Path, raw: str, expected: str
):
    f = tmp_path / "rule.mdc"
    f.write_text(f"---\ndescription: {raw}\nglobs: ['*.py']\n---\nbody\n")
    assert parse_lesson(f).metadata.description == expected


@pytest.mark.parametrize("raw", ["[a, b]", "{x: 1}"])
def test_collection_description_is_ignored(tmp_path: Path, raw: str):
    f = tmp_path / "SKILL.md"
    f.write_text(f"---\nname: s\ndescription: {raw}\n---\nbody\n")
    assert parse_lesson(f).metadata.description is None


def test_search_and_skill_handler_survive_non_string_description(tmp_path: Path):
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: 12345\n---\n# My Skill\nBody\n",
        encoding="utf-8",
    )
    index = LessonIndex(lesson_dirs=[tmp_path])
    assert isinstance(index.search("nomatch"), list)
    assert index.search("1234")
    assert callable(_make_skill_handler(index.lessons[0], index))
