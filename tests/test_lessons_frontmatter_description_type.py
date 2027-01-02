"""Non-string frontmatter ``description`` (YAML int/bool) must not crash search or /skill."""

from pathlib import Path

import pytest

from gptme.lessons.index import LessonIndex
from gptme.lessons.parser import parse_lesson
from gptme.lessons.skill_commands import _make_skill_handler


@pytest.mark.parametrize("filename", ["SKILL.md", "rule.mdc"])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("12345", "12345"),
        ("true", "True"),
        ("yes", "True"),
        ("on", "True"),
        ("no", "False"),
        ("1:30", "90"),
        ("0x1F", "31"),
        ("010", "8"),
        (".inf", "inf"),
        ('"yes"', "yes"),
        ('"1:30"', "1:30"),
        ('"010"', "010"),
        ("null", None),
    ],
)
def test_description_scalar_normalization(
    tmp_path: Path, filename: str, raw: str, expected: str | None
):
    f = tmp_path / filename
    f.write_text(f"---\nname: s\ndescription: {raw}\n---\nbody\n")
    assert parse_lesson(f).metadata.description == expected


@pytest.mark.parametrize("filename", ["SKILL.md", "rule.mdc"])
@pytest.mark.parametrize("raw", ["[a, b]", "{x: 1}", "!!set {a: null, b: null}"])
def test_collection_description_is_ignored(tmp_path: Path, raw: str, filename: str):
    f = tmp_path / filename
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
