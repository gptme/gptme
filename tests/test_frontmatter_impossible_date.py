"""An impossible date in frontmatter makes PyYAML raise ``ValueError``."""

import pytest

from gptme.agent.doctor import DoctorReport, check_lessons
from gptme.lessons.index import LessonIndex
from gptme.lessons.installer import _parse_skill_frontmatter, validate_skill
from gptme.memory.schema import MemoryFrontmatterError, entry_from_text

RAW = "name: demo\ndescription: A demo\ndate: 2026-02-30\n"


def test_memory_frontmatter_impossible_date():
    text = f"---\n{RAW}keywords:\n  - a\n  - b\n---\nbody\n"
    assert entry_from_text(text).keywords == ["a", "b"]
    with pytest.raises(MemoryFrontmatterError):
        entry_from_text(text, strict=True)


def test_skill_frontmatter_impossible_date(tmp_path):
    skill = tmp_path / "SKILL.md"
    skill.write_text(
        f"---\n{RAW}metadata:\n  version: '1.0'\n---\nbody\n", encoding="utf-8"
    )
    fm = _parse_skill_frontmatter(skill)
    assert (fm["name"], fm["description"]) == ("demo", "A demo")
    assert fm["date"] == "2026-02-30"
    assert not any("frontmatter" in e for e in validate_skill(tmp_path))


def test_lesson_index_loads_skill_with_impossible_date(tmp_path):
    (tmp_path / "SKILL.md").write_text(f"---\n{RAW}---\nbody\n", encoding="utf-8")
    assert [s.metadata.name for s in LessonIndex([tmp_path]).lessons] == ["demo"]


def test_doctor_reports_impossible_date(tmp_path):
    lessons = tmp_path / "lessons"
    lessons.mkdir()
    (lessons / "demo.md").write_text(f"---\n{RAW}---\nbody\n", encoding="utf-8")
    report = DoctorReport()
    check_lessons(tmp_path, report)
    assert any("demo.md" in r.message for r in report.results)
