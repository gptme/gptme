"""User-installed directory links participate in discovery and command refresh."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from gptme.config import Config, set_config
from gptme.lessons.index import LessonIndex, clear_cache
from gptme.lessons.skill_commands import unregister_skill_commands

_SKILL = "---\nname: end\ndescription: Finish the session\n---\n# End\n\nWrap up.\n"


@pytest.fixture
def user_skills(tmp_path: Path, monkeypatch, requires_symlinks) -> Iterator[Path]:
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("GPTME_LESSONS_EXTRA_DIRS", raising=False)
    monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    set_config(Config.from_workspace(workspace))
    clear_cache()
    yield home
    unregister_skill_commands()
    clear_cache()


def _target(tmp_path: Path) -> Path:
    target = tmp_path / "installed" / "end"
    target.mkdir(parents=True)
    (target / "SKILL.md").write_text(_SKILL)
    return target


@pytest.mark.parametrize(
    "root", [".claude/skills", ".agents/skills", ".config/gptme/skills"]
)
def test_user_skill_directory_links(user_skills: Path, tmp_path: Path, root: str):
    directory = user_skills / root
    directory.mkdir(parents=True)
    target = _target(tmp_path)
    (directory / "end").symlink_to(target, target_is_directory=True)

    index = LessonIndex()

    assert [lesson.metadata.name for lesson in index.lessons] == ["end"]
    assert index.lessons[0].path.resolve() == target / "SKILL.md"


def test_user_links_deduplicate_and_terminate(user_skills: Path, tmp_path: Path):
    directory = user_skills / ".claude" / "skills"
    directory.mkdir(parents=True)
    target = _target(tmp_path)
    (directory / "end").symlink_to(target, target_is_directory=True)
    (directory / "alias").symlink_to(target, target_is_directory=True)
    (directory / "broken").symlink_to(tmp_path / "missing", target_is_directory=True)
    (directory / "self").symlink_to("self", target_is_directory=True)
    (directory / "cycle-a").symlink_to("cycle-b", target_is_directory=True)
    (directory / "cycle-b").symlink_to("cycle-a", target_is_directory=True)
    (target / "back").symlink_to(directory, target_is_directory=True)
    other_root = user_skills / ".agents" / "skills"
    other_root.mkdir(parents=True)
    (other_root / "same").symlink_to(target, target_is_directory=True)

    index = LessonIndex()
    index.refresh()

    assert [lesson.metadata.name for lesson in index.lessons] == ["end"]


def test_lesson_refresh_registers_linked_skill(user_skills: Path, tmp_path: Path):
    from gptme.commands.base import get_user_commands
    from gptme.lessons.commands import _lesson_refresh
    from gptme.lessons.skill_commands import register_skill_commands

    directory = user_skills / ".claude" / "skills"
    directory.mkdir(parents=True)
    register_skill_commands()
    assert "/skill:end" not in get_user_commands()
    link = directory / "end"
    link.symlink_to(_target(tmp_path), target_is_directory=True)

    assert "Error" not in _lesson_refresh()
    assert "/skill:end" in get_user_commands()
    assert "/end" in get_user_commands()

    link.unlink()
    assert "Error" not in _lesson_refresh()
    assert "/skill:end" not in get_user_commands()
    assert "/end" not in get_user_commands()


def test_alias_collision_does_not_hide_real_directory(user_skills: Path, monkeypatch):
    """An alias rejected by precedence must not suppress the real file's path."""
    import os

    earlier = user_skills / ".config" / "gptme" / "lessons" / "alias"
    earlier.mkdir(parents=True)
    (earlier / "foo.md").write_text("# Earlier\n\nEarlier lesson.\n")
    directory = user_skills / ".claude" / "skills"
    actual = directory / "actual"
    actual.mkdir(parents=True)
    (actual / "foo.md").write_text("# Actual\n\nDistinct lesson.\n")
    (directory / "alias").symlink_to(actual, target_is_directory=True)

    walk = os.walk

    def alias_first(*args, **kwargs):
        for root, dirs, files in walk(*args, **kwargs):
            # Filesystem enumeration order is unspecified; force the failing order.
            dirs.sort(key=lambda name: name != "alias")
            yield root, dirs, files

    monkeypatch.setattr(os, "walk", alias_first)

    index = LessonIndex()

    assert {lesson.path for lesson in index.lessons} == {
        earlier / "foo.md",
        actual / "foo.md",
    }
