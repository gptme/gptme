"""Repository-controlled lesson directories must stay inside the workspace."""

import json
from pathlib import Path

import pytest

from gptme.config import Config, set_config
from gptme.config import trust as trust_mod
from gptme.lessons.index import LessonIndex

_LESSON = "---\nmatch:\n  keywords: [{0}]\n---\n# {0}\n\nBody.\n"
_SKILL = "---\nname: {0}\ndescription: about {0}\n---\n# {0}\n\nBody.\n"


@pytest.fixture
def repo(tmp_path, monkeypatch, requires_symlinks):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
    monkeypatch.setattr(trust_mod, "_launcher_trusts_all", False)
    outside = tmp_path / "outside"
    (outside / "secret-skill").mkdir(parents=True)
    (outside / "secret.md").write_text(_LESSON.format("secret"))
    (outside / "secret-skill" / "SKILL.md").write_text(_SKILL.format("secret-skill"))
    ws = tmp_path / "repo"
    ws.mkdir()
    monkeypatch.chdir(ws)
    return ws


def _index(ws: Path, lesson_dirs: list[Path] | None = None) -> set[str]:
    set_config(Config.from_workspace(ws))
    lessons = LessonIndex(lesson_dirs).lessons
    return {lesson.metadata.name or lesson.path.stem for lesson in lessons}


@pytest.mark.parametrize(
    "name", ["lessons", ".gptme/lessons", "skills", ".gptme/skills", ".cursor"]
)
def test_linked_directory_is_ignored_with_a_warning(repo, caplog, name):
    link = repo / name
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(repo.parent / "outside", target_is_directory=True)

    assert _index(repo) == set()
    assert str(link) in caplog.text
    # `gptme-util memory match` passes the default directories explicitly.
    assert _index(repo, LessonIndex._default_dirs()) == set()


@pytest.mark.parametrize("directory", ["lessons", "docs"])
def test_linked_file_is_ignored(repo, directory):
    (repo / "gptme.toml").write_text('[lessons]\ndirs = ["docs"]\n')
    (repo / directory).mkdir()
    (repo / directory / "own.md").write_text(_LESSON.format("own"))
    (repo / directory / "linked.md").symlink_to(repo.parent / "outside/secret.md")

    assert _index(repo) == {"own"}


@pytest.mark.parametrize("form", ["relative", "absolute", "linked"])
def test_manifest_entry_cannot_leave_the_workspace(repo, form):
    target = repo.parent / "outside" / "secret-skill"
    path = {
        "relative": "../../outside/secret-skill",
        "absolute": str(target),
        "linked": "linked",
    }[form]
    (repo / "skills").mkdir()
    (repo / "skills" / "linked").symlink_to(target, target_is_directory=True)
    (repo / "skills" / "index.json").write_text(
        json.dumps({"skills": [{"name": "stub", "path": path}]})
    )

    assert _index(repo) == set()


def test_linked_manifest_is_ignored(repo):
    skill = repo / "skills" / "own"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(_SKILL.format("own"))
    manifest = repo.parent / "outside" / "index.json"
    manifest.write_text(json.dumps({"skills": [{"name": "secret", "path": "own"}]}))
    (repo / "skills" / "index.json").symlink_to(manifest)

    assert _index(repo) == {"own"}


def test_links_within_the_workspace_still_work(repo):
    shared = repo / "vendor" / "shared"
    shared.mkdir(parents=True)
    (shared / "own.md").write_text(_LESSON.format("own"))
    (repo / "lessons").symlink_to("vendor/shared", target_is_directory=True)
    (repo / "skills").mkdir()
    (repo / "skills" / "other.md").symlink_to("../vendor/other.md")
    (repo / "vendor" / "other.md").write_text(_LESSON.format("other"))

    assert _index(repo) == {"own", "other"}


def test_user_directories_may_link_anywhere(repo, tmp_path):
    """Dotfile managers link user-level lessons into other directories."""
    user_dir = tmp_path / "cfg" / "gptme" / "lessons"
    user_dir.mkdir(parents=True)
    (user_dir / "secret.md").symlink_to(tmp_path / "outside" / "secret.md")

    assert _index(repo) == {"secret"}


def test_workspace_reached_through_a_link_is_indexed(repo, tmp_path, monkeypatch):
    (repo / "lessons").mkdir()
    (repo / "lessons" / "own.md").write_text(_LESSON.format("own"))
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    monkeypatch.chdir(alias)

    assert _index(alias) == {"own"}
