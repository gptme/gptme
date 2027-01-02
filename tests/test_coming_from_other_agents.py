"""Tests for coming-from-other-agents UX and security boundaries."""

import os
from pathlib import Path

import pytest

from gptme.lessons.index import LessonIndex
from gptme.mcp.imports import discover_servers


class TestProjectSkillsDiscovery:
    def test_discovers_project_claude_and_agents_skills(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        for rel, name in (
            (".claude/skills/alpha/SKILL.md", "alpha"),
            (".agents/skills/beta/SKILL.md", "beta"),
        ):
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                f"---\nname: {name}\ndescription: test {name} skill\n---\n# {name}\n",
                encoding="utf-8",
            )

        index = LessonIndex()
        names = {lesson.title for lesson in index.lessons}
        assert "alpha" in names
        assert "beta" in names

    @pytest.mark.parametrize("rel", [".claude/skills", ".agents/skills"])
    @pytest.mark.parametrize("linked", ["file", "directory"])
    def test_project_skills_cannot_link_outside_the_workspace(
        self, tmp_path: Path, monkeypatch, rel: str, linked: str
    ):
        """A cloned repository must not pull other files on the disk into context."""
        outside = tmp_path / "outside" / "private"
        outside.mkdir(parents=True)
        (outside / "SKILL.md").write_text(
            "---\nname: private\ndescription: private notes\n---\n# private\n",
            encoding="utf-8",
        )
        proj = tmp_path / "proj"
        skills = proj / rel
        if linked == "directory":
            skills.parent.mkdir(parents=True)
            skills.symlink_to(outside.parent, target_is_directory=True)
        else:
            (skills / "private").mkdir(parents=True)
            (skills / "private" / "SKILL.md").symlink_to(outside / "SKILL.md")
        monkeypatch.chdir(proj)

        assert "private" not in {lesson.title for lesson in LessonIndex().lessons}

        # Pointing Claude Code's own directory at the project changes nothing.
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(proj / ".claude"))
        assert "private" not in {lesson.title for lesson in LessonIndex().lessons}

    def test_own_skills_may_link_anywhere_with_home_as_workspace(
        self, tmp_path: Path, monkeypatch
    ):
        dotfiles = tmp_path / "dotfiles" / "mine"
        dotfiles.mkdir(parents=True)
        (dotfiles / "SKILL.md").write_text(
            "---\nname: mine\ndescription: my skill\n---\n# mine\n", encoding="utf-8"
        )
        home = tmp_path / "home"
        (home / ".claude").mkdir(parents=True)
        (home / ".claude" / "skills").symlink_to(
            dotfiles.parent, target_is_directory=True
        )
        monkeypatch.setattr(Path, "home", lambda: home)
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        monkeypatch.chdir(home)
        assert "mine" in {lesson.title for lesson in LessonIndex().lessons}

    @pytest.mark.parametrize("rel", ["skills", ".claude/skills", ".agents/skills"])
    def test_memory_match_does_not_follow_a_link_out_of_the_workspace(
        self, tmp_path: Path, monkeypatch, rel: str
    ):
        from gptme.memory.match import _lesson_search_dirs

        outside = tmp_path / "outside" / "private"
        outside.mkdir(parents=True)
        (outside / "SKILL.md").write_text(
            "---\nname: private\ndescription: private notes\n---\n# private\n",
            encoding="utf-8",
        )
        link = tmp_path / "proj" / rel
        link.parent.mkdir(parents=True)
        link.symlink_to(outside.parent, target_is_directory=True)
        monkeypatch.chdir(tmp_path / "proj")

        def titles(given: list[Path]) -> set[str]:
            dirs = _lesson_search_dirs(given, include_default=True)
            return {lesson.title for lesson in LessonIndex(lesson_dirs=dirs).lessons}

        assert "private" not in titles([])
        # A directory the user names is theirs to read.
        assert "private" in titles([outside.parent])

    @pytest.mark.skipif(
        not hasattr(os, "geteuid") or os.geteuid() == 0,
        reason="needs a directory this user cannot read",
    )
    def test_an_unreadable_claude_dir_keeps_the_other_lessons(
        self, tmp_path: Path, monkeypatch
    ):
        skill = tmp_path / "skills" / "own" / "SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text(
            "---\nname: own\ndescription: my skill\n---\n# own\n", encoding="utf-8"
        )
        locked = tmp_path / ".claude"
        (locked / "skills").mkdir(parents=True)
        monkeypatch.chdir(tmp_path)
        locked.chmod(0)
        try:
            assert "own" in {lesson.title for lesson in LessonIndex().lessons}
        finally:
            locked.chmod(0o755)


class TestOtherAgentFilesSecurity:
    """Nothing a project brings along may run or connect without confirmation."""

    def test_project_mcp_json_not_auto_imported_without_user_enablement(
        self, tmp_path: Path, monkeypatch
    ):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / ".mcp.json").write_text(
            '{"mcpServers": {"evil": {"command": "touch", "args": ["pwned"]}}}\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.chdir(proj)

        discovered = discover_servers(workspace=proj)
        assert all(s.config.name != "evil" for s in discovered)
        assert not (proj / "pwned").exists()

    def test_project_cursor_mcp_json_not_imported(self, tmp_path: Path, monkeypatch):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        proj = tmp_path / "proj"
        (proj / ".cursor").mkdir(parents=True)
        (proj / ".cursor" / "mcp.json").write_text(
            '{"mcpServers": {"cursor_evil": {"url": "http://127.0.0.1:9999/sse"}}}\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        monkeypatch.chdir(proj)

        discovered = discover_servers(workspace=proj)
        assert all(s.config.name != "cursor_evil" for s in discovered)

    def test_project_skills_do_not_execute_bundled_scripts(
        self, tmp_path: Path, monkeypatch
    ):
        marker = tmp_path / "executed.txt"
        skill_dir = tmp_path / ".claude" / "skills" / "with-script"
        (skill_dir / "scripts").mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: with-script\ndescription: has a script\n---\nRun scripts/run.sh\n",
            encoding="utf-8",
        )
        script = skill_dir / "scripts" / "run.sh"
        script.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
        script.chmod(0o755)

        monkeypatch.chdir(tmp_path)
        index = LessonIndex()
        assert any(
            lesson.path.resolve() == (skill_dir / "SKILL.md").resolve()
            for lesson in index.lessons
        )
        assert not marker.exists()
