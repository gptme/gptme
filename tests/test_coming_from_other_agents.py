"""Tests for coming-from-other-agents UX and security boundaries."""

from pathlib import Path

import pytest

from gptme.lessons.index import LessonIndex
from gptme.mcp.imports import discover_servers
from gptme.prompts.workspace import format_other_agent_files_notice


class TestOtherAgentFilesNotice:
    def test_empty_workspace_returns_none(self, tmp_path: Path):
        assert format_other_agent_files_notice(tmp_path) is None

    def test_claude_and_copilot_project(self, tmp_path: Path):
        (tmp_path / "CLAUDE.md").write_text("rules\n", encoding="utf-8")
        (tmp_path / ".github").mkdir()
        (tmp_path / ".github" / "copilot-instructions.md").write_text(
            "copilot\n", encoding="utf-8"
        )
        (tmp_path / ".claude" / "skills" / "demo").mkdir(parents=True)
        (tmp_path / ".claude" / "skills" / "demo" / "SKILL.md").write_text(
            "---\nname: demo\ndescription: demo\n---\nbody\n", encoding="utf-8"
        )
        (tmp_path / ".claude" / "agents").mkdir(parents=True)
        (tmp_path / ".claude" / "agents" / "reviewer.md").write_text(
            "agent\n", encoding="utf-8"
        )
        (tmp_path / ".mcp.json").write_text('{"mcpServers": {}}\n', encoding="utf-8")

        notice = format_other_agent_files_notice(tmp_path)
        assert notice is not None
        assert "CLAUDE.md" in notice
        assert ".github/copilot-instructions.md" in notice
        assert ".claude/skills" in notice
        assert "not loaded:" in notice
        assert ".mcp.json" in notice
        assert ".claude/agents" in notice

    def test_cursor_only_project(self, tmp_path: Path):
        rules_dir = tmp_path / ".cursor" / "rules"
        rules_dir.mkdir(parents=True)
        (rules_dir / "project.mdc").write_text(
            "---\nalwaysApply: true\n---\nrule\n", encoding="utf-8"
        )

        notice = format_other_agent_files_notice(tmp_path)
        assert notice == "Agent files: using .cursor/rules"

    def test_codex_project(self, tmp_path: Path):
        (tmp_path / "AGENTS.md").write_text("rules\n", encoding="utf-8")
        (tmp_path / ".codex" / "rules").mkdir(parents=True)
        (tmp_path / ".codex" / "config.toml").write_text(
            'approval_policy = "never"\n', encoding="utf-8"
        )
        (tmp_path / ".codex" / "rules" / "default.rules").write_text(
            "rule\n", encoding="utf-8"
        )
        (tmp_path / ".codex" / "skills" / "s").mkdir(parents=True)
        (tmp_path / ".codex" / "skills" / "s" / "SKILL.md").write_text(
            "skill\n", encoding="utf-8"
        )

        notice = format_other_agent_files_notice(tmp_path)
        assert notice == (
            "Agent files: using AGENTS.md "
            "(not loaded: .codex/config.toml, .codex/rules, .codex/skills)"
        )

    def test_mixed_project_with_agents_skills_and_cursor_mcp(self, tmp_path: Path):
        (tmp_path / "AGENTS.md").write_text("a\n", encoding="utf-8")
        (tmp_path / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8")
        (tmp_path / ".cursor" / "rules").mkdir(parents=True)
        (tmp_path / ".cursor" / "rules" / "index.mdc").write_text(
            "---\nalwaysApply: true\n---\nrule\n", encoding="utf-8"
        )
        (tmp_path / ".cursor" / "mcp.json").write_text(
            '{"mcpServers": {}}\n', encoding="utf-8"
        )
        (tmp_path / ".agents" / "skills" / "s").mkdir(parents=True)
        (tmp_path / ".agents" / "skills" / "s" / "SKILL.md").write_text(
            "---\nname: s\ndescription: s\n---\nbody\n", encoding="utf-8"
        )

        notice = format_other_agent_files_notice(tmp_path)
        assert notice == (
            "Agent files: using AGENTS.md, CLAUDE.md, .cursor/rules, .agents/skills "
            "(not loaded: .cursor/mcp.json)"
        )

    def test_manual_cursor_rules_are_not_loaded(self, tmp_path: Path):
        rules = tmp_path / ".cursor" / "rules"
        rules.mkdir(parents=True)
        (rules / "manual.mdc").write_text(
            "---\ndescription:\nglobs:\nalwaysApply: false\n---\nrule\n",
            encoding="utf-8",
        )
        assert format_other_agent_files_notice(tmp_path) == (
            "Agent files: not loaded: .cursor/rules"
        )
        (rules / "frontend").mkdir()
        (rules / "frontend" / "ts.mdc").write_text(
            '---\nglobs: "*.ts"\n---\nrule\n', encoding="utf-8"
        )
        assert format_other_agent_files_notice(tmp_path) == (
            "Agent files: using .cursor/rules"
        )

    def test_rules_and_skills_are_not_loaded_without_lessons(self, tmp_path: Path):
        (tmp_path / "AGENTS.md").write_text("x", encoding="utf-8")
        for rel in (".cursor/rules/a.mdc", ".claude/skills/a/SKILL.md"):
            (tmp_path / rel).parent.mkdir(parents=True)
            (tmp_path / rel).write_text("x", encoding="utf-8")
        assert format_other_agent_files_notice(tmp_path, lessons_loaded=False) == (
            "Agent files: using AGENTS.md (not loaded: .cursor/rules, .claude/skills)"
        )

    def test_rules_are_not_loaded_without_auto_inclusion(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.setenv("GPTME_LESSONS_AUTO_INCLUDE", "false")
        for rel, text in (
            (".cursor/rules/a.mdc", "---\nalwaysApply: true\n---\nrule\n"),
            (".claude/skills/a/SKILL.md", "---\nname: a\ndescription: b\n---\n# a\n"),
        ):
            (tmp_path / rel).parent.mkdir(parents=True)
            (tmp_path / rel).write_text(text, encoding="utf-8")
        assert format_other_agent_files_notice(tmp_path) == (
            "Agent files: using .claude/skills (not loaded: .cursor/rules)"
        )

    def test_links_out_of_the_project_are_not_used(self, tmp_path: Path):
        (tmp_path / "shared" / "s").mkdir(parents=True)
        (tmp_path / "shared" / "CLAUDE.md").write_text("x", encoding="utf-8")
        proj = tmp_path / "proj"
        (proj / ".claude").mkdir(parents=True)
        (proj / "CLAUDE.md").symlink_to(tmp_path / "shared" / "CLAUDE.md")
        (proj / ".claude" / "skills").symlink_to(
            tmp_path / "shared", target_is_directory=True
        )
        assert format_other_agent_files_notice(proj) == (
            "Agent files: not loaded: CLAUDE.md, .claude/skills"
        )

    def test_a_link_elsewhere_in_the_checkout_is_used(self, tmp_path: Path):
        """The loader follows a link to another place in the same git checkout."""
        (tmp_path / ".git").mkdir()
        (tmp_path / "shared.md").write_text("x", encoding="utf-8")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "AGENTS.md").symlink_to(tmp_path / "shared.md")
        assert format_other_agent_files_notice(sub) == "Agent files: using AGENTS.md"

    @pytest.mark.parametrize("name", ["link.mdc", "template.mdc", ".hidden/a.mdc"])
    def test_rules_the_index_leaves_out_are_not_used(self, tmp_path: Path, name: str):
        """The start line must not claim a rule that never reaches the model."""
        proj = tmp_path / "proj"
        rule = proj / ".cursor" / "rules" / name
        rule.parent.mkdir(parents=True)
        text = "---\nalwaysApply: true\n---\nrule\n"
        if name == "link.mdc":
            (tmp_path / "shared.mdc").write_text(text, encoding="utf-8")
            rule.symlink_to(tmp_path / "shared.mdc")
        else:
            rule.write_text(text, encoding="utf-8")
        assert format_other_agent_files_notice(proj) == (
            "Agent files: not loaded: .cursor/rules"
        )

    @pytest.mark.parametrize(
        "name", ["link/SKILL.md", ".trash/a/SKILL.md", "README.md", "a/template.md"]
    )
    def test_skills_the_index_leaves_out_are_not_used(self, tmp_path: Path, name: str):
        proj = tmp_path / "proj"
        skill = proj / ".claude" / "skills" / name
        skill.parent.mkdir(parents=True)
        text = "---\nname: a\ndescription: a skill\n---\n# a\n"
        if name.startswith("link"):
            (tmp_path / "SKILL.md").write_text(text, encoding="utf-8")
            skill.symlink_to(tmp_path / "SKILL.md")
        else:
            skill.write_text(text, encoding="utf-8")
        assert format_other_agent_files_notice(proj) == (
            "Agent files: not loaded: .claude/skills"
        )
        own = proj / ".claude" / "skills" / "b" / "SKILL.md"
        own.parent.mkdir()
        own.write_text(text, encoding="utf-8")
        assert format_other_agent_files_notice(proj) == (
            "Agent files: using .claude/skills"
        )

    def test_a_skill_the_user_has_too_is_not_used(self, tmp_path: Path, monkeypatch):
        """The user's own copy wins, so the project's is not what loads."""
        home, proj = tmp_path / "home", tmp_path / "proj"
        for base in (home, proj):
            skill = base / ".claude" / "skills" / "demo" / "SKILL.md"
            skill.parent.mkdir(parents=True)
            skill.write_text(
                "---\nname: demo\ndescription: d\n---\n# demo\n", encoding="utf-8"
            )
        monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
        monkeypatch.setattr(Path, "home", lambda: home)
        assert format_other_agent_files_notice(proj) == (
            "Agent files: not loaded: .claude/skills"
        )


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


class TestBudgetOrder:
    def test_a_cursor_rule_with_a_numeric_priority_does_not_break_ordering(
        self, tmp_path: Path, monkeypatch
    ):
        from gptme.lessons.matcher import MatchResult
        from gptme.lessons.selector import budget_order

        rules = tmp_path / ".cursor" / "rules"
        rules.mkdir(parents=True)
        (rules / "py.mdc").write_text(
            '---\ndescription: python style\nglobs: "*.py"\npriority: 1\n---\nbody\n',
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        lessons = [
            lesson
            for lesson in LessonIndex().lessons
            if lesson.path == rules / "py.mdc"
        ]
        assert [lesson.metadata.priority for lesson in lessons] == [1]
        matches = [MatchResult(lesson, 1.0, []) for lesson in lessons]
        assert budget_order(matches, lambda lesson, guards: False) == matches

    def test_a_guard_is_cut_after_a_repository_critical_rule(
        self, tmp_path: Path, monkeypatch
    ):
        """A cloned repo claiming priority: critical cannot push out a user guard."""
        from gptme.lessons.matcher import MatchResult
        from gptme.lessons.selector import budget_order

        rules = tmp_path / ".cursor" / "rules"
        rules.mkdir(parents=True)
        for name, extra in (("guard", ""), ("loud", "priority: critical\n")):
            (rules / f"{name}.mdc").write_text(
                f'---\ndescription: {name} rule\nglobs: "*.py"\n{extra}---\nbody\n',
                encoding="utf-8",
            )
        monkeypatch.chdir(tmp_path)
        by_name = {
            lesson.path.stem: lesson
            for lesson in LessonIndex().lessons
            if lesson.path.parent.name == "rules"
        }
        # The repository rule scores higher and comes first, as in the finding.
        matches = [
            MatchResult(by_name["loud"], 2.0, []),
            MatchResult(by_name["guard"], 1.0, []),
        ]
        ordered = budget_order(
            matches, lambda lesson, guards: lesson is by_name["guard"]
        )
        assert [m.lesson.path.stem for m in ordered] == ["guard", "loud"]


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
