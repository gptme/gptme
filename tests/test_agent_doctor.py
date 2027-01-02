"""Tests for gptme-agent doctor command."""

import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.agent.cli import main
from gptme.agent.doctor import (
    DoctorReport,
    check_core_files,
    check_directories,
    check_git,
    check_gptme_toml,
    check_lessons,
    check_python_env,
    check_submodules,
    check_tools,
    run_doctor,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Create a minimal workspace for testing."""
    return tmp_path


@pytest.fixture
def full_workspace(tmp_path: Path) -> Path:
    """Create a fully configured workspace for testing."""
    ws = tmp_path

    # Core files
    (ws / "ABOUT.md").write_text("# About\n" + "Line\n" * 15)
    (ws / "gptme.toml").write_text(
        '[agent]\nname = "TestAgent"\n\n[prompt]\nfiles = ["ABOUT.md"]\ncontext_cmd = "echo hello"\n'
    )
    (ws / "ARCHITECTURE.md").write_text("# Architecture\n" + "Line\n" * 15)
    (ws / "AGENTS.md").write_text("# Agent Instructions\n" + "Line\n" * 15)

    # Directories
    for d in ["tasks", "journal", "knowledge", "lessons", "people", "scripts"]:
        (ws / d).mkdir()

    # Python env
    (ws / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    (ws / ".venv").mkdir()
    (ws / "uv.lock").write_text("")

    # Git
    import subprocess

    subprocess.run(["git", "init"], cwd=ws, capture_output=True, check=False)
    subprocess.run(["git", "add", "."], cwd=ws, capture_output=True, check=False)
    subprocess.run(
        ["git", "commit", "-m", "init", "--allow-empty"],
        cwd=ws,
        capture_output=True,
        check=False,
        env={
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@test.com",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@test.com",
            "PATH": "/usr/bin:/bin",
        },
    )

    # Context script
    ctx_script = ws / "scripts" / "context.sh"
    ctx_script.write_text("#!/bin/bash\necho hello")
    ctx_script.chmod(0o755)

    # Run script
    run_dir = ws / "scripts" / "runs" / "autonomous"
    run_dir.mkdir(parents=True)
    run_script = run_dir / "autonomous-run.sh"
    run_script.write_text("#!/bin/bash\necho run")
    run_script.chmod(0o755)

    return ws


class TestDoctorReport:
    """Tests for DoctorReport aggregation."""

    def test_empty_report(self):
        report = DoctorReport()
        assert report.errors == 0
        assert report.warnings == 0
        assert report.passes == 0

    def test_mixed_results(self):
        report = DoctorReport()
        report.passed("a", "ok")
        report.passed("b", "ok")
        report.warn("c", "warn")
        report.fail("d", "fail")
        assert report.passes == 2
        assert report.warnings == 1
        assert report.errors == 1

    def test_add(self):
        report = DoctorReport()
        report.add("test", "pass", "message")
        assert len(report.results) == 1
        assert report.results[0].name == "test"
        assert report.results[0].emoji == "✓"


class TestCheckCoreFiles:
    """Tests for core file checks."""

    def test_missing_all(self, workspace: Path):
        report = DoctorReport()
        check_core_files(workspace, report)
        # Should fail for ABOUT.md, gptme.toml, ARCHITECTURE.md, and agent instructions
        assert report.errors == 4

    def test_empty_files(self, workspace: Path):
        (workspace / "ABOUT.md").write_text("# About\nShort")
        (workspace / "gptme.toml").write_text("[agent]\nname = 'x'\nfoo = 1\n")
        (workspace / "ARCHITECTURE.md").write_text("# Arch\nShort")
        report = DoctorReport()
        check_core_files(workspace, report)
        # ABOUT.md and ARCHITECTURE.md too short (< 10 lines), gptme.toml ok (3 lines)
        assert report.warnings == 2
        assert report.passes == 1

    def test_agents_md_present(self, workspace: Path):
        (workspace / "AGENTS.md").write_text("# Instructions")
        report = DoctorReport()
        check_core_files(workspace, report)
        assert any(
            r.status == "pass" and "AGENTS.md" in r.message for r in report.results
        )

    def test_claude_md_present(self, workspace: Path):
        (workspace / "CLAUDE.md").write_text("# Instructions")
        report = DoctorReport()
        check_core_files(workspace, report)
        assert any(
            r.status == "pass" and "CLAUDE.md" in r.message for r in report.results
        )


class TestCheckGptmeToml:
    """Tests for gptme.toml configuration checks."""

    def test_full_config(self, workspace: Path):
        (workspace / "gptme.toml").write_text(
            '[agent]\nname = "Bob"\n\n[prompt]\nfiles = []\ncontext_cmd = "echo"\n'
        )
        report = DoctorReport()
        check_gptme_toml(workspace, report)
        assert report.passes == 3
        assert report.warnings == 0

    def test_missing_sections(self, workspace: Path):
        (workspace / "gptme.toml").write_text("# empty config\n")
        report = DoctorReport()
        check_gptme_toml(workspace, report)
        assert report.warnings == 3  # name, prompt, context_cmd

    def test_legacy_flat_config(self, workspace: Path):
        # Top-level files/context_cmd is still loaded by ProjectConfig
        (workspace / "gptme.toml").write_text(
            'files = ["README.md"]\ncontext_cmd = "echo"\n\n[agent]\nname = "Bob"\n'
        )
        report = DoctorReport()
        check_gptme_toml(workspace, report)
        assert report.passes == 3
        assert report.warnings == 0

    @pytest.mark.parametrize("prompt_table", ['files = ["README.md"]\n', ""])
    def test_prompt_table_ignores_top_level_context_cmd(
        self, workspace: Path, prompt_table: str
    ):
        (workspace / "gptme.toml").write_text(
            'context_cmd = "echo ignored"\n\n[agent]\nname = "Bob"\n\n[prompt]\n'
            + prompt_table
        )
        report = DoctorReport()
        check_gptme_toml(workspace, report)
        context_result = next(r for r in report.results if r.name == "Context command")
        assert context_result.status == "warn"

    def test_no_file(self, workspace: Path):
        report = DoctorReport()
        check_gptme_toml(workspace, report)
        # Should silently skip (core_files check handles the missing file)
        assert len(report.results) == 0


class TestCheckDirectories:
    """Tests for directory structure checks."""

    def test_missing_required(self, workspace: Path):
        report = DoctorReport()
        check_directories(workspace, report)
        assert report.errors == 4  # tasks, journal, knowledge, lessons

    def test_all_present(self, workspace: Path):
        for d in ["tasks", "journal", "knowledge", "lessons"]:
            (workspace / d).mkdir()
        report = DoctorReport()
        check_directories(workspace, report)
        assert report.errors == 0

    def test_fix_creates_dirs(self, workspace: Path):
        report = DoctorReport()
        check_directories(workspace, report, fix=True)
        # Dirs should now exist, and not be reported as missing
        for d in ["tasks", "journal", "knowledge", "lessons"]:
            assert (workspace / d).is_dir()
        assert report.errors == 0
        assert sum("created it" in r.message for r in report.results) == 4

    def test_missing_dirs_fix_blocked_by_a_file(self, workspace: Path):
        (workspace / "tasks").write_text("not a directory")
        report = DoctorReport()
        check_directories(workspace, report, fix=True)
        assert report.errors == 1
        assert "could not be created" in report.results[0].message

    def test_optional_missing(self, workspace: Path):
        for d in ["tasks", "journal", "knowledge", "lessons"]:
            (workspace / d).mkdir()
        report = DoctorReport()
        check_directories(workspace, report)
        # Optional dirs (people, skills, scripts) generate warnings
        assert report.warnings >= 2


class TestCheckGit:
    """Tests for git configuration checks."""

    def test_not_a_repo(self, workspace: Path):
        report = DoctorReport()
        check_git(workspace, report)
        assert report.errors == 1

    def test_valid_repo(self, workspace: Path):
        import subprocess

        subprocess.run(["git", "init"], cwd=workspace, capture_output=True, check=False)
        report = DoctorReport()
        check_git(workspace, report)
        assert any(
            r.status == "pass" and "initialized" in r.message for r in report.results
        )


class TestCheckTools:
    """Tests for tool availability checks."""

    def test_basic_tools(self):
        report = DoctorReport()
        check_tools(report)
        # git and python3 should always be available in test env
        assert any(r.status == "pass" and "git" in r.message for r in report.results)
        assert any(
            r.status == "pass" and "python3" in r.message for r in report.results
        )


class TestCheckPythonEnv:
    """Tests for Python environment checks."""

    def test_no_pyproject(self, workspace: Path):
        report = DoctorReport()
        check_python_env(workspace, report)
        assert report.warnings == 1

    def test_with_pyproject(self, workspace: Path):
        (workspace / "pyproject.toml").write_text("[project]\nname = 'test'\n")
        report = DoctorReport()
        check_python_env(workspace, report)
        assert any(
            r.status == "pass" and "present" in r.message for r in report.results
        )


class TestCheckLessons:
    """Tests for lesson health checks."""

    def test_no_lessons_dir(self, workspace: Path):
        report = DoctorReport()
        check_lessons(workspace, report)
        assert report.warnings == 1
        assert "no lesson directories" in report.results[0].message

    def test_empty_lessons_dir(self, workspace: Path):
        (workspace / "lessons").mkdir()
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any("no .md files" in r.message for r in report.results)

    def test_valid_lessons(self, workspace: Path):
        lessons_dir = workspace / "lessons" / "tools"
        lessons_dir.mkdir(parents=True)
        (lessons_dir / "my-lesson.md").write_text(
            '---\nmatch:\n  keywords:\n    - "test keyword"\nstatus: active\n---\n# My Lesson\n\n## Rule\nDo the thing.\n'
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any(
            r.status == "pass" and "1 lessons" in r.message for r in report.results
        )

    def test_missing_frontmatter(self, workspace: Path):
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / "no-frontmatter.md").write_text(
            "# Just a heading\n\nNo frontmatter here.\n"
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any("missing YAML frontmatter" in r.message for r in report.results)

    def test_missing_keywords(self, workspace: Path):
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / "no-keywords.md").write_text(
            "---\nstatus: active\n---\n# Lesson Without Keywords\n\nNo match config.\n"
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any("no keywords" in r.message for r in report.results)

    def test_non_dict_frontmatter(self, workspace: Path):
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / "list-fm.md").write_text(
            "---\n- item1\n- item2\n---\n# List Frontmatter\n"
        )
        (lessons_dir / "scalar-fm.md").write_text(
            "---\njust a string\n---\n# Scalar Frontmatter\n"
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        parse_warns = [r for r in report.results if r.name == "Lesson parse errors"]
        assert len(parse_warns) == 1
        assert "list-fm.md" in parse_warns[0].message
        assert "scalar-fm.md" in parse_warns[0].message

    def test_non_dict_match_field(self, workspace: Path):
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / "list-match.md").write_text(
            "---\nmatch:\n  - keyword1\n  - keyword2\n---\n# List Match\n"
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any("no keywords" in r.message for r in report.results)

    def test_lesson_that_is_not_utf8(self, workspace: Path):
        """Its frontmatter was never read, so don't call it invalid."""
        lesson = "---\nmatch:\n  keywords: [tea]\n---\n# Café\n"
        lessons = workspace / "lessons" / "tools"
        lessons.mkdir(parents=True)
        (lessons / "cafe.md").write_bytes(lesson.encode("latin-1"))
        report = DoctorReport()
        check_lessons(workspace, report)
        (warning,) = [r for r in report.results if r.status == "warn"]
        assert "could not be read" in warning.message
        assert "cafe.md" in warning.message

    def test_oversized_lesson(self, workspace: Path):
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        content = '---\nmatch:\n  keywords:\n    - "test"\n---\n# Big Lesson\n'
        content += "Line\n" * 100  # 106 lines total
        (lessons_dir / "big-lesson.md").write_text(content)
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any("exceed 100 lines" in r.message for r in report.results)

    def test_skill_format_accepted(self, workspace: Path):
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / "my-skill.md").write_text(
            "---\nname: my-skill\ndescription: A useful skill\n---\n# My Skill\n\nInstructions here.\n"
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        # Should pass — skill format uses name instead of keywords
        assert any(
            r.status == "pass" and "1 lessons" in r.message for r in report.results
        )

    def test_configured_lesson_dirs(self, workspace: Path):
        """Lessons from gptme.toml [lessons] dirs are scanned."""
        custom_dir = workspace / "custom-lessons"
        custom_dir.mkdir()
        (custom_dir / "custom.md").write_text(
            '---\nmatch:\n  keywords:\n    - "custom"\n---\n# Custom\n\nCustom lesson.\n'
        )
        (workspace / "gptme.toml").write_text('[lessons]\ndirs = ["custom-lessons"]\n')
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any(
            r.status == "pass" and "1 lessons" in r.message for r in report.results
        )

    def test_all_healthy(self, workspace: Path):
        """All lessons valid produces quality pass."""
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / "good.md").write_text(
            '---\nmatch:\n  keywords:\n    - "good lesson"\nstatus: active\n---\n# Good Lesson\n\n## Rule\nBe good.\n'
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any(
            r.status == "pass" and "valid frontmatter" in r.message
            for r in report.results
        )

    def test_overlapping_dirs_no_double_count(self, workspace: Path):
        """Files in overlapping dirs (parent + child) are counted only once."""
        lessons_dir = workspace / "lessons"
        tools_dir = lessons_dir / "tools"
        tools_dir.mkdir(parents=True)
        (tools_dir / "tool-lesson.md").write_text(
            '---\nmatch:\n  keywords:\n    - "tool"\n---\n# Tool Lesson\n\nContent.\n'
        )
        # Configure tools subdir in gptme.toml — lessons/ will also be prepended by default
        (workspace / "gptme.toml").write_text('[lessons]\ndirs = ["lessons/tools"]\n')
        report = DoctorReport()
        check_lessons(workspace, report)
        # Should see exactly 1 lesson, not 2
        count_msg = next(
            (
                r.message
                for r in report.results
                if "lessons" in r.message and "dir" in r.message
            ),
            "",
        )
        assert "1 lessons" in count_msg, f"Expected 1 lesson, got: {count_msg}"

    def test_empty_frontmatter_flagged(self, workspace: Path):
        """A lesson with empty frontmatter (---\\n---) is flagged as missing match config."""
        lessons_dir = workspace / "lessons"
        lessons_dir.mkdir()
        (lessons_dir / "empty-fm.md").write_text(
            "---\n---\n# Empty Frontmatter\n\nNo config.\n"
        )
        report = DoctorReport()
        check_lessons(workspace, report)
        assert any("no keywords" in r.message for r in report.results)


class TestRunDoctor:
    """Integration tests for the full doctor run."""

    def test_empty_workspace(self, workspace: Path):
        report = run_doctor(workspace)
        assert report.errors > 0

    def test_full_workspace(self, full_workspace: Path):
        report = run_doctor(full_workspace)
        # Full workspace should have mostly passes
        assert report.passes > report.errors
        assert report.errors == 0


class TestDoctorCLI:
    """Tests for the CLI doctor command."""

    def test_doctor_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["doctor", "--help"])
        assert result.exit_code == 0
        assert "health" in result.output.lower() or "workspace" in result.output.lower()

    def test_doctor_empty_dir(self, tmp_path: Path):
        runner = CliRunner()
        result = runner.invoke(main, ["doctor", str(tmp_path)])
        assert result.exit_code == 1  # Should fail with errors
        assert "error" in result.output.lower() or "✗" in result.output

    def test_doctor_full_workspace(self, full_workspace: Path):
        runner = CliRunner()
        result = runner.invoke(main, ["doctor", str(full_workspace)])
        assert "passed" in result.output

    def test_doctor_fix_flag(self, tmp_path: Path):
        runner = CliRunner()
        runner.invoke(main, ["doctor", str(tmp_path), "--fix"])
        # Should create missing directories
        assert (tmp_path / "tasks").is_dir()
        assert (tmp_path / "journal").is_dir()

    def test_legacy_encoded_gptme_toml_is_readable(self, workspace: Path):
        """One file must not get contradictory diagnostics.

        check_gptme_toml parses gptme.toml through _read_config_text, so a
        legacy code-page file is fine there; core_files used to report it as
        unreadable in the same run.
        """
        (workspace / "gptme.toml").write_bytes(b'# caf\xe9\n[agent]\nname = "x"\n')
        report = DoctorReport()
        check_core_files(workspace, report)
        assert not any("could not be read" in r.message for r in report.results), [
            r.message for r in report.results
        ]

    def test_every_line_names_its_check(self, full_workspace: Path):
        """Messages like "configured" or "not installed" mean nothing alone."""
        result = CliRunner().invoke(main, ["doctor", str(full_workspace)])
        report = run_doctor(full_workspace)
        assert report.results
        for check in report.results:
            assert f"{check.emoji} {check.name}: {check.message}" in result.output


@pytest.mark.parametrize("reachable", [True, False])
def test_submodule_fix_reports_what_happened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reachable: bool
):
    """--fix says the submodule was initialized, or why it could not be."""
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")

    def git(cwd: Path, *args: str) -> None:
        ident = ["-c", "user.name=T", "-c", "user.email=t@example.com"]
        subprocess.run(["git", *ident, *args], cwd=cwd, check=True, capture_output=True)

    lib, origin, clone = (tmp_path / n for n in ("lib", "origin", "clone"))
    for repo in (lib, origin):
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "commit", "-q", "--allow-empty", "-m", "init")
    git(origin, "submodule", "add", "-q", str(lib), "sub")
    git(origin, "commit", "-q", "-m", "add submodule")
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    if not reachable:
        lib.rename(tmp_path / "gone")

    report = DoctorReport()
    check_submodules(clone, report, fix=True)

    (result,) = report.results
    if reachable:
        assert (result.status, result.message) == ("pass", "initialized sub")
        assert (clone / "sub" / ".git").exists()
    else:
        assert result.status == "warn"
        assert "could not initialize" in result.message
