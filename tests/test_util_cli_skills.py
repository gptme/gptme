"""Tests for the gptme-util skills CLI commands."""

import shlex
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main


def _create_skill(directory: Path, name: str, description: str) -> Path:
    """Create a test skill file."""
    skill_dir = directory / "skills"
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / f"{name}.md"
    skill_file.write_text(
        f"""---
name: {name}
description: {description}
---

# {name}

Skill content for {name}.
"""
    )
    return skill_file


def _create_lesson(directory: Path, name: str, category: str = "tools") -> Path:
    """Create a test lesson file."""
    lesson_dir = directory / "lessons" / category
    lesson_dir.mkdir(parents=True, exist_ok=True)
    lesson_file = lesson_dir / f"{name}.md"
    lesson_file.write_text(
        f"""---
match:
  keywords:
    - "{name} keyword"
status: active
---

# {name.replace("-", " ").title()}

## Rule
Test rule for {name}.
"""
    )
    return lesson_file


def test_skills_list_empty(tmp_path, mocker):
    """Test skills list with no skills found."""
    # Point LessonIndex to empty directory
    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "nonexistent"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "list"])
    assert result.exit_code == 0
    assert "No skills or lessons found" in result.output


def test_skills_list_with_skills(tmp_path, mocker):
    """Test skills list showing discovered skills."""
    _create_skill(tmp_path, "test-skill", "A test skill for testing")
    _create_lesson(tmp_path, "test-lesson")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills", tmp_path / "lessons"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "list"])
    assert result.exit_code == 0
    assert "test-skill" in result.output
    assert "A test skill for testing" in result.output
    assert "1 lessons available" in result.output


def test_skills_list_no_skills_shows_next_steps(tmp_path, mocker):
    """Test skills list shows actionable hints when only lessons are available."""
    _create_lesson(tmp_path, "test-lesson")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "lessons"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "list"])
    assert result.exit_code == 0
    assert "No skills found." in result.output
    assert "gptme-util skills dirs" in result.output
    assert "gptme-util skills init <path>" in result.output
    assert "gptme-util skills install <name>" in result.output
    assert "1 lessons available" in result.output


def test_skills_list_all(tmp_path, mocker):
    """Test skills list --all showing skills and lessons."""
    _create_skill(tmp_path, "my-skill", "My skill description")
    _create_lesson(tmp_path, "my-lesson", "patterns")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills", tmp_path / "lessons"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "list", "--all"])
    assert result.exit_code == 0
    assert "my-skill" in result.output
    assert "My Lesson" in result.output
    assert "[patterns]" in result.output


def test_skills_list_json(tmp_path, mocker):
    """Test skills list --json output."""
    _create_skill(tmp_path, "json-skill", "JSON test")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "list", "--json"])
    assert result.exit_code == 0

    import json

    data = json.loads(result.output)
    assert "skills" in data
    assert len(data["skills"]) == 1
    assert data["skills"][0]["name"] == "json-skill"


def test_skills_show(tmp_path, mocker):
    """Test skills show command."""
    _create_skill(tmp_path, "show-me", "Skill to show")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "show-me"])
    assert result.exit_code == 0
    assert "show-me" in result.output
    assert "Skill content" in result.output


def test_skills_show_lesson(tmp_path, mocker):
    """Test skills show for a lesson (not skill)."""
    _create_lesson(tmp_path, "findable-lesson")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "lessons"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "findable-lesson"])
    assert result.exit_code == 0
    assert "Findable Lesson" in result.output


def test_skills_show_not_found(tmp_path, mocker):
    """Test skills show for nonexistent item."""
    # Create a skill so the index isn't empty (tests the "not found" path, not "empty index")
    _create_skill(tmp_path, "other-skill", "Other")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "nope"])
    assert result.exit_code == 1
    assert "not found" in result.output
    assert "skills search" in result.output


def test_skills_show_exact_beats_substring(tmp_path, mocker):
    """An exact name wins over an earlier substring hit."""
    _create_skill(tmp_path, "git-advanced", "Advanced git")
    _create_skill(tmp_path, "git", "Plain git")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "git"])
    assert result.exit_code == 0
    assert "Plain git" in result.output
    assert "Advanced git" not in result.output


def test_skills_show_exact_lesson_stem(tmp_path, mocker):
    """An exact lesson filename wins over a skill whose name merely contains it."""
    _create_skill(tmp_path, "shell-safety-extended", "Extended")
    _create_lesson(tmp_path, "shell-safety")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills", tmp_path / "lessons"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "shell-safety"])
    assert result.exit_code == 0
    assert "# Shell Safety" in result.output
    assert "Extended" not in result.output


def test_skills_show_unique_substring(tmp_path, mocker):
    """A unique substring still resolves."""
    _create_skill(tmp_path, "python-repl", "Python REPL skill")
    _create_skill(tmp_path, "other-skill", "Other")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "repl"])
    assert result.exit_code == 0
    assert "Python REPL skill" in result.output


def test_skills_show_ambiguous_substring(tmp_path, mocker):
    """Several substring matches are listed instead of picking the first."""
    _create_skill(tmp_path, "git-advanced", "Advanced git")
    _create_skill(tmp_path, "git-basics", "Basic git")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "git"])
    assert result.exit_code == 1
    assert "Multiple" in result.output
    assert "git-advanced" in result.output
    assert "git-basics" in result.output
    assert "Skill content" not in result.output


def test_skills_show_ambiguous_exact_stem(tmp_path, mocker):
    """Two items sharing an exact stem are reported, not resolved arbitrarily."""
    _create_lesson(tmp_path, "shared-name", category="tools")
    _create_lesson(tmp_path, "shared-name", category="workflow")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "lessons"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "shared-name"])
    assert result.exit_code == 1
    assert "Multiple" in result.output
    assert "Test rule" not in result.output


def test_skills_show_not_found_quotes_hint(tmp_path, mocker):
    """The search hint is copy-pasteable for multi-word names."""
    _create_skill(tmp_path, "other-skill", "Other")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "my missing skill"])
    assert result.exit_code == 1
    assert 'skills search "my missing skill"' in result.output


def test_skills_show_not_found_hint_portable(tmp_path, mocker):
    """The hint quotes so it pastes correctly into cmd.exe and POSIX shells."""
    _create_skill(tmp_path, "other-skill", "Other")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    # bare token stays unquoted
    result = runner.invoke(main, ["skills", "show", "missing"])
    assert result.exit_code == 1
    assert "Try: gptme-util skills search missing\n" in result.output
    # double quotes group multi-word names in both cmd.exe and POSIX shells
    result = runner.invoke(main, ["skills", "show", "my missing skill"])
    assert 'Try: gptme-util skills search "my missing skill"\n' in result.output


def test_skills_show_not_found_hint_no_shell_metacharacters(tmp_path, mocker):
    """Names with shell syntax are never echoed into the pasteable hint."""
    _create_skill(tmp_path, "other-skill", "Other")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    for name in [
        "x $(touch pwned)",
        "x `id`",
        "$HOME",
        'a "b"',
        "x %PATH% & calc",
        "--help",
        "-n 5",
    ]:
        result = runner.invoke(main, ["skills", "show", "--", name])
        assert result.exit_code == 1
        assert "Try: gptme-util skills search <query>\n" in result.output


def test_skills_show_empty_index(tmp_path, mocker):
    """No indexed items is a failure, not a silent success."""
    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "nonexistent"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "show", "anything"])
    assert result.exit_code == 1


def test_skills_search(tmp_path, mocker):
    """Test skills search command."""
    _create_skill(tmp_path, "python-repl", "Python REPL skill")
    _create_lesson(tmp_path, "shell-safety")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills", tmp_path / "lessons"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "search", "python"])
    assert result.exit_code == 0
    assert "python-repl" in result.output


def test_skills_search_by_metadata_name(tmp_path, mocker):
    """Test that search finds skills by metadata.name even when it differs from title."""
    # Create a skill where metadata.name differs from the H1 title
    skill_dir = tmp_path / "skills"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "deploy.md").write_text(
        """---
name: deploy-helper
description: Automates deployment workflows
---

# Production Deployment Tool

Content about deployments.
"""
    )

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[skill_dir],
    )

    runner = CliRunner()
    # Search by metadata.name which doesn't appear in title
    result = runner.invoke(main, ["skills", "search", "deploy-helper"])
    assert result.exit_code == 0
    assert "deploy-helper" in result.output

    # Search by metadata.description
    result = runner.invoke(main, ["skills", "search", "deployment workflows"])
    assert result.exit_code == 0
    assert "deploy-helper" in result.output


def test_skills_search_no_results(tmp_path, mocker):
    """Test skills search with no matching results."""
    _create_skill(tmp_path, "unrelated", "Nothing to see")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path / "skills"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "search", "zzzznotfound"])
    assert result.exit_code == 0
    assert "No results" in result.output


def test_skills_dirs(tmp_path, mocker):
    """Test skills dirs command."""
    skill_dir = tmp_path / "skills"
    skill_dir.mkdir()
    (skill_dir / "test.md").write_text("# Test")
    # Not searched, so not counted
    package = skill_dir / "node_modules" / "package"
    package.mkdir(parents=True)
    (package / "SKILL.md").write_text("# Package")

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[skill_dir, tmp_path / "nonexistent"],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "dirs"])
    assert result.exit_code == 0
    assert "+" in result.output  # existing dir marker
    assert "-" in result.output  # missing dir marker
    assert "1 files" in result.output
    assert "not found" in result.output


def test_skills_hidden_subdirs_excluded(tmp_path, mocker):
    """Skills in hidden subdirectories (e.g. .trash/) are not indexed."""
    # Live skill under the scan root
    live_dir = tmp_path / "deploy-helper"
    live_dir.mkdir(parents=True)
    (live_dir / "SKILL.md").write_text(
        """---
name: deploy-helper
description: Automates deployment workflows
---

# Deploy Helper

Live skill content.
"""
    )

    # Also add a unique skill that lives only in .trash/ — it must be fully suppressed
    trash_dir = tmp_path / ".trash" / "snap-a" / "trash-only-skill"
    trash_dir.mkdir(parents=True)
    (trash_dir / "SKILL.md").write_text(
        """---
name: trash-only-skill
description: Should not appear
---

# Trash Only Skill

Deleted skill content.
"""
    )

    # A hidden-dir copy of the live skill should also be suppressed
    trash_live = tmp_path / ".trash" / "snap-a" / "deploy-helper"
    trash_live.mkdir(parents=True)
    (trash_live / "SKILL.md").write_text(
        """---
name: deploy-helper
description: Old deleted copy
---

# Deploy Helper

Deleted skill content.
"""
    )

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[tmp_path],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "list"])
    assert result.exit_code == 0

    # Hidden-dir-only skill is fully suppressed
    assert "trash-only-skill" not in result.output
    assert "Should not appear" not in result.output
    # Live skill is present; deleted copy description must not appear
    assert "Automates deployment workflows" in result.output
    assert "Old deleted copy" not in result.output


def test_skills_hidden_scan_root_still_indexed(tmp_path, mocker):
    """A hidden scan root (e.g. ~/.claude/skills) is itself indexed normally."""
    # The scan root directory name starts with '.' — must still be scanned
    hidden_root = tmp_path / ".claude" / "skills"
    hidden_root.mkdir(parents=True)

    skill_dir = hidden_root / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        """---
name: my-skill
description: Skill under a hidden scan root
---

# My Skill

Content.
"""
    )

    mocker.patch(
        "gptme.lessons.index.LessonIndex._default_dirs",
        return_value=[hidden_root],
    )

    runner = CliRunner()
    result = runner.invoke(main, ["skills", "list"])
    assert result.exit_code == 0
    assert "my-skill" in result.output


@pytest.mark.parametrize(
    ("directory", "found"),
    [
        (".config/gptme/skills", True),
        (".claude/skills", True),
        (".agents/skills", True),
        ("my work", False),
    ],
)
def test_skills_init_next_steps(tmp_path, monkeypatch, directory, found):
    """The printed commands run as copied, and none copies a skill gptme finds."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    target = tmp_path / directory / "demo"

    result = CliRunner().invoke(main, ["skills", "init", str(target)])

    assert result.exit_code == 0, result.output
    if found:
        assert "gptme-util skills list" in result.output
        assert "skills install" not in result.output
    else:
        line = next(x for x in result.output.splitlines() if "skills install" in x)
        command = line.split(": ", 1)[1]
        assert shlex.split(command)[-1] == str(target.resolve())


@pytest.mark.parametrize("path", ["", "  "])
def test_skills_init_refuses_a_blank_path(tmp_path, monkeypatch, path):
    """An unset variable must not turn the current directory into a skill."""
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["skills", "init", path])
    assert result.exit_code == 2
    assert "PATH must not be blank" in result.output
    assert list(tmp_path.iterdir()) == []
