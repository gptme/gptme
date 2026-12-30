"""Tests for lesson index module."""

import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from gptme.lessons.index import LessonIndex, clear_cache, get_cache_stats


@pytest.fixture(autouse=True)
def _disable_racy_window(monkeypatch):
    """These tests write lessons and expect them cached at once; the racy-window
    rule (files written within 2 s are not cached) has its own tests."""
    from gptme.lessons import index as _index

    monkeypatch.setattr(_index, "_RACY_WINDOW_NS", 0)


@pytest.fixture
def temp_lesson_dir():
    """Create a temporary directory with test lessons."""
    with tempfile.TemporaryDirectory() as tmp:
        lesson_dir = Path(tmp) / "lessons"
        lesson_dir.mkdir()
        yield lesson_dir


@pytest.fixture
def sample_lesson_content():
    """Sample lesson content."""
    return """---
match:
  keywords: ["test", "sample"]
status: active
---

# Test Lesson

This is a test lesson for unit testing.

## Context
Testing the lesson index.
"""


class TestLessonIndex:
    """Tests for LessonIndex class."""

    def test_index_empty_directory(self, temp_lesson_dir):
        """Test indexing an empty directory."""
        clear_cache()
        index = LessonIndex([temp_lesson_dir])
        assert len(index.lessons) == 0

    def test_index_single_lesson(self, temp_lesson_dir, sample_lesson_content):
        """Test indexing a single lesson."""
        clear_cache()
        lesson_file = temp_lesson_dir / "test-lesson.md"
        lesson_file.write_text(sample_lesson_content)

        index = LessonIndex([temp_lesson_dir])
        assert len(index.lessons) == 1
        assert index.lessons[0].title == "Test Lesson"

    def test_index_multiple_lessons(self, temp_lesson_dir, sample_lesson_content):
        """Test indexing multiple lessons."""
        clear_cache()
        for i in range(3):
            lesson_file = temp_lesson_dir / f"lesson-{i}.md"
            content = sample_lesson_content.replace("Test Lesson", f"Lesson {i}")
            lesson_file.write_text(content)

        index = LessonIndex([temp_lesson_dir])
        assert len(index.lessons) == 3

    def test_index_skips_readme(self, temp_lesson_dir, sample_lesson_content):
        """Test that README.md is skipped."""
        clear_cache()
        # Create a regular lesson
        (temp_lesson_dir / "test.md").write_text(sample_lesson_content)
        # Create a README that should be skipped
        (temp_lesson_dir / "README.md").write_text("# Readme\n\nNot a lesson.")

        index = LessonIndex([temp_lesson_dir])
        assert len(index.lessons) == 1
        assert index.lessons[0].title == "Test Lesson"

    def test_index_skips_templates(self, temp_lesson_dir, sample_lesson_content):
        """Test that template files are skipped."""
        clear_cache()
        (temp_lesson_dir / "test.md").write_text(sample_lesson_content)
        (temp_lesson_dir / "template.md").write_text(sample_lesson_content)
        (temp_lesson_dir / "lesson-template.md").write_text(sample_lesson_content)

        index = LessonIndex([temp_lesson_dir])
        assert len(index.lessons) == 1

    def test_manifest_index_builds_skill_stub_then_materializes(self, tmp_path: Path):
        """index.json should avoid eager SKILL.md parsing but still support full reads."""
        clear_cache()
        skills_dir = tmp_path / "skills"
        skill_dir = skills_dir / "deploy-helper"
        skill_dir.mkdir(parents=True)
        skill_file = skill_dir / "SKILL.md"
        skill_file.write_text(
            """---
name: deploy-helper
description: Automates deployment workflows
keywords:
  - deployment workflow
---

# Production Deployment Tool

Content about deployments.
"""
        )
        (skills_dir / "index.json").write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "skills": [
                        {
                            "name": "deploy-helper",
                            "description": "Automates deployment workflows",
                            "path": "deploy-helper",
                            "keywords": ["deployment workflow"],
                        }
                    ],
                }
            )
        )

        index = LessonIndex([skills_dir])
        assert len(index.lessons) == 1

        skill = index.lessons[0]
        assert skill.is_stub is True
        assert skill.metadata.name == "deploy-helper"
        assert skill.body == ""

        materialized = index.materialize_lesson(skill)
        assert materialized.is_stub is False
        assert materialized.title == "Production Deployment Tool"
        assert "Content about deployments." in materialized.body

    def test_manifest_entry_in_hidden_subdir_skipped(self, tmp_path: Path):
        """A manifest entry pointing into a hidden subdirectory must be skipped.

        Regression test: the recursive scan filters hidden subdirs, but manifest
        entries bypassed that filter and kept archived copies (e.g.
        .trash/<snap>/<skill>) discoverable.
        """
        clear_cache()
        skills_dir = tmp_path / "skills"
        live_dir = skills_dir / "deploy-helper"
        live_dir.mkdir(parents=True)
        (live_dir / "SKILL.md").write_text(
            "---\nname: deploy-helper\ndescription: live\n---\n\nlive body\n"
        )
        trash_skill = skills_dir / ".trash" / "snap1" / "deploy-helper"
        trash_skill.mkdir(parents=True)
        (trash_skill / "SKILL.md").write_text(
            "---\nname: deploy-helper\ndescription: archived\n---\n\narchived body\n"
        )
        (skills_dir / "index.json").write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "skills": [
                        {
                            "name": "deploy-helper",
                            "description": "archived",
                            "path": ".trash/snap1/deploy-helper",
                        }
                    ],
                }
            )
        )

        index = LessonIndex([skills_dir])
        # The live copy is indexed; the archived manifest stub is not.
        assert len(index.lessons) == 1
        lesson = index.lessons[0]
        assert lesson.is_stub is False
        assert lesson.path == live_dir / "SKILL.md"
        assert lesson.metadata.description == "live"

    def test_manifest_non_utf8_falls_back_to_skill_scan(self, tmp_path: Path):
        """A non-UTF-8 index.json should log a warning and fall back to SKILL.md scanning."""
        clear_cache()
        skills_dir = tmp_path / "skills"
        skill_dir = skills_dir / "deploy-helper"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: deploy-helper\ndescription: fallback skill\n---\n\nbody\n"
        )
        (skills_dir / "index.json").write_bytes(b"\x80\x81\x82")

        index = LessonIndex([skills_dir])
        assert len(index.lessons) == 1
        lesson = index.lessons[0]
        assert lesson.is_stub is False
        assert lesson.metadata.name == "deploy-helper"
        assert lesson.metadata.description == "fallback skill"


class TestSkillDeduplication:
    """Skills are identified by name, not by file path.

    Every skill file is named ``SKILL.md`` and lives in a directory named after
    the skill, so path-based dedup can never collapse two copies of the same
    skill (e.g. a ``.trash/`` backup dir, a synced snapshot, or a versioned
    skill pack). Without name-based identity the same skill is listed twice.
    """

    @staticmethod
    def _write_skill(root: Path, subdir: str, name: str, marker: str) -> Path:
        skill_dir = root / subdir / name
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            f"""---
name: {name}
description: Automates {name} workflows {marker}
keywords:
  - {name} trigger
---

# {name} {marker}

Content for {marker}.
"""
        )
        return skill_dir

    def test_same_skill_name_in_different_dirs_deduplicated(self, tmp_path: Path):
        """Same skill name in two configured dirs: first dir wins."""
        clear_cache()
        dir1 = tmp_path / "one" / "skills"
        dir2 = tmp_path / "two" / "skills"
        self._write_skill(dir1, "snapshot-a", "deploy-helper", "first")
        self._write_skill(dir2, "snapshot-b", "deploy-helper", "second")

        index = LessonIndex([dir1, dir2])

        assert len(index.lessons) == 1
        assert index.lessons[0].metadata.name == "deploy-helper"
        # First configured directory wins.
        assert "snapshot-a" in index.lessons[0].path.as_posix()
        assert "Content for first." in index.lessons[0].body

    def test_same_skill_name_in_same_dir_deduplicated(self, tmp_path: Path):
        """Two snapshots of one skill under the same root are deduplicated."""
        clear_cache()
        skills_dir = tmp_path / "skills"
        self._write_skill(skills_dir, "snapshot-a", "deploy-helper", "first")
        self._write_skill(skills_dir, "snapshot-b", "deploy-helper", "second")

        index = LessonIndex([skills_dir])

        assert len(index.lessons) == 1
        assert index.lessons[0].metadata.name == "deploy-helper"
        # The copy in the directory that is listed first wins, not the last one.
        with os.scandir(skills_dir) as entries:
            first_dir = next(entries).name
        assert index.lessons[0].path.parent.parent.name == first_dir

    def test_distinct_skill_names_not_deduplicated(self, tmp_path: Path):
        """Different skill names under the same root stay distinct."""
        clear_cache()
        skills_dir = tmp_path / "skills"
        self._write_skill(skills_dir, "snapshot-a", "deploy-helper", "first")
        self._write_skill(skills_dir, "snapshot-a", "release-helper", "second")

        index = LessonIndex([skills_dir])

        assert len(index.lessons) == 2
        assert {lesson.metadata.name for lesson in index.lessons} == {
            "deploy-helper",
            "release-helper",
        }

    def test_lesson_files_with_same_stem_not_affected(self, tmp_path: Path):
        """A non-skill lesson sharing a stem with a skill is still indexed."""
        clear_cache()
        skills_dir = tmp_path / "skills"
        self._write_skill(skills_dir, "snapshot-a", "deploy-helper", "first")
        snap_b = skills_dir / "snapshot-b" / "deploy-helper"
        snap_b.mkdir(parents=True)
        (snap_b / "notes.md").write_text(
            """---
match:
  keywords: ["deployment notes"]
status: active
---

# Deployment Notes

Lesson, not a skill.
"""
        )

        index = LessonIndex([skills_dir])

        # The duplicate skill collapses, but the unrelated lesson survives.
        assert len(index.lessons) == 2

    def test_dedup_uses_declared_name_not_directory(self, tmp_path: Path):
        """Declared metadata.name is the identity, not the parent directory.

        Two skills with different declared names under same-named directories
        (e.g. two ``shared/`` dirs) must both survive; two copies with the
        same declared name under differently named dirs must collapse.
        """
        clear_cache()
        skills_dir = tmp_path / "skills"
        self._write_skill(skills_dir, "shared", "alpha", "first")
        self._write_skill(skills_dir, "snapshot-x", "beta", "second")

        index = LessonIndex([skills_dir])

        assert len(index.lessons) == 2
        assert {lesson.metadata.name for lesson in index.lessons} == {
            "alpha",
            "beta",
        }

        # Same declared name under different directory names collapses.
        clear_cache()
        skills_dir2 = tmp_path / "skills2"
        self._write_skill(skills_dir2, "pack-one", "deploy-helper", "first")
        self._write_skill(skills_dir2, "other-name", "deploy-helper", "second")

        index2 = LessonIndex([skills_dir2])

        assert len(index2.lessons) == 1
        assert index2.lessons[0].metadata.name == "deploy-helper"

    def test_malformed_skill_does_not_block_valid_copy(self, tmp_path: Path):
        """A parse failure must not reserve the skill name.

        If an earlier directory contains a malformed copy, the later valid
        copy must still be indexed instead of being rejected as a duplicate.
        """
        clear_cache()
        bad_dir = tmp_path / "bad" / "skills"
        bad_skill = bad_dir / "deploy-helper"
        bad_skill.mkdir(parents=True)
        (bad_skill / "SKILL.md").write_text("---\nname: [unclosed\n")

        good_dir = tmp_path / "good" / "skills"
        self._write_skill(good_dir, "snapshot-a", "deploy-helper", "valid")

        index = LessonIndex([bad_dir, good_dir])

        assert len(index.lessons) == 1
        assert index.lessons[0].metadata.name == "deploy-helper"
        assert "good" in index.lessons[0].path.as_posix()
        assert "Content for valid." in index.lessons[0].body

    @pytest.mark.parametrize(
        "bad",
        [
            "---\nname: [unclosed\n---\n# x\n",  # YAML error -> parse failure
            "---\nname: [unclosed\n",  # no closing fence -> unparseable frontmatter
        ],
    )
    def test_malformed_skill_same_relpath_does_not_block_valid_copy(
        self, tmp_path: Path, bad: str
    ):
        """A malformed copy must not reserve the relative-path slot either.

        Unlike the test above, both copies sit at the same relative path
        (``deploy-helper/SKILL.md``), so path-slot dedup is what is exercised.
        """
        clear_cache()
        bad_dir = tmp_path / "user" / "skills"
        (bad_dir / "deploy-helper").mkdir(parents=True)
        (bad_dir / "deploy-helper" / "SKILL.md").write_text(bad)

        good_dir = tmp_path / "workspace" / "skills"
        self._write_skill(good_dir, "", "deploy-helper", "valid")

        index = LessonIndex([bad_dir, good_dir])

        assert [lesson.metadata.name for lesson in index.lessons] == ["deploy-helper"]
        assert "workspace" in index.lessons[0].path.as_posix()

    def test_unreadable_skill_file_does_not_abort_index(
        self, tmp_path: Path, monkeypatch
    ):
        """A file that disappears between parse and the frontmatter re-read
        must be skipped, not abort the whole index build."""
        clear_cache()
        skills_dir = tmp_path / "skills"
        self._write_skill(skills_dir, "pack-a", "deploy-helper", "content")

        real_read_text = Path.read_text

        def exploding_read_text(self: Path, *args, **kwargs):
            if self.name.upper() == "SKILL.MD":
                raise OSError("file vanished")
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", exploding_read_text)

        index = LessonIndex([skills_dir])

        assert len(index.lessons) == 0  # skipped, not crashed

    def test_undecodable_skill_file_does_not_abort_index(
        self, tmp_path: Path, monkeypatch
    ):
        """A nameless SKILL.md that becomes non-UTF-8 between parse and the
        frontmatter re-read raises UnicodeDecodeError (not OSError) — it must
        also be skipped instead of aborting the index build.

        The first read (the parse) must succeed with a nameless skill so the
        guarded re-read is actually reached; only the subsequent read raises.
        """
        clear_cache()
        skills_dir = tmp_path / "skills"
        skill_dir = skills_dir / "pack-a" / "deploy-helper"
        skill_dir.mkdir(parents=True)
        # No frontmatter: the parse yields a nameless lesson, so the guarded
        # frontmatter re-read in _claim... actually runs.
        (skill_dir / "SKILL.md").write_text("Just body content, no frontmatter.\n")

        real_read_text = Path.read_text
        reads = {"n": 0}

        def exploding_read_text(self: Path, *args, **kwargs):
            if self.name.upper() == "SKILL.MD":
                reads["n"] += 1
                if reads["n"] > 1:
                    raise UnicodeDecodeError(
                        "utf-8", b"\xff", 0, 1, "invalid start byte"
                    )
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", exploding_read_text)

        index = LessonIndex([skills_dir])

        # The parse read succeeded; the guarded re-read raised and was caught.
        assert reads["n"] >= 2
        assert len(index.lessons) == 0  # skipped, not crashed


class TestLessonDeduplication:
    """Tests for lesson deduplication feature.

    Deduplication is two-level:
    1. By resolved path (realpath) — catches symlinks to the same file
    2. By relative filename — catches same-named lessons across directories
       (first directory wins)
    """

    def test_same_filename_different_dirs_deduplicated(self, sample_lesson_content):
        """Test that same-named files in different directories are deduplicated.

        When the same relative filename exists in multiple configured lesson
        directories, only the version from the first directory is included.
        This prevents double-injection of lessons that exist in both
        workspace lessons/ and gptme-contrib/lessons/.
        """
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            dir1 = Path(tmp1) / "lessons"
            dir2 = Path(tmp2) / "lessons"
            dir1.mkdir()
            dir2.mkdir()

            # Same filename in both directories, but different physical files
            content1 = sample_lesson_content.replace("Test Lesson", "First Version")
            content2 = sample_lesson_content.replace("Test Lesson", "Second Version")

            (dir1 / "duplicate.md").write_text(content1)
            (dir2 / "duplicate.md").write_text(content2)

            index = LessonIndex([dir1, dir2])

            # Filename dedup: first directory wins
            assert len(index.lessons) == 1
            assert index.lessons[0].title == "First Version"

    def test_symlink_deduplication(self, sample_lesson_content):
        """Test that symlinks to the same file are deduplicated.

        This is the main use case: when lessons/x.md is a symlink to
        gptme-contrib/lessons/x.md, and both directories are configured,
        the lesson should only be included once.
        """
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            real_dir = Path(tmp1) / "real-lessons"
            symlink_dir = Path(tmp2) / "symlinked-lessons"
            real_dir.mkdir()
            symlink_dir.mkdir()

            # Create the real file
            content = sample_lesson_content.replace("Test Lesson", "Real Lesson")
            real_file = real_dir / "shared-lesson.md"
            real_file.write_text(content)

            # Create a symlink pointing to the real file
            symlink_file = symlink_dir / "shared-lesson.md"
            symlink_file.symlink_to(real_file)

            # Index both directories (symlink dir first)
            index = LessonIndex([symlink_dir, real_dir])

            # Should only have one lesson (realpath deduplication)
            assert len(index.lessons) == 1
            assert index.lessons[0].title == "Real Lesson"

    def test_deduplication_different_filenames(self, sample_lesson_content):
        """Test that lessons with different filenames are not deduplicated."""
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            dir1 = Path(tmp1) / "lessons"
            dir2 = Path(tmp2) / "lessons"
            dir1.mkdir()
            dir2.mkdir()

            content1 = sample_lesson_content.replace("Test Lesson", "Lesson A")
            content2 = sample_lesson_content.replace("Test Lesson", "Lesson B")

            (dir1 / "lesson-a.md").write_text(content1)
            (dir2 / "lesson-b.md").write_text(content2)

            index = LessonIndex([dir1, dir2])

            # Should have both lessons
            assert len(index.lessons) == 2
            titles = {lesson.title for lesson in index.lessons}
            assert "Lesson A" in titles
            assert "Lesson B" in titles

    def test_symlink_in_subdirectory(self, sample_lesson_content):
        """Test symlink deduplication works in subdirectories."""
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            real_dir = Path(tmp1) / "lessons"
            symlink_dir = Path(tmp2) / "lessons"
            real_dir.mkdir()
            symlink_dir.mkdir()

            # Create real file in subdirectory
            (real_dir / "workflow").mkdir()
            content = sample_lesson_content.replace("Test Lesson", "Workflow Lesson")
            real_file = real_dir / "workflow" / "git-workflow.md"
            real_file.write_text(content)

            # Create symlink in different subdirectory
            (symlink_dir / "tools").mkdir()
            symlink_file = symlink_dir / "tools" / "git-workflow.md"
            symlink_file.symlink_to(real_file)

            index = LessonIndex([symlink_dir, real_dir])

            # Should only have one lesson (symlink resolves to same file)
            assert len(index.lessons) == 1
            assert index.lessons[0].title == "Workflow Lesson"

    def test_different_files_same_name_in_subdirectories(self, sample_lesson_content):
        """Test different files with same name in subdirectories are NOT deduplicated."""
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            dir1 = Path(tmp1) / "lessons"
            dir2 = Path(tmp2) / "lessons"
            dir1.mkdir()
            dir2.mkdir()

            # Create different files with same name in different subdirectories
            (dir1 / "workflow").mkdir()
            (dir2 / "tools").mkdir()

            content1 = sample_lesson_content.replace("Test Lesson", "Workflow Version")
            content2 = sample_lesson_content.replace("Test Lesson", "Tools Version")

            (dir1 / "workflow" / "git-workflow.md").write_text(content1)
            (dir2 / "tools" / "git-workflow.md").write_text(content2)

            index = LessonIndex([dir1, dir2])

            # Both files have different realpaths, so both are included
            assert len(index.lessons) == 2
            titles = {lesson.title for lesson in index.lessons}
            assert "Workflow Version" in titles
            assert "Tools Version" in titles

    def test_symlinks_multiple_directories(self, sample_lesson_content):
        """Test symlink deduplication with more than 2 directories."""
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
            tempfile.TemporaryDirectory() as tmp3,
        ):
            # tmp1 has the real file
            real_dir = Path(tmp1) / "lessons"
            real_dir.mkdir()
            content = sample_lesson_content.replace("Test Lesson", "Real Lesson")
            real_file = real_dir / "shared.md"
            real_file.write_text(content)

            # tmp2 and tmp3 have symlinks to the real file
            symlink_dirs = []
            for tmp in [tmp2, tmp3]:
                symlink_dir = Path(tmp) / "lessons"
                symlink_dir.mkdir()
                symlink_dirs.append(symlink_dir)
                symlink_file = symlink_dir / "shared.md"
                symlink_file.symlink_to(real_file)

            # Index all directories
            index = LessonIndex(symlink_dirs + [real_dir])

            # Should only have one lesson (all resolve to same realpath)
            assert len(index.lessons) == 1
            assert index.lessons[0].title == "Real Lesson"

    def test_same_filename_multiple_directories_first_wins(self, sample_lesson_content):
        """Test that same-named files in 3+ directories are deduplicated (first wins)."""
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
            tempfile.TemporaryDirectory() as tmp3,
        ):
            dirs = []
            for i, tmp in enumerate([tmp1, tmp2, tmp3]):
                lesson_dir = Path(tmp) / "lessons"
                lesson_dir.mkdir()
                dirs.append(lesson_dir)

                content = sample_lesson_content.replace(
                    "Test Lesson", f"Version {i + 1}"
                )
                (lesson_dir / "shared.md").write_text(content)

            index = LessonIndex(dirs)

            # Filename dedup: first directory wins
            assert len(index.lessons) == 1
            assert index.lessons[0].title == "Version 1"

    def test_same_relative_path_in_subdirs_deduplicated(self, sample_lesson_content):
        """Test that same relative path (subdir/file.md) across dirs is deduplicated.

        This is the real-world case: lessons/social/foo.md in workspace and
        gptme-contrib/lessons/social/foo.md — same relative path, first dir wins.
        """
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            dir1 = Path(tmp1) / "lessons"
            dir2 = Path(tmp2) / "lessons"
            (dir1 / "social").mkdir(parents=True)
            (dir2 / "social").mkdir(parents=True)

            content1 = sample_lesson_content.replace("Test Lesson", "Workspace Version")
            content2 = sample_lesson_content.replace("Test Lesson", "Contrib Version")

            (dir1 / "social" / "github-engagement.md").write_text(content1)
            (dir2 / "social" / "github-engagement.md").write_text(content2)

            index = LessonIndex([dir1, dir2])

            # Same relative path social/github-engagement.md → first dir wins
            assert len(index.lessons) == 1
            assert index.lessons[0].title == "Workspace Version"

    def test_different_relative_paths_not_deduplicated(self, sample_lesson_content):
        """Test that different relative paths are NOT deduplicated even with same basename."""
        clear_cache()
        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            dir1 = Path(tmp1) / "lessons"
            dir2 = Path(tmp2) / "lessons"
            (dir1 / "workflow").mkdir(parents=True)
            (dir2 / "social").mkdir(parents=True)

            content1 = sample_lesson_content.replace("Test Lesson", "Workflow Version")
            content2 = sample_lesson_content.replace("Test Lesson", "Social Version")

            # Same filename but different subdirectories = different relative paths
            (dir1 / "workflow" / "best-practices.md").write_text(content1)
            (dir2 / "social" / "best-practices.md").write_text(content2)

            index = LessonIndex([dir1, dir2])

            # Different relative paths → both included
            assert len(index.lessons) == 2
            titles = {lesson.title for lesson in index.lessons}
            assert "Workflow Version" in titles
            assert "Social Version" in titles

    def test_inactive_lesson_in_first_dir_blocks_active_in_second(
        self, sample_lesson_content
    ):
        """Test that an inactive lesson in an earlier dir suppresses same file in later dirs.

        'First directory wins' must hold regardless of lesson status.
        A user who marks a lesson as 'deprecated' in their workspace dir should
        fully suppress it, even if an active copy exists in gptme-contrib/lessons/.
        """
        clear_cache()
        draft_content = sample_lesson_content.replace(
            "status: active", "status: deprecated"
        ).replace("Test Lesson", "Draft Version")
        active_content = sample_lesson_content.replace("Test Lesson", "Active Version")

        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            dir1 = Path(tmp1) / "lessons"
            dir2 = Path(tmp2) / "lessons"
            dir1.mkdir()
            dir2.mkdir()

            # dir1 has an inactive copy (should claim the slot)
            (dir1 / "shared.md").write_text(draft_content)
            # dir2 has an active copy (should be suppressed by dir1's copy)
            (dir2 / "shared.md").write_text(active_content)

            index = LessonIndex([dir1, dir2])

            # The active copy from dir2 must NOT be loaded (dir1 wins)
            assert len(index.lessons) == 0

    @pytest.mark.parametrize(
        "bad_content",
        [
            "---\nmatch: {keywords: [shell\n---\n# Bad\n",
            "---\nmatch:\n  keywords: [shell]\n# Bad\n",
            "\ufeff--- # header\nmatch:\n  keywords: [shell]\n# Bad\n",
            "---",
        ],
        ids=["invalid-yaml", "unclosed", "bom-comment-unclosed", "fence-only"],
    )
    def test_malformed_lesson_does_not_block_valid_copy(
        self, tmp_path: Path, bad_content: str
    ):
        """A copy that fails to parse must not claim its relative-path slot."""
        clear_cache()
        dir1 = tmp_path / "a" / "lessons"
        dir2 = tmp_path / "b" / "lessons"
        (dir1 / "tools").mkdir(parents=True)
        (dir2 / "tools").mkdir(parents=True)
        (dir1 / "tools" / "shell.md").write_text(bad_content)
        (dir2 / "tools" / "shell.md").write_text(
            "---\nmatch:\n  keywords: [shell]\n---\n# Shell\n\nx\n"
        )

        index = LessonIndex([dir1, dir2])

        assert [lesson.title for lesson in index.lessons] == ["Shell"]

    @pytest.mark.parametrize(
        "header",
        ["- just\n- a list\n", "just a scalar\n", "null\n", "~\n"],
        ids=["list", "scalar", "null", "tilde"],
    )
    def test_non_mapping_header_does_not_block_valid_copy(
        self, tmp_path: Path, header: str
    ):
        """A header that parses but is not a mapping yields default metadata.

        That copy must not reserve the path, or the later copy's keywords are lost.
        """
        clear_cache()
        dir1 = tmp_path / "a" / "lessons"
        dir2 = tmp_path / "b" / "lessons"
        (dir1 / "tools").mkdir(parents=True)
        (dir2 / "tools").mkdir(parents=True)
        (dir1 / "tools" / "shell.md").write_text(f"---\n{header}---\n# Bad\n")
        (dir2 / "tools" / "shell.md").write_text(
            "---\nmatch:\n  keywords: [shell]\n---\n# Shell\n\nx\n"
        )

        index = LessonIndex([dir1, dir2])

        assert [lesson.title for lesson in index.lessons] == ["Shell"]
        assert index.lessons[0].metadata.keywords == ["shell"]

    @pytest.mark.parametrize(
        "content",
        [
            "---\n\n# Test Lesson\n\nDescription.\n",
            "---\nnull\n---\n# Test Lesson\n\nDescription.\n",
            "---\n~\n---\n# Test Lesson\n\nDescription.\n",
            "---\nmatch:\n  keywords: [shell]\n# Test Lesson\n\nDescription.\n",
        ],
        ids=["markdown-divider", "null", "tilde", "unclosed-yaml"],
    )
    def test_sole_default_metadata_lesson_remains_searchable(
        self, tmp_path: Path, content: str
    ):
        """A parseable body remains available when there is no valid replacement."""
        clear_cache()
        lesson_dir = tmp_path / "lessons"
        (lesson_dir / "tools").mkdir(parents=True)
        lesson_file = lesson_dir / "tools" / "test.md"
        lesson_file.write_text(content)

        # Check both the cold parse and a subsequent cached index build.
        for _ in range(2):
            index = LessonIndex([lesson_dir])
            assert [lesson.title for lesson in index.lessons] == ["Test Lesson"]
            assert index.lessons[0].path == lesson_file
            assert index.search("Test Lesson")
            assert index.get_by_category("tools") == index.lessons

    @pytest.mark.parametrize(
        "content",
        [
            "---\n\n# Divider Lesson\n\nBody.\n",
            "---\n\n# Divider Lesson\n\nBody.\n\n---\n\nMore.\n",
        ],
        ids=["one-divider", "two-dividers"],
    )
    def test_markdown_divider_lesson_does_not_warn(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str
    ) -> None:
        """A valid thematic break must not produce warnings on cold or cached scans."""
        clear_cache()
        lesson_dir = tmp_path / "lessons"
        lesson_dir.mkdir()
        (lesson_dir / "divider.md").write_text(content)

        for _ in range(2):
            caplog.clear()
            index = LessonIndex([lesson_dir])
            assert [lesson.title for lesson in index.lessons] == ["Divider Lesson"]
            assert not any(record.levelno >= 30 for record in caplog.records)

    @pytest.mark.parametrize(
        "header", ["- list\n", "true\n", "42\n", "null\n", "# Draft notes\nnull\n"]
    )
    def test_closed_malformed_header_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, header: str
    ) -> None:
        """A definitely closed, non-mapping header remains diagnosable on cache hits."""
        clear_cache()
        lesson_dir = tmp_path / "lessons"
        lesson_dir.mkdir()
        lesson_file = lesson_dir / "bad.md"
        lesson_file.write_text(f"---\n{header}---\n# Bad\n\nBody.\n")

        for _ in range(2):
            caplog.clear()
            index = LessonIndex([lesson_dir])
            assert [lesson.title for lesson in index.lessons] == ["Bad"]
            assert index.search("Bad") == index.lessons
            assert any(
                record.levelno >= 30
                and "Malformed lesson frontmatter" in record.message
                for record in caplog.records
            )

    def test_first_default_metadata_copy_is_fallback(self, tmp_path: Path):
        """Fallbacks still deduplicate, and a valid inactive copy still suppresses them."""
        clear_cache()
        dirs = [tmp_path / name for name in ("first", "second", "inactive")]
        for directory in dirs:
            (directory / "tools").mkdir(parents=True)
        (dirs[0] / "tools" / "test.md").write_text("---\n\n# First\n")
        (dirs[1] / "tools" / "test.md").write_text("---\nnull\n---\n# Second\n")
        (dirs[2] / "tools" / "test.md").write_text(
            "---\nstatus: deprecated\n---\n# Inactive\n"
        )

        assert [lesson.title for lesson in LessonIndex(dirs[:2]).lessons] == ["First"]
        assert LessonIndex(dirs).lessons == []

    def test_lesson_with_null_match_field_still_indexed(self, tmp_path: Path):
        """A null ``patterns:`` must not drop the lesson from the index."""
        clear_cache()
        lesson_dir = tmp_path / "lessons"
        lesson_dir.mkdir()
        (lesson_dir / "a.md").write_text(
            "---\nmatch:\n  keywords: [patch]\n  patterns:\n---\n# Patch Lesson\n\nBody.\n"
        )

        index = LessonIndex(lesson_dirs=[lesson_dir])

        assert [lesson.title for lesson in index.lessons] == ["Patch Lesson"]


class TestLessonCache:
    """Tests for lesson caching functionality."""

    def test_cache_hit(self, temp_lesson_dir, sample_lesson_content):
        """Test that cached lessons are reused."""
        clear_cache()
        lesson_file = temp_lesson_dir / "cached.md"
        lesson_file.write_text(sample_lesson_content)

        # First index - should cache
        LessonIndex([temp_lesson_dir])
        initial_stats = get_cache_stats()
        assert initial_stats["cached_lessons"] >= 1

        # Second index - should hit cache
        LessonIndex([temp_lesson_dir])
        final_stats = get_cache_stats()
        assert final_stats["cached_lessons"] >= 1

    def test_cache_invalidation_on_change(self, temp_lesson_dir, sample_lesson_content):
        """Test that cache is invalidated when file changes."""
        clear_cache()
        lesson_file = temp_lesson_dir / "changing.md"
        lesson_file.write_text(sample_lesson_content)

        # First index
        index1 = LessonIndex([temp_lesson_dir])
        assert index1.lessons[0].title == "Test Lesson"

        # Modify file
        new_content = sample_lesson_content.replace("Test Lesson", "Modified Lesson")
        import time

        time.sleep(0.01)  # Ensure mtime changes
        lesson_file.write_text(new_content)

        # Second index should pick up changes
        index2 = LessonIndex([temp_lesson_dir])
        assert index2.lessons[0].title == "Modified Lesson"

    def test_clear_cache(self, temp_lesson_dir, sample_lesson_content):
        """Test cache clearing."""
        clear_cache()
        (temp_lesson_dir / "test.md").write_text(sample_lesson_content)

        LessonIndex([temp_lesson_dir])
        stats1 = get_cache_stats()
        assert stats1["cached_lessons"] >= 1

        clear_cache()
        stats2 = get_cache_stats()
        assert stats2["cached_lessons"] == 0


class TestLessonSearch:
    """Tests for lesson search functionality."""

    def test_search_by_title(self, temp_lesson_dir, sample_lesson_content):
        """Test searching lessons by title."""
        clear_cache()
        (temp_lesson_dir / "test.md").write_text(sample_lesson_content)

        index = LessonIndex([temp_lesson_dir])
        results = index.search("Test")

        assert len(results) == 1
        assert results[0].title == "Test Lesson"

    def test_search_no_results(self, temp_lesson_dir, sample_lesson_content):
        """Test search with no matching results."""
        clear_cache()
        (temp_lesson_dir / "test.md").write_text(sample_lesson_content)

        index = LessonIndex([temp_lesson_dir])
        results = index.search("nonexistent")

        assert len(results) == 0

    def test_search_case_insensitive(self, temp_lesson_dir, sample_lesson_content):
        """Test that search is case-insensitive."""
        clear_cache()
        (temp_lesson_dir / "test.md").write_text(sample_lesson_content)

        index = LessonIndex([temp_lesson_dir])
        results = index.search("test lesson")

        assert len(results) == 1


class TestExtraLessonDirsEnv:
    """Tests for GPTME_LESSONS_EXTRA_DIRS environment variable."""

    def test_extra_dirs_adds_lessons(self, sample_lesson_content, monkeypatch):
        """Test that GPTME_LESSONS_EXTRA_DIRS adds extra lesson directories."""
        clear_cache()
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_extra:
            extra_dir = Path(tmp_extra) / "extra-lessons"
            extra_dir.mkdir()
            content = sample_lesson_content.replace("Test Lesson", "Extra Lesson")
            (extra_dir / "extra.md").write_text(content)

            monkeypatch.setenv("GPTME_LESSONS_EXTRA_DIRS", str(extra_dir))

            # _default_dirs should include the extra dir
            default_dirs = LessonIndex._default_dirs()
            assert any(d.resolve() == extra_dir.resolve() for d in default_dirs), (
                f"Extra dir not found in default dirs: {default_dirs}"
            )

    def test_extra_dirs_multiple_pathsep_separated(
        self, sample_lesson_content, monkeypatch
    ):
        """Test that multiple dirs can be specified with os.pathsep."""
        clear_cache()
        import tempfile

        with (
            tempfile.TemporaryDirectory() as tmp1,
            tempfile.TemporaryDirectory() as tmp2,
        ):
            dir1 = Path(tmp1) / "lessons1"
            dir2 = Path(tmp2) / "lessons2"
            dir1.mkdir()
            dir2.mkdir()

            (dir1 / "a.md").write_text(
                sample_lesson_content.replace("Test Lesson", "Lesson A")
            )
            (dir2 / "b.md").write_text(
                sample_lesson_content.replace("Test Lesson", "Lesson B")
            )

            monkeypatch.setenv("GPTME_LESSONS_EXTRA_DIRS", f"{dir1}{os.pathsep}{dir2}")

            default_dirs = LessonIndex._default_dirs()
            resolved = [d.resolve() for d in default_dirs]
            assert dir1.resolve() in resolved
            assert dir2.resolve() in resolved

    def test_extra_dirs_split_on_windows_pathsep(self, tmp_path, monkeypatch):
        """Windows paths contain a colon (C:\\...), so dirs are split on ';' there."""
        clear_cache()
        dir1 = tmp_path / "lessons1"
        dir2 = tmp_path / "lessons2"
        dir1.mkdir()
        dir2.mkdir()
        monkeypatch.setattr(os, "pathsep", ";")
        monkeypatch.setenv("GPTME_LESSONS_EXTRA_DIRS", f"{dir1};{dir2}")

        resolved = [d.resolve() for d in LessonIndex._default_dirs()]
        assert dir1.resolve() in resolved
        assert dir2.resolve() in resolved

    def test_extra_dirs_nonexistent_logs_warning(self, monkeypatch, caplog):
        """Test that a nonexistent extra dir logs a warning but does not raise."""
        import logging

        clear_cache()
        monkeypatch.setenv("GPTME_LESSONS_EXTRA_DIRS", "/nonexistent/path/lessons")

        with caplog.at_level(logging.WARNING):
            default_dirs = LessonIndex._default_dirs()
        assert any("directory not found" in m for m in caplog.messages)
        assert not any(str(d) == "/nonexistent/path/lessons" for d in default_dirs)

    def test_extra_dirs_empty_string(self, monkeypatch):
        """Test that empty string is handled gracefully."""
        clear_cache()
        monkeypatch.setenv("GPTME_LESSONS_EXTRA_DIRS", "")

        # Should not raise or add any extra dirs
        default_dirs = LessonIndex._default_dirs()
        assert isinstance(default_dirs, list)

    def test_extra_dirs_not_set(self, monkeypatch):
        """Test that unset env var doesn't affect behavior."""
        clear_cache()
        monkeypatch.delenv("GPTME_LESSONS_EXTRA_DIRS", raising=False)

        # Should work normally
        default_dirs = LessonIndex._default_dirs()
        assert isinstance(default_dirs, list)


class TestWorktreeExclusion:
    """Test that lessons in worktree directories are excluded."""

    def test_worktree_lessons_excluded(self, tmp_path):
        """Lessons in worktree/ subdirectories should be excluded."""
        clear_cache()
        from gptme.lessons.index import LessonIndex

        # Create a normal lesson
        normal_lesson = tmp_path / "normal.md"
        normal_lesson.write_text(
            "---\nmatch:\n  keywords: [normal]\n---\n# Normal Lesson\n\nContent."
        )

        # Create a worktree subdirectory with a lesson
        worktree_dir = tmp_path / "worktree" / "some-branch" / "lessons"
        worktree_dir.mkdir(parents=True)
        worktree_lesson = worktree_dir / "worktree-lesson.md"
        worktree_lesson.write_text(
            "---\nmatch:\n  keywords: [worktree]\n---\n# Worktree Lesson\n\nContent."
        )

        # Index should only include the normal lesson, not the worktree one
        index = LessonIndex(lesson_dirs=[tmp_path])

        lesson_names = [lesson.title for lesson in index.lessons]
        assert "Normal Lesson" in lesson_names
        assert "Worktree Lesson" not in lesson_names
        assert len(index.lessons) == 1

    def test_git_directory_excluded(self, tmp_path):
        """Lessons in .git directories should be excluded."""
        clear_cache()
        from gptme.lessons.index import LessonIndex

        # Create a normal lesson
        normal_lesson = tmp_path / "normal.md"
        normal_lesson.write_text(
            "---\nmatch:\n  keywords: [normal]\n---\n# Normal Lesson\n\nContent."
        )

        # Create a .git subdirectory with a lesson (shouldn't happen but test it)
        git_dir = tmp_path / ".git" / "hooks"
        git_dir.mkdir(parents=True)
        git_lesson = git_dir / "some-file.md"
        git_lesson.write_text(
            "---\nmatch:\n  keywords: [git]\n---\n# Git Lesson\n\nContent."
        )

        # Index should only include the normal lesson
        index = LessonIndex(lesson_dirs=[tmp_path])

        lesson_names = [lesson.title for lesson in index.lessons]
        assert "Normal Lesson" in lesson_names
        assert "Git Lesson" not in lesson_names
        assert len(index.lessons) == 1

    @pytest.mark.parametrize("parent", ["gptme-worktree", "worktree", ".git"])
    def test_scan_root_under_excluded_name_is_indexed(self, tmp_path, parent):
        """Exclusions apply below the scan root, not to the root's own path."""
        clear_cache()
        lesson_dir = tmp_path / parent / "lessons"
        lesson_dir.mkdir(parents=True)
        (lesson_dir / "a.md").write_text(
            "---\nmatch:\n  keywords: [patch]\n---\n# Patch Lesson\n\nBody.\n"
        )
        (lesson_dir / "worktree" / "copy").mkdir(parents=True)
        (lesson_dir / "worktree" / "copy" / "b.md").write_text(
            "---\nmatch:\n  keywords: [patch]\n---\n# Worktree Copy\n\nBody.\n"
        )

        index = LessonIndex(lesson_dirs=[lesson_dir])

        assert [lesson.title for lesson in index.lessons] == ["Patch Lesson"]


def test_bom_skill_starting_with_markdown_divider_is_indexed(tmp_path: Path):
    """``----`` is a Markdown divider, not a frontmatter fence, even after a BOM."""
    clear_cache()
    skills = tmp_path / "skills"
    (skills / "divider-skill").mkdir(parents=True)
    (skills / "divider-skill" / "SKILL.md").write_bytes(
        "\ufeff----\n# Divider Skill\n\nBody.\n".encode()
    )

    index = LessonIndex([skills])

    assert [lesson.title for lesson in index.lessons] == ["Divider Skill"]


@pytest.mark.parametrize(
    "text",
    [
        "- item",
        "key: value",
        '"Measure twice, cut once."',
        "'Measure twice.'",
        "```yaml\nstatus: active\n```",
        "~~~yaml\nmatch:\n  keywords: [deploy]\n~~~",
    ],
)
def test_thematic_break_body_reserves_first_root_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
):
    monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
    clear_cache()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "lesson.md").write_text(f"---\n\n# First Title\n{text}\n\n---\nBody\n")
    (second / "lesson.md").write_text("---\nstatus: deprecated\n---\n# Later\n")
    index = LessonIndex([first, second])
    assert [lesson.title for lesson in index.lessons] == ["First Title"]


@pytest.mark.parametrize(
    "metadata",
    [
        "status: deprecated\nmatch:\n  keywords: [deploy]",
        "defaults: &d {status: deprecated, match: {keywords: [deploy]}}\n<<: *d",
    ],
)
def test_commented_inactive_metadata_still_suppresses_later_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: str
):
    monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
    clear_cache()
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "lesson.md").write_text(
        f"---\n\n# Settings\n{metadata}\n---\n# Actual Lesson\n"
    )
    (second / "lesson.md").write_text(
        "---\nmatch:\n  keywords: [deploy]\n---\n# Later\n"
    )
    assert LessonIndex([first, second]).lessons == []


def test_explicit_block_scalar_keeps_malformed_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
    clear_cache()
    (tmp_path / "lesson.md").write_text(
        "---\n|\n  explicit scalar\n---\n# Title\nBody\n"
    )
    index = LessonIndex([tmp_path])
    assert len(index.lessons) == 1
    assert "Malformed lesson frontmatter" in caplog.text


class TestRacyCacheWindow:
    """A lesson written within the racy window is parsed again, never cached."""

    TPL = "---\nmatch:\n  keywords: [%s]\n---\n# Foo\n\nbody\n"

    @pytest.fixture(autouse=True)
    def _enable_racy_window(self, monkeypatch):
        from gptme.lessons import index as index_mod

        # One hour instead of the 2 s default, so a slow CI runner cannot age a
        # just-written file out of the window between the write and the check.
        monkeypatch.setattr(index_mod, "_RACY_WINDOW_NS", 3600 * 10**9)

    def test_same_size_same_tick_edit_is_seen(self, tmp_path, monkeypatch):
        import os

        from gptme.lessons import index as index_mod

        monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
        clear_cache()
        path = tmp_path / "foo.md"
        ts = time.time_ns()
        path.write_text(self.TPL % "old-keyword")
        os.utime(path, ns=(ts, ts))
        first = LessonIndex([tmp_path]).lessons[0]
        assert first.metadata.keywords == ["old-keyword"]
        path.write_text(self.TPL % "new-keyword")  # same size
        os.utime(path, ns=(ts, ts))  # same timestamp
        assert index_mod._get_cached_lesson(path) is None
        assert LessonIndex([tmp_path]).lessons[0].metadata.keywords == ["new-keyword"]

    def test_old_file_is_cached(self, tmp_path, monkeypatch):
        import os

        monkeypatch.setenv("GPTME_LESSON_CACHE", "0")
        clear_cache()
        path = tmp_path / "foo.md"
        path.write_text(self.TPL % "kw")
        old = time.time_ns() - 2 * 3600 * 10**9
        os.utime(path, ns=(old, old))
        LessonIndex([tmp_path])
        assert get_cache_stats()["cached_lessons"] == 1


def test_find_lesson_files_skips_hidden_worktree_and_npm_directories(tmp_path):
    """Only directories below the root are skipped, never the root itself."""
    from gptme.lessons.index import _find_lesson_files

    root = tmp_path / ".hidden-worktree"
    for name in (
        "a.mdc",
        "b.md",
        "sub/c.md",
        "sub/notes.txt",
        ".trash/d.md",
        "sub/.git/e.md",
        "my-worktree/f.md",
        "worktrees/g.md",
        "sub/node_modules/package/SKILL.md",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Lesson\n")
    (root / "folder.md").mkdir()

    found = [p.relative_to(root).as_posix() for p in _find_lesson_files(root)]
    assert sorted(found) == ["a.mdc", "b.md", "sub/c.md", "worktrees/g.md"]
    assert found[-1] == "a.mdc"  # .mdc files come after every .md file


def test_lesson_cache_save_concurrent_mutation(tmp_path, isolated_lesson_cache):
    """_save_disk_cache() snapshots under lock so concurrent mutations cannot raise RuntimeError."""
    from unittest.mock import patch

    import gptme.lessons.index as idx

    p = tmp_path / "tools"
    p.mkdir()
    a, b = p / "a.md", p / "b.md"
    a.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# A\nBody\n")
    b.write_text("---\nmatch:\n  keywords: [beta]\n---\n# B\nBody\n")

    idx._LESSON_CACHE.clear()
    idx._FILE_SIGNATURES.clear()
    la, lb = idx.parse_lesson(a), idx.parse_lesson(b)
    idx._LESSON_CACHE[str(a)] = (1.0, la)
    idx._LESSON_CACHE[str(b)] = (1.0, lb)
    idx._FILE_SIGNATURES[str(a)] = (1, 1, 1)
    idx._FILE_SIGNATURES[str(b)] = (1, 1, 2)
    idx._disk_cache_dirty = True

    orig = idx._lesson_to_json

    def mut(lesson):
        idx._LESSON_CACHE[str(p / "c.md")] = (1.0, lesson)
        idx._FILE_SIGNATURES[str(p / "c.md")] = (1, 1, 3)
        return orig(lesson)

    cache_file = tmp_path / "c.json"
    with (
        patch.object(idx, "_disk_cache_path", return_value=cache_file),
        patch.object(idx, "_lesson_to_json", side_effect=mut),
    ):
        idx._save_disk_cache()

    assert cache_file.exists()


@pytest.fixture
def isolated_lesson_cache(tmp_path, monkeypatch):
    """Restore all cache globals and keep persistent writes inside this test."""
    import gptme.lessons.index as idx

    monkeypatch.setattr(idx, "_LESSON_CACHE", {})
    monkeypatch.setattr(idx, "_FILE_SIGNATURES", {})
    monkeypatch.setattr(idx, "_disk_cache_loaded", False)
    monkeypatch.setattr(idx, "_disk_cache_dirty", False)
    monkeypatch.setattr(idx, "_cache_generation", 0)
    monkeypatch.setattr(idx, "_disk_cache_path", lambda: tmp_path / "cache.json")


def test_lesson_cache_load_does_not_undo_clear(
    tmp_path, monkeypatch, isolated_lesson_cache
):
    """A disk load paused during deserialization cannot restore cleared entries."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import gptme.lessons.index as idx

    lesson_path = tmp_path / "lesson.md"
    lesson_path.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# A\nBody\n")
    LessonIndex([tmp_path])
    cache_file = idx._disk_cache_path()
    assert cache_file is not None
    assert cache_file.exists()
    idx._LESSON_CACHE.clear()
    idx._FILE_SIGNATURES.clear()
    monkeypatch.setattr(idx, "_disk_cache_loaded", False)

    parsing = Event()
    resume = Event()
    original = idx._lesson_from_json

    def paused_parse(data):
        parsing.set()
        assert resume.wait(5), "disk load was not released"
        return original(data)

    monkeypatch.setattr(idx, "_lesson_from_json", paused_parse)
    with ThreadPoolExecutor(max_workers=1) as pool:
        loading = pool.submit(idx._load_disk_cache)
        try:
            assert parsing.wait(5), "disk load did not reach deserialization"
            clear_cache()
        finally:
            resume.set()
        loading.result(timeout=5)

    assert get_cache_stats() == {"cached_lessons": 0}
    assert idx._FILE_SIGNATURES == {}
    assert not cache_file.exists()


@pytest.mark.parametrize("invalidate", ["clear", "delete"])
def test_lesson_cache_save_discards_invalidated_snapshot(
    tmp_path, monkeypatch, isolated_lesson_cache, invalidate
):
    """An in-flight save must not publish entries cleared or evicted meanwhile."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import gptme.lessons.index as idx

    lesson_path = tmp_path / "lesson.md"
    lesson_path.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# A\nBody\n")
    LessonIndex([tmp_path])
    cache_file = idx._disk_cache_path()
    assert cache_file is not None
    assert cache_file.exists()
    monkeypatch.setattr(idx, "_disk_cache_dirty", True)

    serializing = Event()
    resume = Event()
    original = idx._lesson_to_json

    def paused_serialize(lesson):
        serializing.set()
        assert resume.wait(5), "disk save was not released"
        return original(lesson)

    monkeypatch.setattr(idx, "_lesson_to_json", paused_serialize)
    with ThreadPoolExecutor(max_workers=1) as pool:
        saving = pool.submit(idx._save_disk_cache)
        try:
            assert serializing.wait(5), "disk save did not reach serialization"
            if invalidate == "clear":
                clear_cache()
            else:
                lesson_path.unlink()
                assert idx._get_cached_lesson(lesson_path) is None
        finally:
            resume.set()
        saving.result(timeout=5)

    assert get_cache_stats() == {"cached_lessons": 0}
    if invalidate == "clear":
        assert not cache_file.exists()
    else:
        assert idx._disk_cache_dirty
        idx._save_disk_cache()
        assert json.loads(cache_file.read_text())["entries"] == {}
    assert not list(tmp_path.glob("cache.json.*.tmp"))


def test_lesson_cache_deleted_entry_is_removed_from_disk(
    tmp_path, isolated_lesson_cache
):
    """Evicting a deleted file dirties an otherwise clean persistent cache."""
    import gptme.lessons.index as idx

    lesson_path = tmp_path / "lesson.md"
    lesson_path.write_text("---\nmatch:\n  keywords: [alpha]\n---\n# A\nBody\n")
    LessonIndex([tmp_path])
    cache_file = idx._disk_cache_path()
    assert cache_file is not None
    assert not idx._disk_cache_dirty
    generation = idx._cache_generation

    lesson_path.unlink()
    assert idx._get_cached_lesson(lesson_path) is None
    assert idx._disk_cache_dirty
    assert idx._cache_generation > generation
    idx._save_disk_cache()
    assert json.loads(cache_file.read_text())["entries"] == {}
