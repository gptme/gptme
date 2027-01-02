"""Tests for lesson parser."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.lessons.parser import (
    Lesson,
    LessonMetadata,
    _extract_description,
    _extract_title,
    _glob_to_keywords,
    _translate_cursor_metadata,
    has_frontmatter_fence,
    parse_lesson,
)


class TestExtractTitle:
    """Tests for _extract_title function."""

    def test_extract_title_with_h1(self):
        """Test extracting title from H1 heading."""
        content = "# My Lesson Title\n\nContent here"
        assert _extract_title(content) == "My Lesson Title"

    def test_extract_title_with_extra_spaces(self):
        """Test extracting title with extra whitespace."""
        content = "#   My Lesson Title   \n\nContent"
        assert _extract_title(content) == "My Lesson Title"

    def test_extract_title_multiple_headings(self):
        """Test extracting title when multiple headings present."""
        content = "# First Title\n\n## Second Heading\n\n# Third Title"
        # Should return first H1
        assert _extract_title(content) == "First Title"

    def test_extract_title_no_h1(self):
        """Test extracting title when no H1 present."""
        content = "## Only H2\n\nContent here"
        assert _extract_title(content) == "Untitled"

    def test_extract_title_empty_content(self):
        """Test extracting title from empty content."""
        assert _extract_title("") == "Untitled"

    def test_extract_title_h1_in_middle(self):
        """Test extracting title when H1 is not at start."""
        content = "Some text\n\n# My Title\n\nMore text"
        assert _extract_title(content) == "My Title"


class TestExtractDescription:
    """Tests for _extract_description function."""

    def test_extract_description_simple(self):
        """Test extracting simple description."""
        content = "# Title\n\nThis is the description.\n\nMore content"
        assert _extract_description(content) == "This is the description."

    def test_extract_description_with_multiple_paragraphs(self):
        """Test that only first paragraph is extracted."""
        content = "# Title\n\nFirst paragraph.\n\nSecond paragraph."
        assert _extract_description(content) == "First paragraph."

    def test_extract_description_skip_empty_lines(self):
        """Test that empty lines after title are skipped."""
        content = "# Title\n\n\n\nDescription here."
        assert _extract_description(content) == "Description here."

    def test_extract_description_no_title(self):
        """Test extracting description when no title present."""
        content = "Just some content without title"
        assert _extract_description(content) == ""

    def test_extract_description_only_title(self):
        """Test extracting description when only title present."""
        content = "# Title\n\n"
        assert _extract_description(content) == ""

    def test_extract_description_skip_h2(self):
        """Test that H2 headings are not returned as description."""
        content = "# Title\n\n## Subtitle\n\nActual description."
        assert _extract_description(content) == "Actual description."

    def test_extract_description_empty_content(self):
        """Test extracting description from empty content."""
        assert _extract_description("") == ""


class TestParseLesson:
    """Tests for parse_lesson function."""

    def test_parse_lesson_file_not_found(self):
        """Test parsing non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError) as exc_info:
            parse_lesson(Path("/nonexistent/lesson.md"))
        assert "Lesson file not found" in str(exc_info.value)

    def test_parse_lesson_without_frontmatter(self):
        """Test parsing lesson without YAML frontmatter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test-lesson.md"

            content = """# Test Lesson

This is a test description.

## Content

Some lesson content here.
"""
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.title == "Test Lesson"
            assert lesson.description == "This is a test description."
            assert lesson.category == "tools"
            assert lesson.metadata.keywords == []
            assert lesson.path == lesson_file
            assert "# Test Lesson" in lesson.body

    def test_parse_lesson_with_frontmatter(self):
        """Test parsing lesson with YAML frontmatter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "patterns"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test-lesson.md"

            content = """---
match:
  keywords: [test, sample, example]
---

# Test Lesson

This is a test description.

Lesson content.
"""
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.title == "Test Lesson"
            assert lesson.description == "This is a test description."
            assert lesson.category == "patterns"
            assert lesson.metadata.keywords == ["test", "sample", "example"]
            assert lesson.path == lesson_file
            assert "---" not in lesson.body  # Frontmatter stripped
            assert "# Test Lesson" in lesson.body

    def test_parse_lesson_with_explicit_id(self):
        """Test parsing optional stable lesson id from frontmatter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "workflow"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "git-workflow.md"

            content = """---
id: workflow.git-workflow
match:
  keywords: [git, workflow]
---

# Git Workflow

Description.
"""
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.metadata.id == "workflow.git-workflow"
            assert lesson.metadata.keywords == ["git", "workflow"]

    def test_parse_lesson_frontmatter_without_match(self):
        """Test parsing lesson with frontmatter but no match section."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test-lesson.md"

            content = """---
other_field: value
---

# Test Lesson

Description.
"""
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.title == "Test Lesson"
            assert lesson.metadata.keywords == []

    def test_parse_lesson_empty_frontmatter(self):
        """Test parsing lesson with empty frontmatter."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test-lesson.md"

            content = """---
---

# Test Lesson

Description.
"""
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.title == "Test Lesson"
            assert lesson.metadata.keywords == []

    def test_parse_lesson_invalid_yaml(self):
        """Test parsing lesson with invalid YAML raises ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test-lesson.md"

            content = """---
invalid: yaml: syntax:
---

# Test Lesson
"""
            lesson_file.write_text(content)

            with pytest.raises(
                ValueError, match="Invalid YAML frontmatter"
            ) as exc_info:
                parse_lesson(lesson_file)
            assert "Invalid YAML frontmatter" in str(exc_info.value)

    def test_parse_lesson_without_yaml_module(self):
        """Test parsing with frontmatter when PyYAML not available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test-lesson.md"

            content = """---
match:
  keywords: [test]
---

# Test Lesson
"""
            lesson_file.write_text(content)

            with patch("gptme.lessons.parser.HAS_YAML", False):
                with pytest.raises(ImportError) as exc_info:
                    parse_lesson(lesson_file)
                assert "PyYAML is required" in str(exc_info.value)

    def test_parse_lesson_minimal_content(self):
        """Test parsing lesson with minimal content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "minimal.md"

            content = "Some content"
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.title == "Untitled"
            assert lesson.description == ""
            assert lesson.category == "tools"

    def test_parse_lesson_category_from_parent(self):
        """Test that category is extracted from parent directory name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "custom-category"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test.md"

            content = "# Test\n\nDescription"
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.category == "custom-category"

    def test_parse_lesson_complex_frontmatter(self):
        """Test parsing lesson with complex frontmatter structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test.md"

            content = """---
match:
  keywords:
    - keyword1
    - keyword2
    - keyword3
other_section:
  field: value
---

# Complex Lesson

Description here.
"""
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            assert lesson.title == "Complex Lesson"
            assert len(lesson.metadata.keywords) == 3
            assert "keyword1" in lesson.metadata.keywords

    def test_parse_lesson_unicode_content(self):
        """Test parsing lesson with Unicode characters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "unicode.md"

            content = """# 测试课程 (Test Lesson)

Description with émojis 🚀 and spëcial çhars.

Content with unicode: café, naïve, Zürich.
"""
            lesson_file.write_text(content, encoding="utf-8")

            lesson = parse_lesson(lesson_file)

            assert "测试课程" in lesson.title
            assert "émojis" in lesson.description
            assert "Zürich" in lesson.body

    def test_parse_lesson_malformed_frontmatter_delimiter(self):
        """Test parsing with incomplete frontmatter delimiters."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test.md"

            # Only one delimiter, should treat as regular content
            content = """---

# Test Lesson

Description.
"""
            lesson_file.write_text(content)

            lesson = parse_lesson(lesson_file)

            # Should parse as content without frontmatter
            assert lesson.title == "Test Lesson"
            assert lesson.metadata.keywords == []


class TestToolsFieldValidation:
    """Tests for tools field validation in lesson frontmatter."""

    def test_tools_as_list(self):
        """Test that tools as a list works correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test.md"

            content = """---
match:
  keywords:
    - test
  tools:
    - shell
    - python
---

# Test Lesson

Description.
"""
            lesson_file.write_text(content)
            lesson = parse_lesson(lesson_file)

            assert lesson.metadata.tools == ["shell", "python"]

    def test_tools_as_string_converted_to_list(self):
        """Test that tools as a bare string is converted to a single-element list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test.md"

            content = """---
match:
  keywords:
    - test
  tools: shell
---

# Test Lesson

Description.
"""
            lesson_file.write_text(content)
            lesson = parse_lesson(lesson_file)

            # Should be ["shell"], not ['s', 'h', 'e', 'l', 'l']
            assert lesson.metadata.tools == ["shell"]

    def test_tools_as_none_becomes_empty_list(self):
        """Test that tools: null or missing becomes empty list."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test.md"

            content = """---
match:
  keywords:
    - test
  tools:
---

# Test Lesson

Description.
"""
            lesson_file.write_text(content)
            lesson = parse_lesson(lesson_file)

            assert lesson.metadata.tools == []

    def test_tools_filters_non_string_elements(self):
        """Test that non-string elements in tools list are filtered out."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir) / "tools"
            lesson_dir.mkdir()
            lesson_file = lesson_dir / "test.md"

            content = """---
match:
  keywords:
    - test
  tools:
    - shell
    - 123
    - true
    - python
---

# Test Lesson

Description.
"""
            lesson_file.write_text(content)
            lesson = parse_lesson(lesson_file)

            # Non-string elements should be filtered (YAML parses 123 as int, true as bool)
            assert lesson.metadata.tools == ["shell", "python"]


class TestNullFrontmatterFields:
    """Null/scalar match fields or non-mapping frontmatter must not drop the lesson."""

    @pytest.mark.parametrize(
        "frontmatter",
        [
            "match:\n  keywords:\n",  # null keywords
            "match:\n  keywords: [ok]\n  patterns:\n",  # null patterns
            "match:\n",  # null match block
            "match: patch\n",  # scalar match block
            "match:\n  keywords: true\n  patterns: false\n",  # bool keywords/patterns
            "name: my-skill\ndescription: d\nmatch:\n",  # skill with empty match
            "- just\n- a list\n",  # non-mapping frontmatter
        ],
    )
    def test_null_fields_do_not_crash_parser(self, tmp_path: Path, frontmatter: str):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_text(f"---\n{frontmatter}---\n# Title\n\nBody.\n")
        lesson = parse_lesson(lesson_file)
        assert lesson.title == "Title"
        assert lesson.metadata.patterns == []

    def test_null_patterns_keep_keywords(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_text(
            "---\nmatch:\n  keywords: [patch]\n  patterns:\n---\n# Title\n\nBody.\n"
        )
        lesson = parse_lesson(lesson_file)
        assert lesson.metadata.keywords == ["patch"]
        assert lesson.metadata.patterns == []


class TestFrontmatterFences:
    """Frontmatter fences are whole "---" lines; a leading UTF-8 BOM is ignored."""

    def test_triple_dash_inside_frontmatter_value(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_text(
            '---\ndescription: "separate sections with --- lines"\n'
            "match:\n  keywords: [markdown]\n---\n# Title\n\nBody\n"
        )
        lesson = parse_lesson(lesson_file)
        assert lesson.metadata.keywords == ["markdown"]
        assert lesson.metadata.description == "separate sections with --- lines"
        assert lesson.body == "# Title\n\nBody"

    def test_bom_prefixed_frontmatter(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_bytes(
            "\ufeff---\nmatch:\n  keywords: [patch]\n---\n# Title\n\nBody\n".encode()
        )
        lesson = parse_lesson(lesson_file)
        assert lesson.metadata.keywords == ["patch"]
        assert "keywords" not in lesson.body
        assert lesson.title == "Title"

    def test_crlf_frontmatter(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_bytes(
            b"---\r\nmatch:\r\n  keywords: [patch]\r\n---\r\n# Title\r\n\r\nBody\r\n"
        )
        lesson = parse_lesson(lesson_file)
        assert lesson.metadata.keywords == ["patch"]

    def test_unclosed_frontmatter_yields_no_metadata(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        content = "---\nmatch:\n  keywords: [patch]\n# Title\n"
        lesson_file.write_text(content)
        lesson = parse_lesson(lesson_file)
        assert lesson.metadata.keywords == []
        assert lesson.malformed_frontmatter
        assert lesson.body == content

    @pytest.mark.parametrize("divider", ["----", "---x"])
    def test_markdown_divider_is_not_malformed_frontmatter(
        self, tmp_path: Path, divider: str
    ):
        lesson_file = tmp_path / "lesson.md"
        content = f"{divider}\n# Title\n\nBody\n"
        lesson_file.write_text(content)
        lesson = parse_lesson(lesson_file)
        assert not lesson.malformed_frontmatter
        assert lesson.body == content


class TestLessonDataclasses:
    """Tests for Lesson and LessonMetadata dataclasses."""

    def test_lesson_metadata_default_keywords(self):
        """Test LessonMetadata with default empty keywords."""
        metadata = LessonMetadata()
        assert metadata.keywords == []
        assert isinstance(metadata.keywords, list)

    def test_lesson_metadata_with_keywords(self):
        """Test LessonMetadata with provided keywords."""
        metadata = LessonMetadata(keywords=["test", "sample"])
        assert metadata.keywords == ["test", "sample"]

    def test_lesson_dataclass_creation(self):
        """Test creating Lesson dataclass."""
        metadata = LessonMetadata(keywords=["test"])
        lesson = Lesson(
            path=Path("/test/lesson.md"),
            metadata=metadata,
            title="Test",
            description="Description",
            category="tools",
            body="Body content",
        )

        assert lesson.title == "Test"
        assert lesson.description == "Description"
        assert lesson.category == "tools"
        assert lesson.body == "Body content"
        assert lesson.metadata.keywords == ["test"]
        assert lesson.path == Path("/test/lesson.md")


class TestGlobToKeywords:
    """Tests for _glob_to_keywords function."""

    def test_python_glob(self):
        """Test converting Python glob to keywords."""
        keywords = _glob_to_keywords("**/*.py")
        assert "python" in keywords
        assert "python code" in keywords

    def test_typescript_glob(self):
        """Test converting TypeScript glob to keywords."""
        keywords = _glob_to_keywords("**/*.ts")
        assert "typescript" in keywords
        assert "typescript code" in keywords

    def test_glob_with_directory_context(self):
        """Test glob with directory names for context."""
        keywords = _glob_to_keywords("src/api/**/*.js")
        assert "javascript" in keywords
        assert "api" in keywords

    def test_react_tsx_glob(self):
        """Test converting React TSX glob to keywords."""
        keywords = _glob_to_keywords("**/*.tsx")
        assert "typescript" in keywords
        assert "react" in keywords
        assert "frontend" in keywords

    def test_shell_script_glob(self):
        """Test converting shell script glob to keywords."""
        keywords = _glob_to_keywords("scripts/**/*.sh")
        assert "shell" in keywords or "bash" in keywords

    def test_markdown_glob(self):
        """Test converting markdown glob to keywords."""
        keywords = _glob_to_keywords("docs/**/*.md")
        assert "markdown" in keywords
        assert "documentation" in keywords

    def test_no_extension_glob(self):
        """Test glob without clear extension."""
        keywords = _glob_to_keywords("src/**/*")
        # Should still extract directory context
        assert "src" in keywords or keywords == []

    def test_brace_directories_glob(self):
        """Every directory in a brace list gives a keyword."""
        assert _glob_to_keywords("{src,tests}/**") == ["src", "tests"]

    @pytest.mark.parametrize(
        ("glob", "expected"),
        [
            ("**/*.test.ts", ["test", "typescript", "typescript code"]),
            ("*.{test,spec}.{js,py}", ["test", "spec", "javascript", "python"]),
            ("**/*_test.go", ["go", "golang"]),
            ("src/main.rs", ["rust", "src"]),
            ("{Cargo.toml,**/*_test.rb}", ["toml", "ruby"]),
            ("{main.rs,{a,b}/**}", ["rust"]),
            ("{core,next.js}/**/*_test.go", ["go", "golang"]),
        ],
    )
    def test_extension_at_the_end_of_the_name(self, glob: str, expected: list[str]):
        """The file type counts wherever the `*` of the name is."""
        assert set(expected) <= set(_glob_to_keywords(glob))

    @pytest.mark.parametrize(
        "glob",
        [
            "Dockerfile",
            ".github/**",
            "v1.ts/**",
            "packages/{core,next.js}/**",
            "packages/{next.js,core}/**",
            "packages/{next.js,lib-{a,b}}/**",
            "packages/{core,next.{js,ts}}/**",
        ],
    )
    def test_no_extension_at_the_end_of_the_name(self, glob: str):
        """A folder or a name without a known extension gives no file type."""
        assert _glob_to_keywords(glob) == []


class TestTranslateCursorMetadata:
    """Tests for _translate_cursor_metadata function."""

    def test_basic_cursor_metadata(self):
        """Test translating basic Cursor metadata."""
        frontmatter = {
            "name": "Python Style",
            "description": "Enforce PEP8",
            "globs": ["**/*.py"],
        }
        metadata = _translate_cursor_metadata(frontmatter)

        assert metadata.name == "Python Style"
        assert metadata.description == "Enforce PEP8"
        assert "python" in metadata.keywords
        assert metadata.globs == ["**/*.py"]

    def test_cursor_metadata_with_priority(self):
        """Test translating Cursor metadata with priority."""
        frontmatter = {
            "name": "High Priority Rule",
            "description": "Critical rule",
            "globs": ["**/*.ts"],
            "priority": "high",
        }
        metadata = _translate_cursor_metadata(frontmatter)

        assert metadata.priority == "high"
        assert "typescript" in metadata.keywords

    def test_cursor_metadata_with_always_apply(self):
        """Test translating Cursor metadata with alwaysApply."""
        frontmatter = {
            "name": "Global Rule",
            "description": "Applies everywhere",
            "alwaysApply": True,
        }
        metadata = _translate_cursor_metadata(frontmatter)

        assert metadata.always_apply is True
        # Should add high-frequency keywords
        assert "code" in metadata.keywords or "development" in metadata.keywords

    def test_cursor_metadata_with_quoted_false_always_apply(self):
        """Quoted in YAML, "false" is a string and must not count as true."""
        metadata = _translate_cursor_metadata({"alwaysApply": "false"})
        assert metadata.always_apply is False
        assert metadata.keywords == []

    def test_cursor_metadata_with_triggers(self):
        """Test translating Cursor metadata with triggers."""
        frontmatter = {
            "name": "File Change Rule",
            "description": "Triggered on file change",
            "triggers": ["file_change", "build_error"],
        }
        metadata = _translate_cursor_metadata(frontmatter)

        assert metadata.triggers == ["file_change", "build_error"]

    def test_cursor_metadata_with_version(self):
        """Test translating Cursor metadata with version."""
        frontmatter = {
            "name": "Versioned Rule",
            "description": "Has version",
            "version": "1.0.0",
        }
        metadata = _translate_cursor_metadata(frontmatter)

        assert metadata.version == "1.0.0"

    def test_cursor_metadata_multiple_globs(self):
        """Test translating multiple globs to keywords."""
        frontmatter = {
            "name": "Multi-Language",
            "description": "Multiple file types",
            "globs": ["**/*.py", "**/*.ts", "**/*.js"],
        }
        metadata = _translate_cursor_metadata(frontmatter)

        # Should have keywords from all globs
        assert "python" in metadata.keywords
        assert "typescript" in metadata.keywords
        assert "javascript" in metadata.keywords

    def test_cursor_globs_as_string_converted_to_list(self):
        """Test that globs as a bare string is converted to a single-element list."""
        frontmatter = {
            "name": "Python Rule",
            "description": "Test",
            "globs": "**/*.py",
        }
        metadata = _translate_cursor_metadata(frontmatter)

        # Should be ["**/*.py"], not ['*', '*', '/', '*', '.', 'p', 'y']
        assert metadata.globs == ["**/*.py"]
        assert "python" in metadata.keywords

    def test_cursor_triggers_as_string_converted_to_list(self):
        """Test that triggers as a bare string is converted to a single-element list."""
        frontmatter = {
            "name": "Trigger Rule",
            "description": "Test",
            "triggers": "file_change",
        }
        metadata = _translate_cursor_metadata(frontmatter)

        # Should be ["file_change"], not ['f', 'i', 'l', 'e', '_', ...]
        assert metadata.triggers == ["file_change"]

    def test_cursor_metadata_propagates_id(self):
        """Test that explicit id field is propagated through .mdc translation."""
        frontmatter = {
            "id": "workflow.python-style",
            "name": "Python Style",
            "description": "Enforce PEP8",
            "globs": ["**/*.py"],
        }
        metadata = _translate_cursor_metadata(frontmatter)

        assert metadata.id == "workflow.python-style"

    def test_cursor_metadata_id_defaults_to_none(self):
        """Test that id defaults to None when not specified in .mdc metadata."""
        frontmatter = {
            "name": "Python Style",
            "description": "Enforce PEP8",
            "globs": ["**/*.py"],
        }
        metadata = _translate_cursor_metadata(frontmatter)

        assert metadata.id is None


class TestParseMdcLesson:
    """Tests for parsing .mdc (Cursor rules) files."""

    def test_parse_basic_mdc_file(self):
        """Test parsing a basic .mdc file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir)
            mdc_file = lesson_dir / "python-style.mdc"

            content = """---
name: Python Style
description: Enforce PEP8 compliance
globs: ["**/*.py"]
priority: high
---

# Python Style Guide

Enforce PEP8 style guidelines for all Python code.

## Rules

- Use 4 spaces for indentation
- Maximum line length of 88 characters
- Use type hints
"""
            mdc_file.write_text(content)

            lesson = parse_lesson(mdc_file)

            assert lesson.title == "Python Style Guide"
            assert lesson.metadata.name == "Python Style"
            assert lesson.metadata.description == "Enforce PEP8 compliance"
            assert "python" in lesson.metadata.keywords
            assert lesson.metadata.globs == ["**/*.py"]
            assert lesson.metadata.priority == "high"

    def test_parse_mdc_with_always_apply(self):
        """Test parsing .mdc file with alwaysApply."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir)
            mdc_file = lesson_dir / "global-rule.mdc"

            content = """---
name: Global Standards
description: Project-wide conventions
alwaysApply: true
---

# Global Standards

Apply these conventions everywhere.
"""
            mdc_file.write_text(content)

            lesson = parse_lesson(mdc_file)

            assert lesson.metadata.always_apply is True
            # Should have high-frequency keywords
            assert len(lesson.metadata.keywords) > 0

    def test_parse_mdc_with_triggers(self):
        """Test parsing .mdc file with triggers."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir)
            mdc_file = lesson_dir / "on-change.mdc"

            content = """---
name: File Change Handler
description: Rules for file changes
triggers: ["file_change", "save"]
globs: ["**/*.ts"]
---

# File Change Handler

Handle file changes appropriately.
"""
            mdc_file.write_text(content)

            lesson = parse_lesson(mdc_file)

            assert lesson.metadata.triggers == ["file_change", "save"]
            assert "typescript" in lesson.metadata.keywords

    def test_parse_mdc_with_multiple_globs(self):
        """Test parsing .mdc file with multiple glob patterns."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir)
            mdc_file = lesson_dir / "multi-lang.mdc"

            content = """---
name: Multi-Language Standards
description: Standards for multiple languages
globs:
  - "**/*.py"
  - "**/*.ts"
  - "src/api/**/*.js"
---

# Multi-Language Standards

Standards that apply across languages.
"""
            mdc_file.write_text(content)

            lesson = parse_lesson(mdc_file)

            # Should have keywords from all globs
            keywords = lesson.metadata.keywords
            assert "python" in keywords
            assert "typescript" in keywords
            assert "javascript" in keywords
            assert "api" in keywords  # From directory context

    @pytest.mark.parametrize(
        ("globs", "expected_globs", "expected_keywords"),
        [
            ("*.py,*.sql", ["*.py", "*.sql"], {"python", "sql"}),
            (
                "src/**/*.ts, web/**/*.vue",
                ["src/**/*.ts", "web/**/*.vue"],
                {"typescript", "vue"},
            ),
            (
                "**/*.{rs,toml},*.py",
                ["**/*.{rs,toml}", "*.py"],
                {"rust", "toml", "python"},
            ),
            (
                "'{*.py,*.sql}'",
                ["{*.py,*.sql}"],
                {"python", "sql"},
            ),
            (
                "**/*.{ts,{vue,sql}},*.py",
                ["**/*.{ts,{vue,sql}}", "*.py"],
                {"typescript", "vue", "sql", "python"},
            ),
        ],
    )
    def test_parse_mdc_with_comma_separated_globs(
        self, tmp_path, globs, expected_globs, expected_keywords
    ):
        """Cursor writes several globs as one unquoted, comma-separated value."""
        path = tmp_path / "rule.mdc"
        path.write_text(
            f"---\ndescription: Rule\nglobs: {globs}\nalwaysApply: false\n---\n"
            "# Rule\n\nBody\n"
        )
        metadata = parse_lesson(path).metadata
        assert metadata.globs == expected_globs
        assert expected_keywords <= set(metadata.keywords)

    def test_parse_md_with_globs_field(self):
        """Test that .md files with globs field are treated as Cursor format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir)
            md_file = lesson_dir / "hybrid.md"

            # .md file but with Cursor-style globs field
            content = """---
name: Hybrid Format
description: MD file with Cursor fields
globs: ["**/*.py"]
---

# Hybrid Format

This should be treated as Cursor format.
"""
            md_file.write_text(content)

            lesson = parse_lesson(md_file)

            # Should be parsed as Cursor format
            assert lesson.metadata.globs == ["**/*.py"]
            assert "python" in lesson.metadata.keywords

    def test_parse_regular_md_lesson_still_works(self):
        """Test that regular .md lessons still parse correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lesson_dir = Path(tmpdir)
            md_file = lesson_dir / "regular.md"

            content = """---
match:
  keywords: [patch, editing]
status: active
---

# Regular Lesson

This is a standard gptme lesson.
"""
            md_file.write_text(content)

            lesson = parse_lesson(md_file)

            # Should parse as gptme format
            assert lesson.metadata.keywords == ["patch", "editing"]
            assert lesson.metadata.status == "active"
            assert lesson.metadata.globs == []  # Should not have globs


class TestFrontmatterFenceLines:
    """A fence line may carry a YAML comment; a non-mapping header is flagged."""

    def test_fences_with_yaml_comments(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_text(
            "--- # start\nmatch:\n  keywords: [patch]\n---   # end\n# Title\n\nBody.\n"
        )
        lesson = parse_lesson(lesson_file)
        assert lesson.metadata.keywords == ["patch"]
        assert lesson.title == "Title"
        assert not lesson.malformed_frontmatter

    def test_non_mapping_header_keeps_body_and_is_flagged(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        content = "---\n- a\n- list\n---\n# Title\n\nBody.\n"
        lesson_file.write_text(content)
        lesson = parse_lesson(lesson_file)
        assert lesson.title == "Title"
        assert lesson.malformed_frontmatter
        assert lesson.body == content

    def test_null_header_comment_does_not_replace_lesson_title(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        content = "---\n# Draft notes\nnull\n---\n# Real Lesson\n\nReal description.\n"
        lesson_file.write_text(content)

        lesson = parse_lesson(lesson_file)

        assert lesson.body == content
        assert not lesson.ambiguous_frontmatter
        assert lesson.title == "Real Lesson"
        assert lesson.description == "Real description."

    def test_closed_thematic_breaks_keep_entire_body(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        content = "---\n\n# Deploy\n\nAlways tag releases\n\n---\n\nMore"
        lesson_file.write_text(content)

        lesson = parse_lesson(lesson_file)

        assert not lesson.malformed_frontmatter
        assert not lesson.ambiguous_frontmatter
        assert lesson.body == content
        assert lesson.title == "Deploy"
        assert lesson.description == "Always tag releases"

    def test_empty_header_is_not_flagged(self, tmp_path: Path):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_text("---\n---\n# Title\n")
        assert not parse_lesson(lesson_file).malformed_frontmatter

    @pytest.mark.parametrize("header", ["null\n", "~\n", "Null\n", "# c\nnull\n"])
    def test_explicit_null_header_is_flagged(self, tmp_path: Path, header: str):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_text(f"---\n{header}---\n# Title\n")
        assert parse_lesson(lesson_file).malformed_frontmatter

    @pytest.mark.parametrize("header", ["\n", "   \n", "# just a comment\n"])
    def test_blank_or_comment_only_header_is_not_flagged(
        self, tmp_path: Path, header: str
    ):
        lesson_file = tmp_path / "lesson.md"
        lesson_file.write_text(f"---\n{header}---\n# Title\n")
        assert not parse_lesson(lesson_file).malformed_frontmatter

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            ("---\nx: 1\n", True),
            ("\ufeff--- # c\r\n", True),
            ("----\n# Title\n", False),
            ("\ufeff----\n", False),
            ("---x\n", False),
            ("# Title\n", False),
        ],
    )
    def test_has_frontmatter_fence(self, content: str, expected: bool):
        assert has_frontmatter_fence(content) is expected


@pytest.mark.parametrize("text", ["- item", "key: value", "Example: [not YAML"])
def test_heading_after_blank_opening_divider_is_body(tmp_path: Path, text: str):
    path = tmp_path / "lesson.md"
    content = f"---\n\n# Title\n{text}\n\n---\nBody\n"
    path.write_text(content)
    lesson = parse_lesson(path)
    assert lesson.title == "Title"
    assert lesson.body == content
    assert not lesson.malformed_frontmatter
    assert not lesson.ambiguous_frontmatter


@pytest.mark.parametrize("marker", ["```", "~~~~", "````"])
def test_fenced_metadata_example_after_heading_is_body(tmp_path: Path, marker: str):
    path = tmp_path / "lesson.md"
    content = (
        f"---\n\n# Deploy\n\n{marker}yaml\nstatus: active\n"
        f"match:\n  keywords: [deploy]\n{marker}\n\n---\nMore\n"
    )
    path.write_text(content)
    lesson = parse_lesson(path)
    assert lesson.title == "Deploy"
    assert lesson.body == content
    assert not lesson.malformed_frontmatter
    assert not lesson.ambiguous_frontmatter


@pytest.mark.parametrize("value", ["", "null\n", "~\n", "Null\n"])
def test_blank_comment_header_keeps_real_title(tmp_path: Path, value: str):
    path = tmp_path / "lesson.md"
    content = f"---\n\n# Draft notes\n{value}---\n# Real Lesson\n\nDescription.\n"
    path.write_text(content)
    lesson = parse_lesson(path)
    assert lesson.title == "Real Lesson"
    assert lesson.description == "Description."
    assert lesson.malformed_frontmatter is bool(value)
    assert not lesson.ambiguous_frontmatter
    assert lesson.body == (content if value else "# Real Lesson\n\nDescription.")


@pytest.mark.parametrize("scalar", ["|\n  explicit scalar", "'scalar'", '"scalar"'])
def test_explicit_block_scalar_is_not_ambiguous_prose(tmp_path: Path, scalar: str):
    path = tmp_path / "lesson.md"
    path.write_text(f"---\n{scalar}\n---\n# Title\nBody\n")
    lesson = parse_lesson(path)
    assert lesson.malformed_frontmatter
    assert not lesson.ambiguous_frontmatter


@pytest.mark.parametrize("fence", ["---", "--- # YAML metadata"])
def test_commented_yaml_fence_keeps_metadata_after_blank_comment(
    tmp_path: Path, fence: str
):
    path = tmp_path / "lesson.md"
    path.write_text(
        f"{fence}\n\n# Settings\nstatus: deprecated\n"
        "match:\n  keywords: [deploy]\n---\n# Actual Lesson\nBody\n"
    )
    lesson = parse_lesson(path)
    assert lesson.metadata.status == "deprecated"
    assert lesson.metadata.keywords == ["deploy"]
    assert lesson.title == "Actual Lesson"


@pytest.mark.parametrize(
    "metadata",
    [
        '"status": deprecated',
        "'status': deprecated",
        "  status: deprecated",
        "{status: deprecated}",
        "defaults: &d {status: deprecated}\n<<: *d",
        "defaults: &d {status: deprecated}\n<<: [*d]",
        "defaults: &d {status: deprecated}\nother: &o {<<: *d}\n<<: *o",
    ],
)
def test_yaml_mapping_syntax_preserves_declared_metadata(tmp_path: Path, metadata: str):
    path = tmp_path / "lesson.md"
    path.write_text(f"---\n\n# Settings\n{metadata}\n---\n# Actual Lesson\nBody\n")
    lesson = parse_lesson(path)
    assert lesson.metadata.status == "deprecated"
    assert lesson.title == "Actual Lesson"
    assert not lesson.malformed_frontmatter


def test_indented_unquoted_glob_after_blank_comment_keeps_metadata(tmp_path: Path):
    path = tmp_path / "lesson.mdc"
    path.write_text("---\n\n# Settings\n  globs: **/*.py\n---\n# Python Rules\nBody\n")
    lesson = parse_lesson(path)
    assert lesson.metadata.globs == ["**/*.py"]
    assert lesson.title == "Python Rules"
    assert not lesson.malformed_frontmatter


@pytest.mark.parametrize(
    ("globs", "expected"),
    [
        ("{*.py,*.sql}", ["{*.py,*.sql}"]),
        ("{src,tests}/**/*.py", ["{src,tests}/**/*.py"]),
        ("{*.py,*.sql} # python, don't skip sql", ["{*.py,*.sql}"]),
        ("**/*.py  # python", ["**/*.py"]),
        ("{src,tests}/**/user's*.py", ["{src,tests}/**/user's*.py"]),
        ('**/a"b.py', ['**/a"b.py']),
        ("{a.py,b.py}", ["{a.py,b.py}"]),
        ("{01,null,~} # as written", ["{01,null,~}"]),
        ("&p {a.py,b.py}\nother: *p", ["{a.py,b.py}"]),
        ("[&p {a.py,b.py}, *p]", ["{a.py,b.py}", "{a.py,b.py}"]),
        ('["é", {a.py,b.py}, {c, d}]', ["é", "{a.py,b.py}", "{c, d}"]),
        ("**/#*.py", ["**/#*.py"]),
        (r"{app,pages}/**/\[slug\].tsx", [r"{app,pages}/**/\[slug\].tsx"]),
        ("'{*.py,*.sql}'", ["{*.py,*.sql}"]),
        ('"{*.py,*.sql}"', ["{*.py,*.sql}"]),
        ('["{*.py,*.sql}"]', ["{*.py,*.sql}"]),
        ('["**/*.py", "**/*.ts"]', ["**/*.py", "**/*.ts"]),
    ],
)
def test_unquoted_glob_starting_with_brace_loads(
    tmp_path: Path, globs: str, expected: list[str]
):
    path = tmp_path / "lesson.mdc"
    path.write_text(f"---\ndescription: Rule\nglobs: {globs}\n---\n# Rules\nBody\n")
    lesson = parse_lesson(path)
    assert lesson.metadata.globs == expected
    assert not lesson.malformed_frontmatter


@pytest.mark.parametrize("indent", ["", "  "])
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("{*.py,*.sql}", "{*.py,*.sql}"),
        ("{a.py,b.py}", "{a.py,b.py}"),
        ("*", "*"),
        ("*Dockerfile", "*Dockerfile"),
        ("*rc # config", "*rc"),
        ("*_test", "*_test"),
        ("{src,tests}/**/*.py # rule", "{src,tests}/**/*.py"),
        ("**/*.py # rule", "**/*.py"),
        (r"{app,pages}/**/\[slug\].tsx", r"{app,pages}/**/\[slug\].tsx"),
        ("'{*.py,*.sql}'", "{*.py,*.sql}"),
    ],
)
def test_unquoted_block_list_globs_load(
    tmp_path: Path, indent: str, value: str, expected: str
):
    path = tmp_path / "lesson.mdc"
    path.write_text(
        f"---\nglobs:\n{indent}- {value}\n\n# another pattern\n"
        f'{indent}- "**/*.ts"\npriority: high\n---\n# Rules\nBody\n'
    )
    lesson = parse_lesson(path)
    assert lesson.metadata.globs == [expected, "**/*.ts"]
    assert "typescript" in lesson.metadata.keywords
    assert lesson.metadata.priority == "high"


@pytest.mark.parametrize("first", [">-\n    src/*.py", "'src/*.py\n    '"])
def test_unquoted_glob_after_multiline_item_loads(tmp_path: Path, first: str):
    path = tmp_path / "lesson.mdc"
    path.write_text(f"---\nglobs:\n  - {first}\n  - **/*.ts\n---\n# Rules\nBody\n")
    lesson = parse_lesson(path)
    assert [glob.strip() for glob in lesson.metadata.globs] == ["src/*.py", "**/*.ts"]


@pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"])
@pytest.mark.parametrize("glob", ["*.py", "*.py # note", "{a.py,b.py}"])
def test_unquoted_glob_after_unicode_line_break_loads(
    tmp_path: Path, char: str, glob: str
):
    """YAML counts these characters as line breaks."""
    path = tmp_path / "lesson.mdc"
    path.write_text(
        f'---\ndescription: "a{char}b"\nglobs: {glob}\npriority: high\n---\n# R\nB\n',
        encoding="utf-8",
    )
    lesson = parse_lesson(path)
    assert lesson.metadata.globs == [glob.removesuffix(" # note")]
    assert lesson.metadata.priority == "high"


@pytest.mark.parametrize("quote", ["'", '"'])
def test_glob_block_list_leaves_quoted_description_unchanged(
    tmp_path: Path, quote: str
):
    path = tmp_path / "lesson.mdc"
    path.write_text(
        f"---\ndescription: {quote}Example\n  globs:\n"
        f"    - {{src,tests}}/**\n  end{quote}\n"
        "globs:\n  - {*.py,*.sql}\n---\n# Rules\nBody\n"
    )
    lesson = parse_lesson(path)
    assert lesson.metadata.description == "Example globs: - {src,tests}/** end"
    assert lesson.metadata.globs == ["{*.py,*.sql}"]


@pytest.mark.parametrize("header", ["|2-", "&d |", ">2-", "&d >"])
def test_glob_block_scalar_indicators_preserve_literal_example(
    tmp_path: Path, header: str
):
    path = tmp_path / "lesson.mdc"
    path.write_text(
        f"---\ndescription: {header}\n  globs: {{src,tests}}/**\n"
        'globs: ["**/*.py"]\n---\n# Rules\nBody\n'
    )
    lesson = parse_lesson(path)
    expected = "globs: {src,tests}/**" + ("" if header.endswith("-") else "\n")
    assert lesson.metadata.description == expected
    assert lesson.metadata.globs == ["**/*.py"]


def test_glob_block_list_leaves_description_example_unchanged(tmp_path: Path):
    path = tmp_path / "lesson.mdc"
    path.write_text(
        "---\ndescription: |\n  globs:\n    - {src,tests}/**\n"
        'globs: ["**/*.py"]\n---\n# Rules\nBody\n'
    )
    lesson = parse_lesson(path)
    assert lesson.metadata.description == "globs:\n  - {src,tests}/**\n"
    assert lesson.metadata.globs == ["**/*.py"]


@pytest.mark.parametrize(
    "metadata",
    [
        "",
        "# &Dockerfile is not an anchor\n",
        'description: "use &Dockerfile"\n',
        "description: |\n  use &Dockerfile\n",
        'pattern: &Dockerfiles "**/*.py"\n',
    ],
)
@pytest.mark.parametrize("prefix", ["globs: ", "globs:\n  - ", "globs:\n- "])
def test_glob_alias_like_pattern_without_anchor_loads(
    tmp_path: Path, metadata: str, prefix: str
):
    path = tmp_path / "lesson.mdc"
    path.write_text(f"---\n{metadata}{prefix}*Dockerfile\n---\n# Rules\nBody\n")
    lesson = parse_lesson(path)
    assert lesson.metadata.globs == ["*Dockerfile"]
    assert not lesson.malformed_frontmatter


def test_glob_block_list_preserves_yaml_alias(tmp_path: Path):
    path = tmp_path / "lesson.mdc"
    path.write_text(
        '---\npattern: &python "**/*.py"\nglobs:\n'
        "  - *python # shared pattern\n  - {src,tests}/**\n---\n# Rules\nBody\n"
    )
    lesson = parse_lesson(path)
    assert lesson.metadata.globs == ["**/*.py", "{src,tests}/**"]
    assert "python" in lesson.metadata.keywords


def test_glob_scalar_preserves_yaml_alias(tmp_path: Path):
    path = tmp_path / "lesson.mdc"
    path.write_text(
        '---\npattern: &python "**/*.py"\nglobs: *python # shared pattern\n'
        "---\n# Rules\nBody\n"
    )
    lesson = parse_lesson(path)
    assert lesson.metadata.globs == ["**/*.py"]
    assert "python" in lesson.metadata.keywords
    assert not lesson.malformed_frontmatter


def test_glob_block_list_quoting_leaves_other_lists_unchanged():
    from gptme.lessons.parser import _fix_unquoted_globs

    frontmatter = (
        'pattern: &python "**/*.py"\n'
        "other:\n  - *python\n  - {key: value}\n"
        "globs: # patterns\n  - {src,tests}/**\n"
        "triggers:\n  - *python\n  - {key: value}\n"
    )
    fixed = _fix_unquoted_globs(frontmatter)
    assert fixed == frontmatter.replace("- {src,tests}/**", "- '{src,tests}/**'")


@pytest.mark.parametrize("quote", ["'", '"'])
def test_quoted_prose_after_heading_is_body(tmp_path: Path, quote: str):
    path = tmp_path / "lesson.md"
    content = (
        f"---\n\n# Motto\n{quote}Measure twice, cut once.{quote}\n\n---\n## Details\n"
    )
    path.write_text(content)
    lesson = parse_lesson(path)
    assert lesson.title == "Motto"
    assert lesson.body == content
    assert not lesson.malformed_frontmatter
    assert not lesson.ambiguous_frontmatter


@pytest.mark.parametrize(
    "metadata",
    [
        "match: [unclosed",
        "{status: deprecated, <<: 1}",
        "{<<: 1, status: deprecated}",
        "{status: deprecated, <<: [1]}",
        '"status": deprecated\n<<: 1',
        "defaults: &d {status: deprecated}\n<<: [*d, 1]",
        "{<<: {status: deprecated}, <<: 1}",
        "defaults: &d {status: deprecated}\n<<: [1, *d]",
        "defaults: &d {status: deprecated}\nother: &o {<<: [*d, 1]}\n<<: *o",
    ],
)
def test_invalid_metadata_after_blank_comment_still_raises(
    tmp_path: Path, metadata: str
):
    path = tmp_path / "lesson.md"
    path.write_text(f"---\n\n# Settings\n{metadata}\n---\n# Actual Lesson\n")
    with pytest.raises(ValueError, match="Invalid YAML frontmatter"):
        parse_lesson(path)


def test_block_scalar_after_blank_comment_still_warns(tmp_path: Path):
    path = tmp_path / "lesson.md"
    path.write_text("---\n\n# Scalar notes\n|\n  scalar\n---\n# Actual Lesson\nBody\n")
    lesson = parse_lesson(path)
    assert lesson.malformed_frontmatter
    assert not lesson.ambiguous_frontmatter
    assert lesson.title == "Actual Lesson"


def test_empty_mapping_globs_not_rewritten_to_literal_braces(tmp_path: Path):
    """Empty mapping {} in globs must not be quoted into a literal '{}' glob."""
    from gptme.lessons.parser import _fix_unquoted_globs

    scalar_rule = tmp_path / "scalar.mdc"
    scalar_rule.write_text("---\ndescription: Empty mapping\nglobs: {}\n---\nBody\n")
    lesson = parse_lesson(scalar_rule)
    assert lesson.metadata.globs == []

    list_frontmatter = "description: Empty mapping item\nglobs:\n  - {}\n"
    assert _fix_unquoted_globs(list_frontmatter) == list_frontmatter
