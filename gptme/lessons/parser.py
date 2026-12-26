"""Lesson parser with YAML frontmatter support."""

import re
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml

    from ..util.frontmatter_yaml import FrontmatterLoader as _YamlSafeLoader

    HAS_YAML = True
except ImportError:
    HAS_YAML = False


@dataclass
class LessonMetadata:
    """Metadata from lesson frontmatter.

    Supports:
    - Lessons: keywords, tools, status
    - Skills (Anthropic format): name, description
    - Cursor rules (.mdc): globs, priority, triggers, alwaysApply
    """

    # Anthropic skill format fields
    name: str | None = None
    description: str | None = None

    # Skill dependency declarations (agentskills.io trajectory)
    # Lists other skills/tools this skill requires to function correctly.
    # Used for: auto-installation, dependency graphs, circular detection.
    depends: list[str] = field(default_factory=list)

    # Stable lesson identifier (optional)
    id: str | None = None

    # Lesson format fields
    keywords: list[str] = field(default_factory=list)
    patterns: list[str] = field(default_factory=list)
    """Regex patterns for advanced matching (full regex, no escaping needed)"""
    tools: list[str] = field(default_factory=list)
    status: str = "active"  # active, automated, deprecated, or archived

    # Future extensions:
    # globs: list[str] = field(default_factory=list)
    # semantic: list[str] = field(default_factory=list)

    # Cursor .mdc format fields (Issue #686 Phase 5)
    globs: list[str] = field(default_factory=list)
    """File path patterns for Cursor rules (e.g., '**/*.py')"""

    priority: str | None = None
    """Priority level: high, medium, low"""

    triggers: list[str] = field(default_factory=list)
    """Action triggers for Cursor rules (e.g., file_change)"""

    always_apply: bool = False
    """Whether rule should always be applied (Cursor format)"""

    version: str | None = None
    """Version tracking for rules"""


@dataclass
class Lesson:
    """Parsed lesson with metadata and content."""

    path: Path
    metadata: LessonMetadata
    title: str
    description: str
    category: str
    body: str
    is_stub: bool = False
    # A frontmatter block is unclosed or is not a mapping (e.g. a YAML list):
    # the body is kept, but the metadata is defaults, not what the file meant.
    malformed_frontmatter: bool = False
    # An unclosed fence or string-valued block is ambiguous with Markdown prose.
    ambiguous_frontmatter: bool = False


def _extract_title(content: str) -> str:
    """Extract title from first H1 heading."""
    match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    return match.group(1).strip() if match else "Untitled"


def _extract_description(content: str) -> str:
    """Extract description from first paragraph after title."""
    lines = content.split("\n")

    # Skip to first heading
    in_content = False
    for _, line in enumerate(lines):
        if line.startswith("# "):
            in_content = True
            continue

        if in_content and line.strip() and not line.startswith("#"):
            # Found first non-empty, non-heading line
            return line.strip()

    return ""


def _glob_to_keywords(glob_pattern: str) -> list[str]:
    """Convert a file glob pattern to likely keywords.

    Args:
        glob_pattern: File pattern like '**/*.py' or 'src/api/**/*.ts'

    Returns:
        List of inferred keywords

    Examples:
        '**/*.py' -> ['python', 'python code']
        '**/*.ts' -> ['typescript', 'typescript code']
        'src/api/**/*.js' -> ['javascript', 'api', 'backend']
    """
    keywords = []

    # Extension mapping
    ext_map = {
        ".py": ["python", "python code"],
        ".ts": ["typescript", "typescript code"],
        ".tsx": ["typescript", "react", "frontend"],
        ".js": ["javascript", "javascript code"],
        ".jsx": ["javascript", "react", "frontend"],
        ".java": ["java", "java code"],
        ".cpp": ["cpp", "c++", "c++ code"],
        ".c": ["c", "c code"],
        ".rs": ["rust", "rust code"],
        ".go": ["go", "golang", "go code"],
        ".rb": ["ruby", "ruby code"],
        ".php": ["php", "php code"],
        ".swift": ["swift", "swift code"],
        ".kt": ["kotlin", "kotlin code"],
        ".cs": ["csharp", "c#", "c# code"],
        ".sql": ["sql", "database"],
        ".md": ["markdown", "documentation"],
        ".yaml": ["yaml", "configuration"],
        ".yml": ["yaml", "configuration"],
        ".json": ["json", "configuration"],
        ".toml": ["toml", "configuration"],
        ".xml": ["xml", "configuration"],
        ".html": ["html", "frontend", "web"],
        ".css": ["css", "frontend", "styling"],
        ".scss": ["scss", "css", "styling"],
        ".vue": ["vue", "frontend", "javascript"],
        ".sh": ["shell", "bash", "script"],
    }

    # Extract file extension
    ext_match = re.search(r"\*\.(\w+)", glob_pattern)
    if ext_match:
        ext = f".{ext_match.group(1)}"
        keywords.extend(ext_map.get(ext, [ext_match.group(1)]))

    # Extract directory names for context
    # e.g., 'src/api/**/*.js' or '{src,api}/**' -> add 'src', 'api'
    parts = re.split(r"[/{},]", glob_pattern)
    for part in parts:
        if part and part not in ("*", "**", ".", ".."):
            # Common directory names that indicate context
            if part in [
                "api",
                "backend",
                "frontend",
                "tests",
                "test",
                "docs",
                "documentation",
                "config",
                "lib",
                "src",
            ]:
                keywords.append(part)

    return list(dict.fromkeys(keywords))  # Remove duplicates while preserving order


def _frontmatter_name(frontmatter: dict) -> str | None:
    """Return a scalar frontmatter ``name`` as a string.

    YAML parses ``name: 2024`` or ``name: true`` as int/bool; downstream
    code (skill indexing) assumes a string. Collection values are malformed
    names, so leave them unset rather than exposing their Python repr.
    """
    name = frontmatter.get("name")
    return None if name is None or isinstance(name, (list, dict)) else str(name)


def _translate_cursor_metadata(frontmatter: dict) -> LessonMetadata:
    """Translate Cursor .mdc frontmatter to gptme LessonMetadata.

    Args:
        frontmatter: Parsed YAML frontmatter from .mdc file

    Returns:
        Translated LessonMetadata
    """
    # Start with basic fields
    name = _frontmatter_name(frontmatter)
    description = frontmatter.get("description")

    # Translate globs to keywords
    # Note: YAML parses empty values (e.g., "globs:") as None, not missing
    # Validate: bare string "globs: *.py" must become ["*.py"], not char iteration
    globs = frontmatter.get("globs") or []
    if isinstance(globs, str):
        globs = [globs]
    elif not isinstance(globs, list):
        globs = []
    keywords = []
    for glob in globs:
        keywords.extend(_glob_to_keywords(glob))

    # If alwaysApply is true, add high-frequency keywords
    always_apply = frontmatter.get("alwaysApply", False)
    if always_apply:
        # Add generic keywords that are likely to match frequently
        keywords.extend(["code", "development", "project"])

    # Map priority to status or store separately
    priority = frontmatter.get("priority")
    status = "active"  # Default status

    # Extract other Cursor-specific fields
    # Note: YAML parses empty values as None, not missing
    # Validate: bare string "triggers: file_change" must become ["file_change"]
    triggers = frontmatter.get("triggers") or []
    if isinstance(triggers, str):
        triggers = [triggers]
    elif not isinstance(triggers, list):
        triggers = []
    version = frontmatter.get("version")

    return LessonMetadata(
        id=frontmatter.get("id"),
        name=name,
        description=description,
        keywords=list(dict.fromkeys(keywords)),  # Remove duplicates
        status=status,
        globs=globs,
        priority=priority,
        triggers=triggers,
        always_apply=always_apply,
        version=version,
    )


# Frontmatter: an opening "---" line, then everything up to the first line that
# is exactly "---" (trailing whitespace or a YAML "# comment" allowed). Group 1
# is the YAML, group 2 the body. Line-anchored so "---" inside a YAML value does
# not end the block, and "----" (a Markdown divider) is not a fence.
_FENCE = r"---(?:[ \t]+#[^\r\n]*)?[ \t]*"
_FRONTMATTER_RE = re.compile(
    rf"\A{_FENCE}\r?\n(.*?)^{_FENCE}(?:\r?\n|\Z)(.*)", re.DOTALL | re.MULTILINE
)
_OPENING_FENCE_RE = re.compile(rf"\A{_FENCE}(?:\r?\n|\Z)")


def has_frontmatter_fence(content: str) -> bool:
    """Whether ``content`` opens with a frontmatter fence line (BOM ignored)."""
    return _OPENING_FENCE_RE.match(content.removeprefix("\ufeff")) is not None


def _fix_unquoted_globs(frontmatter_str: str) -> str:
    """Fix unquoted glob patterns that would be interpreted as YAML aliases.

    Cursor .mdc files often have globs like `globs: *,**/*` which YAML
    interprets as an alias reference (starting with *), or `globs: {*.py,*.sql}`
    which YAML reads as a flow mapping (starting with {). This function
    quotes such values.

    Args:
        frontmatter_str: Raw YAML frontmatter string

    Returns:
        Fixed frontmatter string with problematic values quoted
    """
    lines = frontmatter_str.split("\n")
    fixed_lines: list[str] = []
    globs_indent: int | None = None
    scalar_indent: int | None = None

    for index, line in enumerate(lines):
        # YAML's scanner recognizes multiline scalars even when later unquoted
        # globs need repair. Never rewrite their literal contents.
        if re.match(r"^\s*(?:globs:|-\s)", line):
            quoted = False
            try:
                for token in yaml.scan("\n".join(fixed_lines + lines[index:])):
                    if token.start_mark.line > index:
                        break
                    if isinstance(token, yaml.tokens.ScalarToken) and token.style in {
                        "'",
                        '"',
                        "|",
                        ">",
                    }:
                        quoted = token.start_mark.line < index and (
                            index < token.end_mark.line
                            or (
                                index == token.end_mark.line
                                and token.end_mark.column > 0
                            )
                        )
                        if quoted:
                            break
            except yaml.YAMLError:
                pass
            if quoted:
                fixed_lines.append(line)
                continue
        indent = len(line) - len(line.lstrip(" "))
        if scalar_indent is not None:
            if not line.strip() or indent > scalar_indent:
                fixed_lines.append(line)
                continue
            scalar_indent = None
        if re.match(r"^\s*[^#\s][^:]*:\s*[|>][+-]?[1-9]?\s*(?:#.*)?$", line):
            scalar_indent = indent
        header = re.match(r"^( *)globs:\s*(?:#.*)?$", line)
        if header:
            globs_indent = len(header.group(1))
        item = re.match(r"^( *)(-\s+)", line) if globs_indent is not None else None
        if (
            globs_indent is not None
            and line.strip()
            and not line.lstrip().startswith("#")
            and not header
        ):
            if item is None or len(item.group(1)) < globs_indent:
                globs_indent = None
                item = None
        # Match lines like "globs: *,**/*" or "globs: **/*.py"
        # where the value starts with * or { but isn't already quoted.
        # A trailing YAML comment stays outside the quotes.
        prefix_pattern = r"\s*-\s*" if item else r"\s*globs:\s*"
        match = re.match(rf"^({prefix_pattern})([*{{][^\"']*?)(\s+#.*|\s*)$", line)
        if match:
            prefix, value, rest = match.groups()
            # Preserve aliases only when YAML has declared the anchor already.
            # Scanning repaired lines ignores anchor-like text in comments/prose.
            if item and re.fullmatch(r"\*[\w-]+", value):
                try:
                    anchored = any(
                        isinstance(token, yaml.tokens.AnchorToken)
                        and token.value == value[1:]
                        for token in yaml.scan("\n".join(fixed_lines))
                    )
                except yaml.YAMLError:
                    anchored = False
                if anchored:
                    fixed_lines.append(line)
                    continue
            # Single quotes: YAML keeps a backslash in them as it is
            line = f"{prefix}'{value}'{rest}"
        fixed_lines.append(line)

    return "\n".join(fixed_lines)


def _outside_code_fences(content: str) -> str:
    """Keep only lines outside Markdown backtick/tilde code examples."""
    lines = []
    fence = ""
    for line in content.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if marker:
            mark, info = marker.groups()
            if not fence:
                fence = mark
            elif mark[0] == fence[0] and len(mark) >= len(fence) and not info.strip():
                fence = ""
            continue
        if not fence:
            lines.append(line)
    return "\n".join(lines)


def parse_lesson(path: Path) -> Lesson:
    """Parse lesson or skill file with optional YAML frontmatter.

    Args:
        path: Path to lesson/skill markdown file

    Returns:
        Parsed lesson with metadata and content

    Supports three formats:

    Lesson format:
        ---
        match:
          keywords: [patch, file, editing]
        status: active
        ---
        # Lesson Title
        First paragraph becomes description...

    Skill format (Anthropic):
        ---
        name: skill-name
        description: Brief description of the skill
        ---
        # Skill Title
        Detailed instructions...

    Cursor rules format (.mdc):
        ---
        name: Rule Name
        description: Brief summary
        globs: ["**/*.py"]
        priority: high
        alwaysApply: true
        ---
        # Rule Title
        Detailed instructions...
    """
    if not path.exists():
        raise FileNotFoundError(f"Lesson file not found: {path}")

    # Drop a UTF-8 BOM: it would otherwise hide the opening fence.
    content = path.read_text(encoding="utf-8").removeprefix("\ufeff")
    is_mdc = path.suffix == ".mdc"

    # Parse frontmatter if present
    metadata = LessonMetadata()
    body = content
    malformed_frontmatter = False
    ambiguous_frontmatter = False

    if content.startswith("---"):
        if not HAS_YAML:
            raise ImportError(
                "PyYAML is required for lesson frontmatter. "
                "Install with: pip install pyyaml"
            )

        # Fences must be whole lines: a "---" inside a YAML value is not a fence.
        fence = _FRONTMATTER_RE.match(content)
        # A blank line followed by a Markdown heading suggests a thematic break,
        # unless the block declares lesson/skill/Cursor metadata. Generic YAML
        # such as "key: value" can still be ordinary Markdown body content.
        thematic_break = (
            fence is not None
            and "#" not in content.splitlines()[0]
            and re.match(r"\A[ \t]*\r?\n\s*#{1,6}[ \t]+", fence.group(1)) is not None
            and re.search(
                r"^(?:name|description|id|match|status|depends|globs|priority|"
                r"triggers|alwaysApply|version)[ \t]*:",
                _outside_code_fences(fence.group(1)),
                re.MULTILINE,
            )
            is None
        )
        if thematic_break and fence is not None:
            # Empty/comment-only headers, explicit nulls and block scalars
            # remain YAML. Quoted prose after a heading can still be a motto.
            try:
                node = yaml.compose(
                    _fix_unquoted_globs(fence.group(1)), Loader=_YamlSafeLoader
                )
            except yaml.YAMLError:
                pass  # Markdown code examples and prose need not be valid YAML.
            else:
                if isinstance(node, yaml.MappingNode):
                    # Inspect the same effective keys as the final YAML load,
                    # including declarations inherited through merge aliases.
                    loader = _YamlSafeLoader("")
                    try:
                        loader.flatten_mapping(node)
                    except yaml.YAMLError:
                        # A merge is YAML, even if flattening fails before its
                        # metadata is copied. Let the final load report it.
                        thematic_break = False
                    finally:
                        loader.dispose()
                declared_mapping = isinstance(node, yaml.MappingNode) and any(
                    isinstance(key, yaml.ScalarNode)
                    and key.value
                    in {
                        "name",
                        "description",
                        "id",
                        "match",
                        "status",
                        "depends",
                        "globs",
                        "priority",
                        "triggers",
                        "alwaysApply",
                        "version",
                    }
                    for key, _ in node.value
                )
                if (
                    node is None
                    or declared_mapping
                    or (
                        isinstance(node, yaml.ScalarNode)
                        and (
                            node.style in {"|", ">"}
                            or node.tag == "tag:yaml.org,2002:null"
                        )
                    )
                ):
                    thematic_break = False
        if thematic_break:
            fence = None
        ambiguous_frontmatter = (
            fence is None and not thematic_break and has_frontmatter_fence(content)
        )
        malformed_frontmatter = ambiguous_frontmatter
        if fence:
            frontmatter_str = fence.group(1)
            body = fence.group(2).strip()

            try:
                # Pre-process frontmatter to handle unquoted glob patterns
                # that look like YAML aliases (e.g., "globs: *,**/*")
                frontmatter_str = _fix_unquoted_globs(frontmatter_str)
                frontmatter = yaml.load(frontmatter_str, Loader=_YamlSafeLoader)
                if frontmatter is None:
                    # An empty document has no YAML node; an explicit null does.
                    malformed_frontmatter = (
                        yaml.compose(frontmatter_str, Loader=_YamlSafeLoader)
                        is not None
                    )
                else:
                    malformed_frontmatter = not isinstance(frontmatter, dict)
                    if isinstance(frontmatter, str):
                        node = yaml.compose(frontmatter_str, Loader=_YamlSafeLoader)
                        ambiguous_frontmatter = node is not None and node.style in {
                            None,
                            "",
                        }
                if frontmatter and isinstance(frontmatter, dict):
                    # Detect format based on file extension and frontmatter structure
                    has_globs = "globs" in frontmatter

                    if is_mdc or has_globs:
                        # Cursor .mdc format - translate to gptme format
                        metadata = _translate_cursor_metadata(frontmatter)
                    else:
                        # Standard gptme lesson or Anthropic skill format
                        # Extract Anthropic skill format fields
                        name = _frontmatter_name(frontmatter)
                        description = frontmatter.get("description")
                        lesson_id = frontmatter.get("id")

                        # Extract lesson format fields
                        # YAML null (``match:`` with no value) or a scalar → no match block
                        match_data = frontmatter.get("match") or {}
                        if not isinstance(match_data, dict):
                            match_data = {}
                        status = frontmatter.get("status", "active")

                        # Validate and filter patterns (must be non-empty strings)
                        raw_patterns = match_data.get("patterns", [])
                        if isinstance(raw_patterns, str):
                            raw_patterns = [raw_patterns]
                        elif not isinstance(raw_patterns, list):
                            raw_patterns = []
                        patterns = [
                            p for p in raw_patterns if isinstance(p, str) and p.strip()
                        ]

                        # Validate and filter keywords (must be non-empty strings)
                        raw_keywords = match_data.get("keywords", [])
                        if isinstance(raw_keywords, str):
                            raw_keywords = [raw_keywords]
                        elif not isinstance(raw_keywords, list):
                            raw_keywords = []
                        keywords = [
                            k for k in raw_keywords if isinstance(k, str) and k.strip()
                        ]

                        # Extract depends (skill dependency declarations)
                        raw_depends = frontmatter.get("depends", [])
                        if isinstance(raw_depends, str):
                            raw_depends = [raw_depends]
                        elif not isinstance(raw_depends, list):
                            # YAML null → None, or other scalars
                            raw_depends = []
                        depends = [
                            d for d in raw_depends if isinstance(d, str) and d.strip()
                        ]

                        # Validate and filter tools (must be non-empty strings)
                        raw_tools = match_data.get("tools", [])
                        if isinstance(raw_tools, str):
                            raw_tools = [raw_tools]
                        elif not isinstance(raw_tools, list):
                            raw_tools = []
                        tools = [
                            t for t in raw_tools if isinstance(t, str) and t.strip()
                        ]

                        metadata = LessonMetadata(
                            name=name,
                            description=description,
                            id=lesson_id,
                            depends=depends,
                            keywords=keywords,
                            patterns=patterns,
                            tools=tools,
                            status=status,
                        )
            except yaml.YAMLError as e:
                raise ValueError(f"Invalid YAML frontmatter in {path}: {e}") from e

    metadata_body = body
    if malformed_frontmatter:
        # Keep all content, including prose between Markdown thematic breaks.
        # Definite structured YAML headers must not supply the lesson's title.
        body = content
        if ambiguous_frontmatter:
            metadata_body = content

    # Infer metadata from content and path
    title = _extract_title(metadata_body)
    description = _extract_description(metadata_body)
    category = path.parent.name  # e.g., "tools", "patterns"

    return Lesson(
        path=path,
        metadata=metadata,
        title=title,
        description=description,
        category=category,
        body=body,
        malformed_frontmatter=malformed_frontmatter,
        ambiguous_frontmatter=ambiguous_frontmatter,
    )
