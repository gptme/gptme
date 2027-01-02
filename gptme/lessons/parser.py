"""Lesson parser with YAML frontmatter support."""

import re
from dataclasses import dataclass, field
from pathlib import Path

try:
    import yaml

    from ..util.frontmatter_yaml import FrontmatterLoader as _YamlSafeLoader

    class _YamlTextLoader(_YamlSafeLoader):
        """Keeps numbers, dates and yes/no words as the text in the file."""

    for _tag in ("int", "float", "bool", "timestamp"):
        _YamlTextLoader.add_constructor(
            f"tag:yaml.org,2002:{_tag}",
            lambda loader, node: loader.construct_scalar(node),
        )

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


def _split_globs(value: str) -> list[str]:
    """Split Cursor's comma-separated ``globs`` value, keeping ``{a,{b,c}}`` whole."""
    parts = [""]
    depth = 0
    for char in value:
        if char == "," and depth == 0:
            parts.append("")
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(depth - 1, 0)
        parts[-1] += char
    return [part.strip() for part in parts if part.strip()]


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
        '**/*.{ts,tsx}' -> ['typescript', 'typescript code', 'react', 'frontend']
        '**/*.test.ts' -> ['test', 'typescript', 'typescript code']
    """
    keywords: list[str] = []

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

    # A nested list means the same as a flat one: '{ts,{tsx,jsx}}' -> '{ts,tsx,jsx}'
    flat_pattern, nested = glob_pattern, 1
    while nested:
        flat_pattern, nested = re.subn(
            r"(?<=[{,])\{([^{}]*)\}(?=[,}])", r"\1", flat_pattern
        )

    # Extract file extensions, more than one in '{*.py,*.sql}'
    for ext_match in re.finditer(r"\*\.(?:(\w+)|\{([^{}]*)\})", flat_pattern):
        # Either one extension or a brace list: "*.py" / "*.{ts,tsx}"
        for name in (ext_match.group(1) or ext_match.group(2)).split(","):
            if name := name.strip():
                keywords.extend(ext_map.get(f".{name}", [name]))

    # The file type is at the end of the name, also in '*.test.ts', '*_test.go'
    # and 'Cargo.toml'. Only known ones, any dotted name could end there.
    # A brace list followed by a '/' holds folders: '{core,next.js}/**'.
    for ext_match in re.finditer(
        r"\.(?:(\w+)|\{([^{}]*)\})(?=$|[,}])"
        r"(?!(?:[^{}]|\{[^{}]*\})*\}[^,{}]*/)",
        flat_pattern,
    ):
        for name in (ext_match.group(1) or ext_match.group(2)).split(","):
            keywords.extend(ext_map.get(f".{name.strip().rpartition('.')[2]}", []))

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


def _frontmatter_description(frontmatter: dict) -> str | None:
    """Return a scalar frontmatter ``description`` as a string.

    YAML parses ``description: 12345`` or ``description: true`` as int/bool;
    downstream code (``/lesson search``, ``/skill:<name>`` registration) calls
    string methods on it. Like ``name``, this normalizes parsed scalars rather
    than preserving their YAML spelling (quote text such as ``yes`` or ``010``
    to preserve it). Collection values are malformed descriptions, so leave
    them unset rather than exposing their Python repr.
    """
    description = frontmatter.get("description")
    if description is None or isinstance(description, (list, dict, set)):
        return None
    return str(description)


def _match_strings(match_data: dict, key: str, frontmatter_str: str) -> list[str]:
    """Return the entries of a ``match`` list as the author wrote them.

    YAML reads an unquoted ``404``, ``3.10`` or ``no`` as a number or bool, and
    ``str()`` would turn the last two into ``3.1`` and ``False``. With such an entry
    the list is read again as text. Null, empty and nested entries are left out.
    """
    value = match_data.get(key)
    # ``keywords: false`` says "none", it is not a word to look for
    if value is None or isinstance(value, bool):
        return []
    items = value if isinstance(value, list) else [value]
    if any(item is not None and not isinstance(item, str) for item in items):
        value = yaml.load(frontmatter_str, Loader=_YamlTextLoader)["match"][key]
        items = value if isinstance(value, list) else [value]
    return [item for item in items if isinstance(item, str) and item.strip()]


def _translate_cursor_metadata(frontmatter: dict) -> LessonMetadata:
    """Translate Cursor .mdc frontmatter to gptme LessonMetadata.

    Args:
        frontmatter: Parsed YAML frontmatter from .mdc file

    Returns:
        Translated LessonMetadata
    """
    # Start with basic fields
    name = _frontmatter_name(frontmatter)
    description = _frontmatter_description(frontmatter)

    # Translate globs to keywords
    # Note: YAML parses empty values (e.g., "globs:") as None, not missing
    # Cursor itself writes a bare string: "globs: *.py" or "globs: *.py,*.sql"
    globs = frontmatter.get("globs") or []
    if isinstance(globs, str):
        globs = _split_globs(globs)
    elif not isinstance(globs, list):
        globs = []
    keywords = []
    globs = [glob for glob in globs if isinstance(glob, str)]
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


def extract_frontmatter(content: str) -> str | None:
    """Return the YAML between complete fence lines, or None if absent."""
    fence = _FRONTMATTER_RE.match(content.removeprefix("\ufeff"))
    return fence.group(1) if fence else None


def has_frontmatter_fence(content: str) -> bool:
    """Whether ``content`` opens with a frontmatter fence line (BOM ignored)."""
    return _OPENING_FENCE_RE.match(content.removeprefix("\ufeff")) is not None


# An unquoted glob YAML cannot read: `globs: *.py`, `- {src,tests}/**  # note`.
# A trailing YAML comment is not part of the pattern.
_UNQUOTED_GLOB_RE = re.compile(r"^(\s*(?:globs:|-)\s+)([*{].*?)(\s+#.*\s*|\s*)\Z")


def _fix_unquoted_globs(frontmatter_str: str) -> str:
    """Quote glob patterns that YAML cannot read without quotes.

    Cursor .mdc files often have globs like `globs: *,**/*` (YAML reads a leading
    * as an alias) or `globs: {src,tests}/**` (a leading { opens a mapping).
    Only a line the YAML parser rejects is changed, or a bare `{a.py,b.py}` that
    it reads as a mapping, so quoted values, declared aliases and examples inside
    a description stay as they are.

    Args:
        frontmatter_str: Raw YAML frontmatter string

    Returns:
        Fixed frontmatter string with problematic values quoted
    """
    # The line breaks YAML counts in its marks, which include U+2028
    lines = frontmatter_str.splitlines(keepends=True)
    root = None
    while True:
        try:
            root = yaml.compose("".join(lines), Loader=_YamlSafeLoader)
            break
        except yaml.MarkedYAMLError as e:
            mark = e.problem_mark
            index = mark.line if mark else len(lines)
        except yaml.YAMLError:
            break
        match = _UNQUOTED_GLOB_RE.match(lines[index]) if index < len(lines) else None
        if match is None:
            break
        prefix, value, comment = match.groups()
        if prefix.lstrip().startswith("-"):
            # Only list items directly under `globs:` are globs.
            # Deeper lines belong to an earlier item.
            indent = len(prefix) - len(prefix.lstrip())
            above = (
                line
                for line in reversed(lines[:index])
                if not re.match(rf"\s*(?:-\s|#|$)|\s{{{indent + 1}}}", line)
            )
            if not next(above, "").lstrip().startswith("globs:"):
                break
        # Single quotes: YAML keeps a backslash in them as it is.
        escaped = value.replace("'", "''")
        lines[index] = f"{prefix}'{escaped}'{comment}"

    # By identity, because aliases can name the same node more than once
    globs: dict[int, yaml.Node] = {}
    for key, value in root.value if isinstance(root, yaml.MappingNode) else ():
        if key.value == "globs":
            nodes = value.value if isinstance(value, yaml.SequenceNode) else [value]
            globs.update((id(node), node) for node in nodes)
    # From the right, so columns stay valid
    for node in sorted(
        globs.values(), key=lambda node: node.start_mark.column, reverse=True
    ):
        start, end = node.start_mark, node.end_mark
        if (
            isinstance(node, yaml.MappingNode)
            and start.line == end.line
            and node.value
            and all(v.value == "" and not v.style for _, v in node.value)
        ):
            line = lines[start.line]
            left = line.index("{", start.column)  # after an &anchor
            text = line[left : end.column].replace("'", "''")
            lines[start.line] = f"{line[:left]}'{text}'{line[end.column :]}"

    return "".join(lines)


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
                        description = _frontmatter_description(frontmatter)
                        lesson_id = frontmatter.get("id")

                        # Extract lesson format fields
                        # YAML null (``match:`` with no value) or a scalar → no match block
                        match_data = frontmatter.get("match") or {}
                        if not isinstance(match_data, dict):
                            match_data = {}
                        status = frontmatter.get("status", "active")

                        patterns = _match_strings(
                            match_data, "patterns", frontmatter_str
                        )
                        keywords = _match_strings(
                            match_data, "keywords", frontmatter_str
                        )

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
