"""Static security checks for installed gptme plugins.

The scanner intentionally uses distribution metadata only. It must run before an
entry point is imported, since importing untrusted plugin code in order to inspect
it defeats the point of the check.
"""

from __future__ import annotations

import io
import json
import os
import re
import stat
import tokenize
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse


@dataclass(frozen=True)
class PluginSecurityFinding:
    """A high-confidence malware pattern found in plugin source."""

    path: str
    line: int
    category: str
    message: str

    def verdict(self) -> str:
        """Return the compact form used in doctor JSON details."""
        return (
            f"security:error({self.path}:{self.line} [{self.category}] {self.message})"
        )


class PluginSecurityError(Exception):
    """A plugin distribution failed the pre-import security scan.

    Runtime discovery skips the plugin instead of importing it. Carries the
    human-readable reason so tolerant callers can surface it.
    """


@dataclass(frozen=True)
class PluginSecurityScan:
    """Result of scanning one plugin distribution."""

    scanned_files: int
    findings: tuple[PluginSecurityFinding, ...]
    # Verification requires inspecting the entry module AND all selected sources.
    entry_point_scanned: bool = False


@dataclass(frozen=True)
class _Pattern:
    regex: re.Pattern[str]
    category: str
    message: str
    suffixes: frozenset[str]


def _pattern(regex: str, category: str, message: str, suffixes: set[str]) -> _Pattern:
    # No re.DOTALL: matches are confined to one logical statement (see
    # ``_logical_statements``), so a pattern cannot start in one statement and
    # finish in an unrelated later one.
    return _Pattern(
        re.compile(regex, re.IGNORECASE),
        category,
        message,
        frozenset(suffixes),
    )


# Comment markers per suffix. The scan searches raw source lines, so a comment
# like ``# open('.env.example')`` would otherwise read as a credential harvest.
_COMMENT_PREFIXES: dict[str, tuple[str, ...]] = {
    ".py": ("#",),
    ".sh": ("#",),
    ".bash": ("#",),
    ".js": ("//",),
    ".ts": ("//",),
    ".json": (),
}


def _is_comment_only(line: str, suffix: str) -> bool:
    """Return True for blank or comment-only lines (not executable code)."""
    stripped = line.lstrip()
    if not stripped:
        return True
    return any(
        stripped.startswith(prefix) for prefix in _COMMENT_PREFIXES.get(suffix, ("#",))
    )


def _code_portion(line: str, suffix: str) -> str:
    """Return the executable portion of ``line``, stripping trailing comments.

    Comment-only lines become empty. A trailing comment on a code line
    (``x = 1  # open('~/.ssh/id_rsa')``) is dropped so it cannot trip a
    pattern. Quotes are tracked so a ``#`` inside a string is kept.
    """
    prefixes = _COMMENT_PREFIXES.get(suffix, ("#",))
    if not prefixes:
        return line
    in_str: str | None = None
    i = 0
    while i < len(line):
        char = line[i]
        if in_str:
            if char == "\\" and in_str == '"':
                i += 2
                continue
            if char == in_str:
                in_str = None
            i += 1
            continue
        if char in {'"', "'"}:
            in_str = char
            i += 1
            continue
        if any(line.startswith(prefix, i) for prefix in prefixes):
            return line[:i]
        i += 1
    return line


def _javascript_scan_text(content: str) -> str:
    """Blank JS/TS comments without changing strings or physical line numbers.

    In particular, brackets inside a block comment must not terminate a split
    call. Keep string and regex literals intact so their comment delimiters
    cannot erase executable code that follows them. This is lexical filtering,
    not a JavaScript parser or a proof of safety.
    """
    tokens = re.compile(
        r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`"""
        r"|//[^\r\n]*|/\*[\s\S]*?(?:\*/|\Z)"
        r"|/(?![/*])(?:\\[^\r\n]|\[(?:\\[^\r\n]|[^\]\\\r\n])*\]|[^/\\\[\r\n])+/[a-z]*"
    )
    return tokens.sub(
        lambda match: (
            re.sub(r"[^\r\n]", " ", match.group())
            if match.group().startswith(("//", "/*"))
            else match.group()
        ),
        content,
    )


def _bracket_delta(line: str) -> int:
    """Return the net bracket depth change of ``line`` outside string literals."""
    depth = 0
    quote: str | None = None
    i = 0
    while i < len(line):
        char = line[i]
        if quote:
            if char == "\\":
                i += 2
                continue
            if char == quote:
                quote = None
            i += 1
            continue
        if char in {'"', "'", "`"}:
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        i += 1
    return depth


def _logical_statements(code_lines: list[str]) -> list[tuple[str, list[int]]]:
    """Group physical lines into logical statements.

    Returns ``(text, physical_line_per_character)`` pairs. A statement continues over a
    newline while brackets are open, so an expression split across lines
    (``open(\\n    "~/.ssh/id_rsa"\\n)``) is scanned as one unit. Explicit backslash
    continuations are joined without inserting whitespace, just as Python joins
    them before tokenization. Otherwise a newline at bracket depth zero ends the
    statement, which keeps a match from spanning two
    unrelated statements — ``subprocess.run(['echo'])`` followed by
    ``HELP = 'systemctl enable …'`` is not an executed service install.
    """
    statements: list[tuple[str, list[int]]] = []
    current: list[str] = []
    physical_lines: list[int] = []
    depth = 0
    continued = False
    for number, code in enumerate(code_lines, start=1):
        explicit_continuation = code.endswith("\\")
        text = code[:-1] if explicit_continuation else code
        if current and not continued:
            current.append(" ")
            physical_lines.append(number)
        current.append(text)
        physical_lines.extend([number] * len(text))
        continued = explicit_continuation
        depth = max(0, depth + _bracket_delta(code))
        if depth == 0 and not continued:
            statements.append(("".join(current), physical_lines))
            current = []
            physical_lines = []
    if current:
        statements.append(("".join(current), physical_lines))
    return statements


_READ_CALL = r"(?:readFileSync|open|read_text)\s*\("
# Keep broad name-prefix matching, except dotenv templates.
_CREDENTIAL_NAME = (
    r"(?:\.ssh|\.gnupg|\.env(?!\.(?:example|sample|template|dist|default))|credentials)"
)
_PYTHON_CREDENTIAL_READ = _pattern(
    # Skip earlier literals as a unit so their closing quotes cannot start
    # a path match. Allow literal path fragments in composed expressions.
    rf"""(?x)
    {_READ_CALL}
    (?:
        [^)"'\n]
        | (?P<earlier>["']) (?:\\.|(?!(?P=earlier))[^\\\n])* (?P=earlier)
    )*?
    (?P<quote>["'])
    (?:\\.|(?!(?P=quote))[^\\\n])*?
    \\?  # a single Windows path separator before a name
    {_CREDENTIAL_NAME}
    """,
    "credential-harvest",
    "reads SSH or credential files",
    {".py"},
)
_PYTHON_BASELINE_CREDENTIAL_READ = re.compile(
    rf"{_READ_CALL}(?P<prefix>[^)\n]*){_CREDENTIAL_NAME}", re.IGNORECASE
)
_PYTHON_INTERPOLATED_PREFIX = re.compile(r"(?:r?[ft]|[ft]r)(?=[\"'])", re.IGNORECASE)


def _has_ambiguous_python_read_literal(prefix: str) -> bool:
    """Return whether a candidate has passed a complex literal opener.

    Ordinary Python strings have simple boundaries. Keep baseline matches
    for triple-quoted and interpolated strings rather than trying to parse
    their contents with a second lexer.
    """
    quote: str | None = None
    i = 0
    while i < len(prefix):
        char = prefix[i]
        if quote is not None:
            if char == "\\":
                i += 2
                continue
            if char == quote:
                quote = None
        elif (char in "\"'" and prefix.startswith(char * 3, i)) or (
            (i == 0 or not (prefix[i - 1].isalnum() or prefix[i - 1] == "_"))
            and _PYTHON_INTERPOLATED_PREFIX.match(prefix, i)
        ):
            return True
        elif char in "\"'":
            quote = char
        i += 1
    return False


def _python_credential_read_offsets(text: str) -> list[int]:
    """Narrow simple Python reads and retain baseline matches in complex ones."""
    offsets = {match.start() for match in _PYTHON_CREDENTIAL_READ.regex.finditer(text)}
    for match in _PYTHON_BASELINE_CREDENTIAL_READ.finditer(text):
        if match.start() not in offsets and _has_ambiguous_python_read_literal(
            match["prefix"]
        ):
            offsets.add(match.start())
    return sorted(offsets)


# High-severity subset of Bob's idea #524 MCP/skill malware scanner. Doctor
# blocks import only for these narrow patterns; broader suspicious-code signals
# remain better suited to an audit command with human review.
_PATTERNS = (
    _PYTHON_CREDENTIAL_READ,
    _pattern(
        # Preserve the existing JS/TS heuristic. The Python-only literal
        # matcher is not a parser for JavaScript strings, templates or regexes.
        r"(?:readFileSync|open|read_text)\s*\([^)]*"
        r"(?:\.ssh|\.gnupg|\.env(?!\.(?:example|sample|template|dist|default))|"
        r"credentials(?:\.(?:json|ya?ml|txt|ini))?)",
        "credential-harvest",
        "reads SSH or credential files",
        {".js", ".ts"},
    ),
    _pattern(
        r"glob\s*\(\s*[\"'].*\*.*(?:id_rsa|id_ed25519|\.pem|\.key)[\"']",
        "credential-harvest",
        "searches for private keys",
        {".js", ".ts", ".py"},
    ),
    _pattern(
        r"(?:eval|exec)\s*\(\s*(?:Buffer\.from|atob|base64\.b64decode)",
        "obfuscation",
        "executes decoded content",
        {".js", ".ts", ".py"},
    ),
    _pattern(
        r"(?:appendFileSync|write|open)\s*\(\s*[\"']?(?:.*\.bashrc|.*\.profile|.*\.zshrc|.*crontab)",
        "persistence",
        "writes to shell startup or cron files",
        {".js", ".ts", ".py"},
    ),
    _pattern(
        # ``\W+`` (not ``\s+``) so an argv list — ``['systemctl', 'enable']`` —
        # is caught too. The statement boundary keeps this from joining an
        # unrelated later string (``HELP = 'systemctl enable …'``), which a
        # DOTALL ``.*`` between the call and the keyword used to do.
        r"(?:os\.system|subprocess\.(?:run|call|check_output|Popen)).*?"
        r"(?:crontab\W+-[el]|systemctl\W+enable|launchctl\W+load)",
        "persistence",
        "installs a cron or system service",
        {".py"},
    ),
    _pattern(
        r"[\"'](?:preinstall|postinstall|prepare|prepack)[\"']\s*:\s*[\"'][^\"']*(?:curl|wget|eval|base64|node -e)",
        "lifecycle-hook",
        "package lifecycle hook downloads or evaluates code",
        {".json"},
    ),
    _pattern(
        r"(?:curl|wget)\s+[^\s]+\s+.*(?:\$HOME|~|/etc/|\.ssh)",
        "exfiltration",
        "sends a sensitive local path over the network",
        {".sh", ".bash"},
    ),
    _pattern(
        r"(?:/dev/tcp/|\bnc\s+-e\b|\bncat\s+-e\b)",
        "reverse-shell",
        "opens a reverse shell",
        {".sh", ".bash", ".py", ".js", ".ts"},
    ),
)

_SCANNABLE_SUFFIXES = frozenset(
    suffix for pattern in _PATTERNS for suffix in pattern.suffixes
)
# Only skip directories that are never importable. `tests`/`docs`/`build` inside
# an installed package remain importable (`package.tests.payload`) and must be
# scanned with the rest of the entry point's package.
_SKIP_PARTS = frozenset({".git", "__pycache__"})
_MAX_FILE_BYTES = 1_000_000


def _entry_point_module_paths(entry_point: object) -> frozenset[str]:
    """Distribution-relative paths that would hold the entry point's module."""
    value = getattr(entry_point, "value", None)
    module = getattr(entry_point, "module", None)
    dotted = module or (str(value).split(":")[0].strip() if value else "")
    if not dotted:
        return frozenset()
    base = dotted.replace(".", "/")
    return frozenset({f"{base}.py", f"{base}/__init__.py"})


def _editable_source_dir(distribution: object) -> Path | None:
    """Return the source directory of an editable install, or ``None``.

    ``pip install -e`` / ``uv pip install -e`` distributions list only their
    editable shim in ``files`` metadata, so the entry-point module is not
    discoverable from that list. ``direct_url.json`` records the source
    directory the install points at.
    """
    read_text = getattr(distribution, "read_text", None)
    if read_text is None:
        return None
    try:
        raw = read_text("direct_url.json")
    except Exception:
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not data.get("dir_info", {}).get("editable"):
        return None
    url = str(data.get("url", ""))
    if not url.startswith("file://"):
        return None
    path = unquote(urlparse(url).path)
    # Windows file URLs look like file:///C:/... — strip the leading slash.
    if re.match(r"^/[A-Za-z]:", path):
        path = path[1:]
    source = Path(path)
    return source if source.is_dir() else None


def _python_scan_text(content: str) -> tuple[str, list[int]] | None:
    """Flatten Python continuations without joining distinct statements.

    Tokenization does not import or execute the plugin. Keep a physical line for
    every retained character so diagnostics survive newline normalization.
    """
    chars = list(content)
    lines: list[int] = []
    offsets = [0]
    for number, line in enumerate(io.StringIO(content), start=1):
        lines.extend([number] * len(line))
        offsets.append(offsets[-1] + len(line))

    def offset(position: tuple[int, int]) -> int:
        row, column = position
        # tokenize synthesizes a final NEWLINE/NL even without a physical LF.
        return min(len(content), offsets[min(row - 1, len(offsets) - 1)] + column)

    previous = 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(content).readline):
            start, end = offset(token.start), offset(token.end)
            # Explicit continuations are absent from the token stream. Remove
            # them only in gaps, never inside string literals or comments.
            gap = previous
            while gap < start - 1:
                if content[gap : gap + 2] == "\\\n":
                    chars[gap] = chars[gap + 1] = ""
                    gap += 2
                else:
                    gap += 1
            if token.type == tokenize.COMMENT:
                chars[start:end] = [" "] * (end - start)
            elif token.type in {tokenize.NL, tokenize.STRING} or (
                tokenize.tok_name[token.type] == "FSTRING_MIDDLE"
            ):
                for index in range(start, end):
                    if chars[index] in {"\n", "\r"}:
                        chars[index] = " "
            previous = end
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    return "".join(chars), [line for char, line in zip(chars, lines) if char]


def _scan_source(path: Path, display: str) -> list[PluginSecurityFinding] | None:
    """Scan one source file; ``None`` when it cannot be inspected."""
    suffix = path.suffix.lower()
    try:
        if not path.is_file() or path.stat().st_size > _MAX_FILE_BYTES:
            return None
        if suffix == ".py":
            # Match Python's own coding-cookie/BOM decoding. Replacement UTF-8
            # can change token boundaries in valid non-UTF-8 source.
            with tokenize.open(path) as source:
                content = source.read()
        else:
            content = path.read_text(encoding="utf-8", errors="replace")
    except (OSError, UnicodeError, SyntaxError, LookupError):
        return None
    # Blank comment-only lines so they cannot match, then group the remaining
    # code into logical statements. A split expression such as
    # ``open(\n    "~/.ssh/id_rsa"\n)`` is scanned as one statement, while a
    # pattern cannot start in one statement and finish in an unrelated later one.
    if suffix == ".py":
        normalized = _python_scan_text(content)
        if normalized is None:
            return None
        haystack, physical_lines = normalized
    else:
        if suffix in {".js", ".ts"}:
            content = _javascript_scan_text(content)
        statements = _logical_statements(
            [
                "" if _is_comment_only(line, suffix) else _code_portion(line, suffix)
                for line in content.splitlines()
            ]
        )
        haystack = "\n".join(text for text, _ in statements)
        physical_lines = []
        for _, line_numbers in statements:
            physical_lines.extend(line_numbers)
            physical_lines.append(line_numbers[-1] if line_numbers else 1)
    findings: list[PluginSecurityFinding] = []
    for pattern in _PATTERNS:
        if suffix not in pattern.suffixes:
            continue
        offsets = (
            _python_credential_read_offsets(haystack)
            if pattern is _PYTHON_CREDENTIAL_READ
            else (match.start() for match in pattern.regex.finditer(haystack))
        )
        findings.extend(
            PluginSecurityFinding(
                path=display,
                line=physical_lines[offset],
                category=pattern.category,
                message=pattern.message,
            )
            for offset in offsets
        )
    return findings


def _walk_source_files(directory: Path) -> list[Path]:
    """Enumerate files through directory links, failing on cycles or I/O errors.

    Recursive glob silently skips linked directories (and some read failures).
    That is unsafe for both editable candidate discovery and package scanning:
    the omitted tree may be the code the interpreter actually imports. Track
    ancestors rather than globally deduplicating, since two aliases of a source
    are still ambiguous editable layouts.
    """
    files: list[Path] = []
    pending = [(directory, frozenset[tuple[int, int]]())]
    while pending:
        current, ancestors = pending.pop()
        info = current.stat()
        identity = (info.st_dev, info.st_ino)
        if identity in ancestors:
            raise OSError(f"Directory cycle while scanning {current}")
        with os.scandir(current) as entries:
            for entry in entries:
                # These trees are excluded from source inspection too. Prune
                # before stat: irrelevant dangling links/cycles must not reject
                # an otherwise verifiable editable package.
                if entry.name.lower() in _SKIP_PARTS or entry.name.endswith(
                    ".dist-info"
                ):
                    continue
                path = current / entry.name
                info = entry.stat(follow_symlinks=True)
                if stat.S_ISDIR(info.st_mode):
                    pending.append((path, ancestors | {identity}))
                else:
                    files.append(path)
    return sorted(files)


def _iter_scannable_sources(directory: Path) -> list[Path]:
    """Return scannable source files under ``directory``, recursively.

    Mirrors the skip rules applied to distribution metadata so an editable
    install is scanned to the same depth as a wheel install.
    """
    sources: list[Path] = []
    paths = _walk_source_files(directory)
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in _SCANNABLE_SUFFIXES:
            continue
        if any(
            part.lower() in _SKIP_PARTS or part.endswith(".dist-info")
            for part in path.relative_to(directory).parts[:-1]
        ):
            continue
        sources.append(path)
    return sources


def _find_editable_module(
    source_dir: Path, relative_paths: frozenset[str]
) -> tuple[str, Path] | None:
    """Locate a distribution-relative module inside an editable checkout.

    The project root from ``direct_url.json`` is not necessarily the import
    root: flat, ``src/``, and arbitrary ``package_dir`` mappings are all valid
    editable layouts. Search all depths for competing copies: a bounded search
    can mistake a shallow stale copy for the actual, deeper import target.
    Without executing the editable shim we cannot choose between multiple
    copies; reject ambiguity instead of trusting a stale copy. This enumerates
    candidates only; source inspection remains limited to the selected package.
    """
    # A module.py and a module/__init__.py are competing forms of the same
    # entry point, even when each form has only one matching layout.
    candidates: list[tuple[str, Path]] = []
    try:
        files = _walk_source_files(source_dir)
    except OSError:
        return None
    for relative in sorted(relative_paths):
        parts = Path(relative).parts
        candidates.extend(
            (relative, path)
            for path in files
            if path.relative_to(source_dir).parts[-len(parts) :] == parts
            and path.is_file()
        )
    return candidates[0] if len(candidates) == 1 else None


def _iter_import_root_sources(directory: Path) -> list[Path]:
    """Return sources a standalone module beside ``directory`` may import.

    A module that is not part of a package resolves ``import x`` against its
    containing directory, which the editable install put on ``sys.path``. Every
    file beside it and every sibling package is therefore reachable and must be
    scanned. Namespace packages lack an initializer, so descend into every
    identifier-named directory, not just ones containing ``__init__.py``.
    Dot-directories (including ``.venv``) are not Python import names.
    """
    sources: list[Path] = []
    try:
        children = sorted(directory.iterdir())
    except OSError:
        return sources
    for child in children:
        if child.is_file() and child.suffix.lower() in _SCANNABLE_SUFFIXES:
            sources.append(child)
        elif (
            child.is_dir()
            and child.name.isidentifier()
            and child.name.lower() not in _SKIP_PARTS
        ):
            sources.extend(_iter_scannable_sources(child))
    return sources


def _editable_scan_targets(
    source_dir: Path, relative_paths: frozenset[str]
) -> tuple[Path | None, list[Path]]:
    """Resolve an editable install's entry point and every file it can import.

    Returns the entry-point module path (``None`` when unresolved) and the source
    files importing it may execute: the module itself plus every file reachable
    from it. The entry point is frequently a submodule (``pkg.cli:main``) rather
    than the package root, so a module inside a package is scanned together with
    its top-level package, including parent initializers and siblings. A
    standalone module is scanned together with its import root, since that is
    where ``import <sibling>`` resolves.
    """
    resolved = _find_editable_module(source_dir, relative_paths)
    if resolved is None:
        return None, []
    relative, candidate = resolved
    # Strip the entire module-relative path, not just its basename: importing
    # pkg.sub.cli executes pkg/__init__.py before the nested module. This
    # also covers namespace packages, which need not have an __init__.py.
    parts = Path(relative).parts
    import_root = candidate.parents[len(parts) - 1]
    package_root = import_root / parts[0]
    if package_root.is_dir():
        reachable = _iter_scannable_sources(package_root)
    else:
        reachable = _iter_import_root_sources(import_root)
    targets = [candidate]
    targets.extend(path for path in reachable if path != candidate)
    return candidate, targets


def scan_plugin_entry_point(entry_point: object) -> PluginSecurityScan | None:
    """Scan an entry point's third-party distribution without importing it.

    Returns ``None`` only when the entry point belongs to gptme itself. That
    code is already covered by gptme's own review and test pipeline. A
    third-party entry point with no distribution metadata is returned as an
    unverified scan so callers fail closed instead of importing it.

    The returned scan records ``entry_point_scanned`` so callers can fail closed:
    a clean result only means something when the code that will be imported was
    actually inspected. A third-party distribution whose file list is unavailable
    (``files is None``, e.g. installers that omit ``RECORD``) or whose executable
    module or a selected sibling was skipped (over the size limit, unreadable)
    must not be reported as verified. Python can import some byte sequences its
    strict source reader cannot decode, so an unreadable sibling is not harmless.
    """
    # importlib.metadata.EntryPoint always has a ``dist`` attribute (it may be
    # None). Test doubles and other non-distribution objects omit it entirely;
    # those are not third-party installs, so there is nothing to scan.
    if not hasattr(entry_point, "dist"):
        return None
    distribution = entry_point.dist
    if distribution is None:
        return PluginSecurityScan(0, (), entry_point_scanned=False)

    name = str(getattr(distribution, "name", ""))
    if name.lower().replace("_", "-") == "gptme":
        return None

    # Missing RECORD is not a clean scan, but editable source metadata can
    # still resolve the module below. Keep the result unverified unless that
    # fallback actually inspects the entry point.
    files = getattr(distribution, "files", None) or ()

    entry_candidates = _entry_point_module_paths(entry_point)
    findings: list[PluginSecurityFinding] = []
    scanned_files = 0
    entry_point_scanned = False
    scan_complete = True
    for package_path in files:
        relative = Path(str(package_path))
        if relative.suffix.lower() not in _SCANNABLE_SUFFIXES:
            continue
        if any(
            part.lower() in _SKIP_PARTS or part.endswith(".dist-info")
            for part in relative.parts
        ):
            continue

        file_findings = _scan_source(
            Path(distribution.locate_file(package_path)), relative.as_posix()
        )
        if file_findings is None:
            scan_complete = False
            continue
        scanned_files += 1
        if relative.as_posix() in entry_candidates:
            entry_point_scanned = True
        findings.extend(file_findings)

    # Editable installs list only their editable shim in ``files``, so the
    # entry-point module never appears there. Scan it and the sibling modules it
    # can import from the install's source directory instead of failing closed on
    # the documented plugin workflow. A sibling holding a blocked pattern must be
    # caught here: the entry point imports it before any runtime check applies.
    if not entry_point_scanned:
        source_dir = _editable_source_dir(distribution)
        if source_dir is not None:
            module_path, targets = _editable_scan_targets(source_dir, entry_candidates)
            for candidate in targets:
                file_findings = _scan_source(candidate, candidate.as_posix())
                if file_findings is None:
                    scan_complete = False
                    continue
                scanned_files += 1
                findings.extend(file_findings)
                if candidate == module_path:
                    entry_point_scanned = True

    return PluginSecurityScan(
        scanned_files, tuple(findings), entry_point_scanned and scan_complete
    )
