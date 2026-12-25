"""Content scoring and extractive compression for auto-compacting.

Provides heuristic-based sentence scoring and extractive summarization
for compressing long messages while preserving high-value content.

Also provides relevance scoring for tool outputs (Phase 0 pre-pass):
score_tool_output_relevance() assigns each tool result a keep/drop score
based on age, error content, and whether any of its paths/commands appear
in later messages.  A low score + large size → eligible for pre-pass drop
before the Phase 2 truncation even fires.

PruneDecision is the per-message record emitted by the shadow/dry-run pass
(shadow_prune_stale_tool_outputs) so callers can analyse what Phase 0 would
have done without actually modifying the log.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ..base import ToolUse

if TYPE_CHECKING:
    from ...message import Message


@dataclass(frozen=True)
class PruneDecision:
    """Record of a Phase-0 keep/drop decision for one tool-output message.

    Fields
    ------
    idx:
        Position in the original log.
    decision:
        ``"keep"`` — message would be left unchanged.
        ``"drop"`` — message would be replaced by a short stub.
    score:
        Relevance score returned by :func:`score_tool_output_relevance`.
        ``None`` when the message was not eligible (too recent, non-tool, etc.)
        and is always kept without scoring.
    tokens:
        Original token count of the message.
    stub_tokens:
        Token count of the replacement stub (only meaningful when
        ``decision == "drop"``; 0 for kept messages).
    tokens_saved:
        ``tokens - stub_tokens`` when dropped, else 0.
    content_digest:
        First 8 hex characters of the SHA-256 of *normalized* original
        content (see :func:`normalize_for_digest`). Compare against later
        tool outputs after the same normalization to measure false-drop
        rate. A later ``read`` of the same payload matches even though the
        raw message includes a path label, cat -n line numbers, and code
        fences. Unnumbered output is left intact, so ``42 value`` does not
        collide with ``value``. Shell-formatted output (prompts, pytest,
        ``ls``) still will not match a later ``read`` of an underlying file
        — that is a remaining limit of this metric, not a content match.
    """

    idx: int
    decision: Literal["keep", "drop"]
    score: float | None
    tokens: int
    stub_tokens: int
    tokens_saved: int
    content_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "idx": self.idx,
            "decision": self.decision,
            "score": self.score,
            "tokens": self.tokens,
            "stub_tokens": self.stub_tokens,
            "tokens_saved": self.tokens_saved,
            "content_digest": self.content_digest,
        }

    @staticmethod
    def _digest(content: str) -> str:
        return hashlib.sha256(normalize_for_digest(content).encode()).hexdigest()[:8]


_FENCE_OPEN = re.compile(r"^(`{3,4})[^\n]*\n")
# gptme's read tool emits ``{line_no:>width}\t{line}`` (cat -n). Require a tab
# after the number — a space would hash ``42 value`` the same as ``value``.
_LINE_NUMBER_PREFIX = re.compile(r"(?m)^[ \t]*\d+\t")


def _strip_cat_n_prefixes(text: str) -> str:
    """Strip cat -n / read-tool line numbers only when the payload looks numbered.

    The pattern runs on read-tool output, not every tool result. A majority of
    non-empty lines must use a tab after the number; otherwise the text is
    returned unchanged so unnumbered payloads keep their leading digits.
    """
    lines = text.split("\n")
    nonempty = [line for line in lines if line]
    if not nonempty:
        return text
    numbered = sum(1 for line in nonempty if _LINE_NUMBER_PREFIX.match(line))
    if numbered * 2 < len(nonempty):
        return text
    return _LINE_NUMBER_PREFIX.sub("", text)


def normalize_for_digest(content: str) -> str:
    """Strip read-tool framing so a reread hashes like the original payload.

    gptme's ``read`` tool wraps file contents in a markdown fence (3 or 4
    backticks) with a path label and cat -n line numbers. Hashing the raw
    wrapper would miss that reread and understate false drops.

    Line numbers are stripped only when they look like cat -n (tab after the
    number, majority of lines). Unnumbered output such as ``42 value`` is
    left intact so it does not collide with ``value``.

    Remaining limit: shell-formatted output (prompts, pytest, ``ls`` columns)
    still will not match a later ``read`` of an underlying file. This digest
    is a same-payload check, not a path-identity check.
    """
    text = content.strip("\n")
    match = _FENCE_OPEN.match(text)
    if match:
        fence = match.group(1)
        rest = text[match.end() :]
        closing = f"\n{fence}"
        if rest.endswith(fence):
            text = rest.removesuffix(fence).removesuffix("\n")
        elif closing in rest:
            text = rest[: rest.rfind(closing)]
    first_line, sep, remainder = text.partition("\n")
    if (
        sep
        and first_line.startswith("[")
        and first_line.endswith("]")
        and "#" in first_line
    ):
        text = remainder
    return _strip_cat_n_prefixes(text)


# --- Enhanced Scoring Patterns (Issue #149) ---
# Semantic patterns for value-aware retention
# These patterns identify high-value content that should be preserved during compression
# Pre-compiled at module level for performance

# Decision patterns - highest value (+2.0)
_DECISION_PATTERNS = [
    re.compile(r"\bwe('ll| will) use\b", re.IGNORECASE),
    re.compile(r"\bdecided to\b", re.IGNORECASE),
    re.compile(r"\bgoing with\b", re.IGNORECASE),
    re.compile(r"\bchoosing\b", re.IGNORECASE),
    re.compile(r"\bsolution is\b", re.IGNORECASE),
    re.compile(r"\bapproach is\b", re.IGNORECASE),
    re.compile(r"\bwe chose\b", re.IGNORECASE),
]

# Conclusion patterns (+1.5)
_CONCLUSION_PATTERNS = [
    re.compile(r"\btherefore\b", re.IGNORECASE),
    re.compile(r"\bin summary\b", re.IGNORECASE),
    re.compile(r"\bthe result is\b", re.IGNORECASE),
    re.compile(r"\bthis means\b", re.IGNORECASE),
    re.compile(r"\bconfirmed that\b", re.IGNORECASE),
    re.compile(r"\bin conclusion\b", re.IGNORECASE),
    re.compile(r"\bkey finding\b", re.IGNORECASE),
]

# Commitment patterns (+1.5)
# NOTE: More specific patterns to reduce false positives from generic "i will" usage
_COMMITMENT_PATTERNS = [
    re.compile(r"\bi'll\b", re.IGNORECASE),  # Contraction is usually commitment
    re.compile(
        r"\bi will (implement|create|fix|add|update|write|build)\b", re.IGNORECASE
    ),
    re.compile(r"\bnext steps?:?", re.IGNORECASE),  # Colon optional
    re.compile(r"\baction items?:?", re.IGNORECASE),  # Colon optional
    re.compile(r"\btodo:", re.IGNORECASE),
    re.compile(r"\bwill implement\b", re.IGNORECASE),
    re.compile(r"\bplan to\b", re.IGNORECASE),
    re.compile(
        r"\bgoing to (implement|create|fix|add|update|write|build)\b", re.IGNORECASE
    ),
]

# Action result patterns (+1.0)
_ACTION_RESULT_PATTERNS = [
    re.compile(r"\bcreated file\b", re.IGNORECASE),
    re.compile(r"\bfixed\b", re.IGNORECASE),
    re.compile(r"\bupdated\b", re.IGNORECASE),
    re.compile(r"\bimplemented\b", re.IGNORECASE),
    re.compile(r"\bcompleted\b", re.IGNORECASE),
    re.compile(r"\bmerged\b", re.IGNORECASE),
]

# Reference patterns - content likely to be referenced later
# Unix paths: /path/to/file.ext, ~/path/to/file, /usr/bin/script (require >=2
# segments for rooted paths or ~/... so HTML closing tags like </div>, </think>,
# URL slashes //, and ratios like 5/10 do not match).
# Windows paths: C:\path\to\file.ext, C:/path/to/file (extension optional)
# Matches may end in '.', '/' or '\'; _find_absolute_paths() strips those.
_FILE_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_<:/\\])"
    r"(?:"
    r"~/(?:[a-zA-Z0-9_.-]+/)*[a-zA-Z0-9_.-]+"
    r"|/(?:[a-zA-Z0-9_.-]+/)+[a-zA-Z0-9_.-]+"
    r"|[A-Za-z]:[/\\][a-zA-Z0-9_\-./\\]+"
    r")"
)
# Relative paths the absolute/home/drive pattern misses, e.g. src/config.py.
# Requires at least one slash and a file extension so "and/or" does not match.
# Negative lookbehind avoids matching inside URLs (https://host/path/file.py).
_RELATIVE_FILE_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?:\./)?(?:[A-Za-z0-9_.-]+/)+\.?[A-Za-z0-9_.-]+\.[A-Za-z][A-Za-z0-9]{0,9}(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_-])"
)
_URL_PATTERN = re.compile(r'https?://[^\s<>"\')]+')
# Bare filenames such as data1.csv or README.md, so `cat data1.csv` output is
# protected when a later message names data1.csv. The stem must contain a
# letter and be at least two characters ("1.2", "e.g" don't match) and the
# extension must be a known file extension so Python/JS attribute accesses
# (self.n, msg.content, collections.abc) and pre-commit output (files...Passed)
# do not match.
_BARE_FILENAME_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./~\\-])[A-Za-z0-9_-]{2,120}(?:\.[A-Za-z0-9_-]{1,40}){0,3}\.[A-Za-z][A-Za-z0-9]{0,9}(?![A-Za-z0-9_/\\(-]|\.[A-Za-z0-9_-])"
)
# Well-known files without an extension. They are concrete files (unlike a
# bare working directory) so reads of an actively edited Makefile or
# Dockerfile stay protected.
_EXTENSIONLESS_FILENAMES: frozenset[str] = frozenset(
    {
        "Makefile",
        "GNUmakefile",
        "Dockerfile",
        "Containerfile",
        "Justfile",
        "justfile",
        "Procfile",
        "Gemfile",
        "Rakefile",
        "Vagrantfile",
        "Jenkinsfile",
        "Brewfile",
        "LICENSE",
        "CODEOWNERS",
        ".env",
        ".envrc",
        ".gitignore",
        ".gitattributes",
        ".dockerignore",
        ".editorconfig",
        ".bashrc",
        ".zshrc",
        ".profile",
    }
)
_EXTENSIONLESS_FILENAME_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./~\\-])((?:[A-Za-z0-9_.~-]+/)*(?:"
    + "|".join(
        re.escape(n) for n in sorted(_EXTENSIONLESS_FILENAMES, key=len, reverse=True)
    )
    + r"))(?![A-Za-z0-9_/\\-]|\.[A-Za-z0-9_-])"
)
_KNOWN_FILE_EXTENSIONS: frozenset[str] = frozenset(
    {
        # Code
        "py",
        "pyi",
        "pyx",
        "ts",
        "tsx",
        "js",
        "jsx",
        "mjs",
        "cjs",
        "rs",
        "go",
        "c",
        "h",
        "cc",
        "cpp",
        "cxx",
        "hpp",
        "hh",
        "java",
        "kt",
        "kts",
        "swift",
        "rb",
        "php",
        "pl",
        "pm",
        "lua",
        "r",
        "m",
        "mm",
        "cs",
        "fs",
        "scala",
        "clj",
        "cljs",
        "ex",
        "exs",
        "erl",
        "hs",
        "ml",
        "mli",
        "zig",
        "nim",
        "dart",
        "vue",
        "svelte",
        "astro",
        "sol",
        "v",
        "sv",
        "vhdl",
        "asm",
        "s",
        "el",
        "vim",
        # Shell & scripts
        "sh",
        "bash",
        "zsh",
        "fish",
        "ps1",
        "bat",
        "cmd",
        "awk",
        "sed",
        # Config, data & markup
        "json",
        "jsonl",
        "ndjson",
        "jsonc",
        "json5",
        "yaml",
        "yml",
        "toml",
        "ini",
        "cfg",
        "conf",
        "env",
        "properties",
        "xml",
        "xsd",
        "xsl",
        "plist",
        "html",
        "htm",
        "xhtml",
        "css",
        "scss",
        "sass",
        "less",
        "svg",
        "md",
        "mdx",
        "markdown",
        "rst",
        "txt",
        "adoc",
        "org",
        "tex",
        "bib",
        "csv",
        "tsv",
        "sql",
        "graphql",
        "gql",
        "proto",
        "avsc",
        "thrift",
        "tf",
        "tfvars",
        "hcl",
        "nix",
        "dhall",
        # Build, packaging & infra
        "lock",
        "cmake",
        "mk",
        "gradle",
        "podspec",
        "gemspec",
        "csproj",
        "sln",
        "dockerfile",
        "service",
        "timer",
        "socket",
        "target",
        "rules",
        "patch",
        "diff",
        "log",
        "out",
        "err",
        # Notebooks, binaries & docs
        "ipynb",
        "pdf",
        "png",
        "jpg",
        "jpeg",
        "gif",
        "webp",
        "ico",
        "bmp",
        "mp3",
        "mp4",
        "wav",
        "ogg",
        "webm",
        "zip",
        "tar",
        "gz",
        "tgz",
        "bz2",
        "xz",
        "zst",
        "whl",
        "deb",
        "rpm",
        "db",
        "sqlite",
        "sqlite3",
        "pkl",
        "parquet",
        "arrow",
        "wasm",
        "pem",
        "crt",
        "key",
        "pub",
        "xls",
        "xlsx",
        "doc",
        "docx",
        "pptx",
    }
)
_IGNORED_PATHS: frozenset[str] = frozenset(
    {
        "/dev/null",
        "/dev/stdin",
        "/dev/stdout",
        "/dev/stderr",
        "/dev/zero",
        "/dev/urandom",
        "/dev/random",
    }
)
_ERROR_INDICATOR_PATTERNS = [
    re.compile(r"\b(error|exception|traceback)\b", re.IGNORECASE),
    re.compile(r"\bfailed\b", re.IGNORECASE),
    re.compile(r"\bfailure\b", re.IGNORECASE),
]


def _score_semantic_importance(sentence: str) -> float:
    """
    Score sentence based on semantic content type.

    High-value content types:
    - Decisions: +2.0
    - Conclusions: +1.5
    - Commitments: +1.5
    - Action results: +1.0
    """
    score = 0.0

    # Decision patterns (highest value)
    # Patterns are pre-compiled with IGNORECASE, so no need to lowercase
    for pattern in _DECISION_PATTERNS:
        if pattern.search(sentence):
            score += 2.0
            break  # Don't double-count

    # Conclusion patterns
    for pattern in _CONCLUSION_PATTERNS:
        if pattern.search(sentence):
            score += 1.5
            break

    # Commitment patterns
    for pattern in _COMMITMENT_PATTERNS:
        if pattern.search(sentence):
            score += 1.5
            break

    # Action result patterns
    for pattern in _ACTION_RESULT_PATTERNS:
        if pattern.search(sentence):
            score += 1.0
            break

    return score


def _score_reference_potential(sentence: str) -> float:
    """
    Score sentence based on likelihood of being referenced later.

    High-reference content:
    - File paths (Unix and Windows): +1.0
    - URLs: +0.5
    - Error messages: +1.5
    """
    score = 0.0

    # File paths (Unix: /path/file.ext, ~/path, Windows: C:\path\file.ext)
    if _find_absolute_paths(sentence):
        score += 1.0

    # URLs
    if _URL_PATTERN.search(sentence):
        score += 0.5

    # Error indicators (pre-compiled with IGNORECASE)
    for pattern in _ERROR_INDICATOR_PATTERNS:
        if pattern.search(sentence):
            score += 1.5
            break

    return score


def extract_code_blocks(content: str) -> tuple[str, list[tuple[str, str]]]:
    """
    Extract code blocks from content, returning cleaned content and blocks.

    Args:
        content: Message content with potential code blocks

    Returns:
        Tuple of (content without code blocks, list of (marker, code block) tuples)
    """
    code_blocks: list[tuple[str, str]] = []
    code_block_pattern = r"```[\s\S]*?```"

    def replacer(match):
        marker = f"__CODE_BLOCK_{len(code_blocks)}__"
        code_blocks.append((marker, match.group(0)))
        return marker

    cleaned = re.sub(code_block_pattern, replacer, content)
    return cleaned, code_blocks


# Inline reasoning blocks (<think>…</think> / <thinking>…</thinking>). Their
# provider signature is computed over the exact bytes, so they must survive
# compression verbatim and be treated as opaque text.
_THINK_BLOCK_PATTERN = r"<think(?:ing)?>[\s\S]*?</think(?:ing)?>"


def extract_think_blocks(content: str) -> tuple[str, list[tuple[str, str]]]:
    """Extract inline reasoning blocks, returning cleaned content and blocks."""
    think_blocks: list[tuple[str, str]] = []

    def replacer(match):
        marker = f"__THINK_BLOCK_{len(think_blocks)}__"
        think_blocks.append((marker, match.group(0)))
        return marker

    cleaned = re.sub(_THINK_BLOCK_PATTERN, replacer, content)
    return cleaned, think_blocks


def score_sentence(sentence: str, position: int, total: int) -> float:
    """
    Score sentence importance using heuristics and semantic patterns.

    Higher scores for:
    - Sentences at beginning/end (positional bias)
    - Sentences with key terms
    - Shorter sentences (more information-dense)
    - Decisions, conclusions, and commitments (semantic patterns)
    - File paths, URLs, and error messages (reference potential)

    Args:
        sentence: The sentence to score
        position: Position in message (0-indexed)
        total: Total number of sentences

    Returns:
        Importance score (higher = more important)
    """
    score = 0.0

    # Positional bias: first and last sentences more important
    if position == 0:
        score += 2.0
    elif position == total - 1:
        score += 1.5
    elif position < 3:
        score += 1.0

    # Key term presence
    key_terms = [
        "error",
        "fail",
        "success",
        "complete",
        "implement",
        "fix",
        "bug",
        "issue",
        "result",
        "output",
        "TODO",
        "FIXME",
        "NOTE",
        "WARNING",
    ]
    lower_sentence = sentence.lower()
    for term in key_terms:
        if term.lower() in lower_sentence:
            score += 0.5

    # Length penalty: prefer shorter, denser sentences
    # But not too short (less than 10 chars is probably not useful)
    length = len(sentence)
    if length < 10:
        score -= 1.0
    elif length < 50:
        score += 0.3
    elif length > 200:
        score -= 0.2

    # Enhanced scoring: semantic importance and reference potential (Issue #149)
    # These patterns help preserve decisions, conclusions, file paths, etc.
    score += _score_semantic_importance(sentence)
    score += _score_reference_potential(sentence)

    return score


def compress_content(content: str, target_ratio: float = 0.7) -> str:
    """
    Compress content using extractive summarization.

    Preserves:
    - Code blocks (always kept)
    - Important sentences based on scoring
    - Overall structure

    Args:
        content: Content to compress
        target_ratio: Target length as ratio of original (0.7 = 30% reduction)

    Returns:
        Compressed content
    """
    # Extract and preserve code and reasoning blocks. Reasoning blocks are
    # opaque: rewriting them destroys the provider signature.
    cleaned, code_blocks = extract_code_blocks(content)
    cleaned, think_blocks = extract_think_blocks(cleaned)

    # Split into sentences (simple split on . ! ?)
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    if len(sentences) <= 3:
        # Too few sentences to compress meaningfully
        return content

    # Keep sentences that contain block markers (don't score them)
    marker_sentences = []
    scoreable_sentences = []
    for i, sent in enumerate(sentences):
        if "__CODE_BLOCK_" in sent or "__THINK_BLOCK_" in sent:
            marker_sentences.append((i, sent))
        else:
            scoreable_sentences.append((i, sent))

    # Score scoreable sentences
    scored = [
        (score_sentence(sent, i, len(sentences)), i, sent)
        for i, sent in scoreable_sentences
    ]

    # Sort by score (keep highest scoring)
    scored.sort(key=lambda x: x[0], reverse=True)

    # Select top sentences to meet target ratio (excluding marker sentences)
    target_count = max(2, int(len(scoreable_sentences) * target_ratio))
    selected = scored[:target_count]

    # Combine selected sentences with marker sentences and sort by original position
    all_selected = [(i, sent) for _, i, sent in selected] + marker_sentences
    all_selected.sort(key=lambda x: x[0])

    # Reconstruct compressed content
    compressed = " ".join(sent for _, sent in all_selected)

    # Restore code and reasoning blocks
    for marker, code_block in code_blocks:
        compressed = compressed.replace(marker, code_block)
    for marker, think_block in think_blocks:
        compressed = compressed.replace(marker, think_block)

    return compressed


# ---------------------------------------------------------------------------
# Phase-0 relevance scoring for tool outputs
# ---------------------------------------------------------------------------

# Minimum age (distance from the end of the log) before a tool output is even
# considered for the pre-pass.  Very recent results are always kept verbatim.
_PRUNE_MIN_AGE = 3

# Only references within the last N messages from the end of the log keep an
# otherwise stale tool output alive (active working set vs ancient history).
_REF_RECENCY_WINDOW = 12

# Non-file-read snapshot outputs (git/grep/ls/shell runs) older than this are
# stale even if a file mentioned in their header is still active in the session.
_SNAPSHOT_MAX_AGE = 15

# Ancient unresolved errors older than this with no active unmodified path
# reference are assumed abandoned/past (strictly > 20 so recent/medium-age
# errors always stay 5.0).
_ERROR_MAX_AGE = 30

# Cap per-message text scanned for references/headers so pathological 100KB
# tool dumps stay O(1) per message.
_HEADER_SCAN_CHARS = 800
_REF_MSG_SCAN_CHARS = 8000

# Patterns for distinguishing real tool execution errors from source code or
# passing logs that merely contain words like "error" or "exception".
_STDERR_CONTENT_RE = re.compile(r"```stderr\n(.*?)(?:```|\Z)", re.DOTALL)
_STDERR_ERROR_RE = re.compile(
    r"(?:"
    r"Traceback \(most recent call last\):"
    r"|(?:[A-Z][A-Za-z0-9_]*(?:Error|Exception)):"
    r"|\b(?:FATAL|CRITICAL|FAILED)\b"
    r"|^(?:ERROR|error(?:\[E\d+\])?|fatal|panic)\s*:"
    r"|npm ERR!"
    r"|command not found"
    r"|syntax error"
    r"|permission denied"
    r"|segmentation fault"
    r"|no such file or directory"
    r")",
    re.IGNORECASE | re.MULTILINE,
)
_ZERO_EXIT_RE = re.compile(
    r"(?:Exit code|Return code|exited with(?: status| code)?)\s*[:=]?\s*0\b",
    re.IGNORECASE,
)
_NONZERO_EXIT_RE = re.compile(
    r"(?:Exit code|Return code|exited with(?: status| code)?)\s*[:=]?\s*[1-9]\d*",
    re.IGNORECASE,
)
_DIRECT_ERROR_HEAD_RE = re.compile(
    r"^(?:"
    r"Error\b|ERROR\b|FATAL\b|Traceback \(most recent call last\):"
    r"|Patch failed\b|Command failed\b|Failed to\b|Failure\b|Exception\b"
    r"|panic:|fatal:\s|npm ERR!)",
    re.MULTILINE,
)
_LINE_ERROR_MARKER_RE = re.compile(
    r"(?m)^(?:"
    r"Traceback \(most recent call last\):"
    r"|(?:[A-Z][A-Za-z0-9_]*(?:Error|Exception)):\s"
    r"|(?:ERROR|FATAL|CRITICAL)(?:\s|:|\b)"
    r"|error(?:\[E\d+\])?:\s"
    r"|fatal:\s"
    r"|FAILED\s+"
    r"|={3,}\s*FAILURES\s*={3,}"
    r"|={3,}\s*ERRORS\s*={3,}"
    r"|E\s{3,}\S"
    r"|FAIL\t"
    r"|npm ERR!"
    r"|panic:\s"
    r"|Command failed\b"
    r"|Patch failed\b"
    r")"
)
_RAN_CMD_RE = re.compile(
    r"^Ran (?:allowlisted )?command:\s*(?:`([^`\n]+)`|\n```(?:bash|sh|shell)?\n(.*?)```)",
    re.DOTALL,
)
_FULL_FILE_READ_CMDS: frozenset[str] = frozenset({"cat", "nl", "bat"})
_PARTIAL_FILE_READ_CMDS: frozenset[str] = frozenset({"head", "tail", "sed"})
_FILE_READ_CMDS: frozenset[str] = _FULL_FILE_READ_CMDS | _PARTIAL_FILE_READ_CMDS
_FENCED_FILE_READ_RE = re.compile(
    r"^`{3,4}(?!(?:stdout|stderr|bash|sh|shell|text|output|json|yaml|toml|diff|python|ipython)\b)"
    r"([^\s`\n]+\.[A-Za-z][A-Za-z0-9]{0,9})\n"
)
_WRITE_CONFIRM_RE = re.compile(
    r"^(?:Saved to |Patched file |Patch successfully applied to |Appended to |Created file )`?([^\s`\n:]+)",
    re.MULTILINE,
)
_TOOL_WRITE_CALL_RE = re.compile(r"```(?:save|patch|append)\s+([^\s`\n]+)")
_TOOL_READ_CALL_RE = re.compile(r"```read\n([^\s`\n]+)")
_STRUCTURED_WRITE_CALL_RE = re.compile(
    r"@(?:save|patch|append)\([^)]*\):\s*\{[^}]*\"(?:path|filename)\"\s*:\s*\"([^\"]+)\""
)
_STRUCTURED_READ_CALL_RE = re.compile(
    r"@read\([^)]*\):\s*\{[^}]*\"(?:path|filename)\"\s*:\s*\"([^\"]+)\""
)
_PATCH_FAILED_RE = re.compile(r"Patch failed\b", re.IGNORECASE)
# A command that changes the persistent shell's working directory.
_CWD_CHANGE_RE = re.compile(r"(?:^|[;&|(]\s*)(?:cd|pushd|popd)(?:\s|$)")
_SHELL_PIPE_OR_CHAIN_RE = re.compile(r"[|;&]")
_HAS_FILE_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,9}$")

# Repeatable snapshot/check commands whose earlier output is superseded by a
# later invocation of the same normalized command.
_REPEATABLE_CMD_PREFIXES: frozenset[str] = frozenset(
    {
        "git status",
        "git diff",
        "git log",
        "git branch",
        "git show",
        "pytest",
        "ruff",
        "mypy",
        "pre-commit",
        "prek",
        "ls",
        "find",
        "tree",
        "rg",
        "grep",
        "gh pr",
        "gh issue",
        "gh run",
        "npm test",
        "npm run test",
        "cargo test",
        "jest",
        "vitest",
        "make test",
        "sed",
        "head",
        "tail",
    }
)


def _extract_ran_command(content: str) -> str | None:
    """Extract the shell command string from a gptme shell tool output header."""
    if not content.startswith(("Ran command:", "Ran allowlisted command:")):
        return None
    m = _RAN_CMD_RE.match(content[:1200])
    if not m:
        return None
    raw = (m.group(1) or m.group(2) or "").strip()
    if not raw:
        return None
    # Skip leading comment lines in multi-line bash snippets
    lines = [
        ln.strip()
        for ln in raw.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    return " ".join(lines) if lines else None


def _normalize_command_key(cmd: str) -> str | None:
    """Return a canonical supersession key for a shell command, or None.

    Preserves leading ``cd <dir> &&`` segments and command arguments so
    commands run in different directories or with different flags/targets
    (e.g. ``git diff --stat`` vs ``git diff HEAD~5 -- src/core.py``) never
    cross-supersede each other.
    """
    norm = " ".join(cmd.split())
    cd_prefix = ""
    if "&&" in norm:
        parts = [p.strip() for p in norm.split("&&")]
        if parts and parts[0].startswith("cd "):
            cd_prefix = parts[0] + " && "
            norm = " && ".join(parts[1:])
    for prefix in ("uv run ", "poetry run ", "python -m ", "python3 -m "):
        if norm.startswith(prefix):
            norm = norm[len(prefix) :].strip()
    tokens = norm.split()
    if not tokens:
        return None
    first1 = tokens[0]
    first2 = " ".join(tokens[:2]) if len(tokens) >= 2 else first1
    first3 = " ".join(tokens[:3]) if len(tokens) >= 3 else first2
    if (
        first3 in _REPEATABLE_CMD_PREFIXES
        or first2 in _REPEATABLE_CMD_PREFIXES
        or first1 in _REPEATABLE_CMD_PREFIXES
    ):
        return f"{cd_prefix}{norm}"[:160]
    return None


def _is_plain_file_read(content: str) -> bool:
    """True when ``content`` is a successful file read (``read``/``cat``/etc.)."""
    stripped = content.lstrip("\n")
    head = stripped[:600]
    cmd = _extract_ran_command(head)
    if cmd:
        first = cmd.split()[0]
        if first in _FILE_READ_CMDS:
            return True
    if _FENCED_FILE_READ_RE.match(head):
        return True
    return head.startswith("Contents of ")


def _is_tool_error(content: str) -> bool:
    """True when a tool output represents an actual tool/command/test error.

    Distinguishes real errors (non-zero exit, error-bearing stderr, tracebacks,
    test failures, direct ``Error:`` outputs) from:
    - file-read outputs whose source code merely contains identifiers like
      ``except Exception:`` or ``logger.error(...)``
    - benign informational ``stderr`` blocks (``curl`` progress bars, Python
      ``INFO`` logs, ``git fetch``/``worktree`` notices, compiler/test warnings).
    """
    n = len(content)
    head = content[:600]
    tail = content[-400:] if n > 600 else ""
    head_l = head.lower()
    tail_l = tail.lower()

    has_nonzero_exit = (
        ("exit" in head_l or "return code" in head_l)
        and bool(_NONZERO_EXIT_RE.search(head))
    ) or (
        bool(tail)
        and ("exit" in tail_l or "return code" in tail_l)
        and bool(_NONZERO_EXIT_RE.search(tail))
    )
    if has_nonzero_exit:
        return True

    has_zero_exit = (
        ("exit" in head_l or "return code" in head_l)
        and bool(_ZERO_EXIT_RE.search(head))
    ) or (
        bool(tail)
        and ("exit" in tail_l or "return code" in tail_l)
        and bool(_ZERO_EXIT_RE.search(tail))
    )

    stripped_head = head.lstrip("\n")[:300]
    if _DIRECT_ERROR_HEAD_RE.search(stripped_head):
        return True

    if "```stderr" in content and not has_zero_exit:
        sm = _STDERR_CONTENT_RE.search(content)
        if sm:
            stderr_body = sm.group(1)[:4000]
            if stderr_body.strip() and _STDERR_ERROR_RE.search(stderr_body):
                return True

    # Successful file reads (no non-zero exit, no error stderr, no error header)
    # are source/data content, not execution errors.
    if _is_plain_file_read(content):
        return False

    if has_zero_exit:
        return False

    # Scan bounded slice for line-level error markers (tracebacks / test failures
    # appear in the head or tail of output).
    if n <= 8000:
        return bool(_LINE_ERROR_MARKER_RE.search(content))
    return bool(
        _LINE_ERROR_MARKER_RE.search(content[:4000])
        or _LINE_ERROR_MARKER_RE.search(content[-4000:])
    )


def _find_absolute_paths(content: str) -> set[str]:
    """Return absolute, home and drive paths without trailing punctuation.

    Sentence-ending periods and trailing separators would otherwise prevent
    later reference matches. Stripping them here rather than in the pattern
    avoids quadratic backtracking on long runs of separators.
    """
    stripped = (match.rstrip("./\\") for match in _FILE_PATH_PATTERN.findall(content))
    # Drop matches that were only a "/", "~" or "X:\\" prefix.
    return {path for path in stripped if len(path) > 1 and not path.endswith(":")}


def _extract_file_paths(content: str) -> set[str]:
    """Return all file-path-like tokens found in content.

    Includes absolute Unix/Windows paths, relative paths such as
    ``src/config.py`` and bare filenames such as ``data1.csv`` so a later
    mention of that file still counts as a reference.
    """
    # Strip URLs first so URL path segments are not treated as local file paths.
    cleaned = _URL_PATTERN.sub(" ", content) if "://" in content else content

    bare_paths: set[str] = set()
    for candidate in _BARE_FILENAME_PATTERN.findall(cleaned):
        candidate = candidate.rstrip(".")
        if ".." in candidate:
            continue
        stem, dot, extension = candidate.rpartition(".")
        first_stem = stem.split(".", 1)[0]
        if (
            dot
            and len(first_stem) >= 2
            and any(char.isalpha() for char in first_stem)
            and extension.lower() in _KNOWN_FILE_EXTENSIONS
        ):
            bare_paths.add(candidate)

    abs_paths = {
        p
        for p in _find_absolute_paths(cleaned)
        if "//" not in p and p not in _IGNORED_PATHS
    }
    rel_paths = {
        p.rstrip(".")
        for p in _RELATIVE_FILE_PATH_PATTERN.findall(cleaned)
        if ".." not in p
    }
    bare_paths |= {
        p for p in _EXTENSIONLESS_FILENAME_PATTERN.findall(cleaned) if ".." not in p
    }
    return abs_paths | rel_paths | bare_paths


def _is_concrete_file_path(path: str) -> bool:
    """True when ``path`` refers to a concrete file (has a known extension or
    is a well-known extensionless file like ``Makefile``), not a bare working
    directory like ``~/Programming/gptme`` or a binary."""
    if _path_basename(path.rstrip("/")) in _EXTENSIONLESS_FILENAMES:
        return True
    m = _HAS_FILE_EXT_RE.search(path)
    if not m:
        return False
    ext = m.group(0)[1:].lower()
    return ext in _KNOWN_FILE_EXTENSIONS


# Generic filenames that commonly appear in multiple directories of a repo.
# Never collapse full/relative paths to basename-only keys for these so an
# edit/read of ``pkg_b/__init__.py`` does not falsely supersede ``pkg_a/__init__.py``.
_AMBIGUOUS_BASENAMES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "__main__.py",
        "conftest.py",
        "main.py",
        "main.go",
        "main.rs",
        "main.ts",
        "main.js",
        "lib.rs",
        "mod.rs",
        "index.js",
        "index.jsx",
        "index.ts",
        "index.tsx",
        "index.html",
        "index.css",
        "types.ts",
        "utils.py",
        "utils.ts",
        "config.py",
        "config.json",
        "config.yaml",
        "config.toml",
        "readme.md",
        "package.json",
        "pyproject.toml",
        "cargo.toml",
        "tsconfig.json",
    }
)
_FIRST_LINE_NUMBER_RE = re.compile(r"^[ \t]*(\d+)\t")
_FENCED_LINE_RANGE_RE = re.compile(
    r"\(lines\s+\d+-\d+(?:\s+of\s+\d+)?\)", re.IGNORECASE
)


def _canonical_path(path: str) -> str:
    """Return a normalized path key without collapsing directory prefixes."""
    clean = path.strip("`'\",;:()[]{}")
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def _path_basename(clean: str) -> str:
    """Return the final path component of an already-canonicalized path."""
    return clean.rsplit("/", 1)[-1] if "/" in clean else clean


def _path_keys(path: str) -> tuple[str, ...]:
    """Return canonical path + basename keys for matching references."""
    clean = _canonical_path(path)
    if not clean:
        return ()
    if "/" in clean:
        base = clean.rsplit("/", 1)[-1]
        if base and "." in base and base.lower() not in _AMBIGUOUS_BASENAMES:
            return (clean, base)
    return (clean,)


def _paths_refer_to_same_file(
    path_a: str, path_b: str, dir_paths_by_base: dict[str, set[str]]
) -> bool:
    """True when two canonical paths unambiguously refer to the same file.

    Prevents cross-directory supersession (e.g. ``pkg_a/models.py`` vs
    ``pkg_b/models.py``), while still matching exact paths, absolute-vs-relative
    suffix matches (``/repo/src/worker.py`` vs ``src/worker.py``), and a bare
    basename against an absolute path when that is the only directory-qualified
    path in the log sharing the basename.
    """
    if not path_a or not path_b:
        return False
    if path_a == path_b:
        return True
    has_dir_a = "/" in path_a
    has_dir_b = "/" in path_b
    if has_dir_a and has_dir_b:
        return path_a.endswith("/" + path_b) or path_b.endswith("/" + path_a)
    base_a = _path_basename(path_a)
    base_b = _path_basename(path_b)
    if base_a != base_b or base_a.lower() in _AMBIGUOUS_BASENAMES:
        return False
    # One side is a bare basename. Resolved against the same working directory,
    # ``models.py`` and ``pkg_b/models.py`` are different files, and the shell
    # may have changed directory in between, so only an absolute/home path can
    # match a bare basename (and only when it is the sole qualified path seen).
    qualified = path_a if has_dir_a else path_b
    if not qualified.startswith(("/", "~")):
        return False
    return len(dir_paths_by_base.get(base_a, ())) <= 1


def _fenced_read_is_full(content: str) -> bool:
    """False when a fenced read-tool output is a line-range slice or starts at line > 1."""
    lines = content.lstrip("\n").split("\n", 3)
    if lines and _FENCED_LINE_RANGE_RE.search(lines[0]):
        return False
    for ln in lines[1:]:
        if ln.startswith("[") and ln.endswith("]") and "#" in ln:
            continue
        m = _FIRST_LINE_NUMBER_RE.match(ln)
        if m:
            return int(m.group(1)) <= 1
        break
    return True


def _extract_read_subject_paths(
    msg: Message, prev: Message | None
) -> tuple[set[str], bool]:
    """Extract target file path(s) of a file-read output and whether it is a full read.

    Returns ``(paths, is_full_read)``. Partial/filtered reads (``sed -n``,
    ``head``, ``tail``, piped ``cat ... | grep``, or line-range ``read``)
    return ``is_full_read=False`` so a partial slice does not supersede a full
    read or a disjoint line range.
    """
    head = msg.content.lstrip("\n")[:600]
    paths: set[str] = set()
    m = _FENCED_FILE_READ_RE.match(head)
    if m:
        paths.add(m.group(1))
        return paths, _fenced_read_is_full(head)
    cmd = _extract_ran_command(head)
    if cmd:
        first = cmd.split()[0]
        if first in _FILE_READ_CMDS:
            # Extract paths only from the read command segment (before any pipe/;)
            first_seg = _SHELL_PIPE_OR_CHAIN_RE.split(cmd, maxsplit=1)[0]
            paths |= {
                p for p in _extract_file_paths(first_seg) if _is_concrete_file_path(p)
            }
            is_full = (
                first in _FULL_FILE_READ_CMDS
                and not _SHELL_PIPE_OR_CHAIN_RE.search(cmd)
            )
            return paths, is_full
    if head.startswith("Contents of "):
        first_line = head.split("\n", 1)[0]
        paths |= _extract_file_paths(first_line)
        return paths, True
    if prev is not None and prev.role == "assistant":
        # Only fall back to the preceding assistant message when this tool
        # output didn't name its file AND the assistant emitted a single read
        # call (multiple read blocks emit separate system results, so we must
        # not attribute all of them to the first result).
        prev_reads: set[str] = set()
        if "```read" in prev.content:
            for rm in _TOOL_READ_CALL_RE.finditer(prev.content[-1000:]):
                prev_reads.add(rm.group(1).strip())
        if "@read(" in prev.content:
            for rm in _STRUCTURED_READ_CALL_RE.finditer(prev.content[-2000:]):
                prev_reads.add(rm.group(1).strip())
        if len(prev_reads) == 1:
            return prev_reads, True
    return paths, False


def _extract_written_paths(msg: Message, prev: Message | None) -> set[str]:
    """Extract file path(s) modified by a write/patch/save tool result."""
    paths: set[str] = set()
    head = msg.content[:400]
    # Failed patch did NOT modify the file!
    if _PATCH_FAILED_RE.search(head):
        return paths
    for m in _WRITE_CONFIRM_RE.finditer(head):
        paths.add(m.group(1).strip("`'\",;:"))
    if paths:
        # Tool result explicitly named the modified file(s); do not attribute
        # unrelated write calls from a multi-tool assistant message.
        return paths
    if prev is not None and prev.role == "assistant":
        content = prev.content
        has_md_write = (
            "```save" in content or "```patch" in content or "```append" in content
        )
        has_struct_write = (
            "@save(" in content or "@patch(" in content or "@append(" in content
        )
        if (has_md_write or has_struct_write) and not _is_tool_error(msg.content):
            # Only attribute from the preceding assistant message when it
            # emitted a single tool call (a write), so a preceding shell/read
            # result in a multi-tool turn is not misattributed as a write.
            tool_uses = list(ToolUse.iter_from_content(content))
            if len(tool_uses) == 1 and tool_uses[0].tool in ("save", "patch", "append"):
                prev_writes: set[str] = set()
                if has_md_write:
                    for m in _TOOL_WRITE_CALL_RE.finditer(content):
                        prev_writes.add(m.group(1).strip("`'\",;:"))
                if has_struct_write:
                    for m in _STRUCTURED_WRITE_CALL_RE.finditer(content):
                        prev_writes.add(m.group(1).strip("`'\",;:"))
                if len(prev_writes) == 1:
                    return prev_writes
    return paths


@dataclass
class _LogScoringContext:
    """Precomputed per-log index for O(N) Phase-0 relevance scoring."""

    log_length: int
    # Highest message index where a concrete file path (or basename) was
    # referenced by a user/assistant message inside the recency window.
    last_ref_idx: dict[str, int]
    # Canonical full-read paths bucketed by basename -> {canonical_path: last_idx}.
    full_reads_by_base: dict[str, dict[str, int]]
    # Canonical written paths bucketed by basename -> {canonical_path: last_idx}.
    writes_by_base: dict[str, dict[str, int]]
    # All distinct directory-qualified canonical paths per basename (for disambiguation).
    dir_paths_by_base: dict[str, set[str]]
    # Highest message index where a repeatable command was executed.
    last_cmd_idx: dict[str, int]
    # Supersession key of the repeatable command run at each message index.
    # Keys of cwd-dependent commands carry the working-directory epoch.
    cmd_key_by_idx: dict[int, str]


def _record_dir_path(clean: str, dir_paths_by_base: dict[str, set[str]]) -> None:
    if "/" in clean:
        base = _path_basename(clean)
        if base:
            dir_paths_by_base.setdefault(base, set()).add(clean)


def _has_later_file_event(
    path: str,
    idx: int,
    events_by_base: dict[str, dict[str, int]],
    dir_paths_by_base: dict[str, set[str]],
) -> bool:
    """True if ``path`` has an unambiguous event strictly after ``idx``."""
    clean = _canonical_path(path)
    if not clean:
        return False
    base = _path_basename(clean)
    bucket = events_by_base.get(base)
    if not bucket:
        return False
    for other_clean, event_idx in bucket.items():
        if event_idx > idx and _paths_refer_to_same_file(
            clean, other_clean, dir_paths_by_base
        ):
            return True
    return False


def build_log_scoring_context(log: list[Message]) -> _LogScoringContext:
    """Precompute path-reference and supersession indices across ``log`` in O(N)."""
    log_length = len(log)
    ref_start = max(0, log_length - _REF_RECENCY_WINDOW)
    last_ref_idx: dict[str, int] = {}
    full_reads_by_base: dict[str, dict[str, int]] = {}
    writes_by_base: dict[str, dict[str, int]] = {}
    dir_paths_by_base: dict[str, set[str]] = {}
    last_cmd_idx: dict[str, int] = {}
    cmd_key_by_idx: dict[int, str] = {}
    # gptme's shell is persistent: a ``cd`` in one call changes where later
    # calls run, so the same command text before and after it is not the same
    # check. Bump an epoch on every directory change and key cwd-dependent
    # commands by it.
    cwd_epoch = 0

    for i, m in enumerate(log):
        if m.role in ("user", "assistant"):
            # Only references inside the recency window can protect a candidate.
            if i >= ref_start:
                text = (
                    m.content
                    if len(m.content) <= _REF_MSG_SCAN_CHARS
                    else m.content[:_REF_MSG_SCAN_CHARS]
                )
                for p in _extract_file_paths(text):
                    if not _is_concrete_file_path(p):
                        continue
                    clean = _canonical_path(p)
                    _record_dir_path(clean, dir_paths_by_base)
                    last_ref_idx[p] = i
                    for k in _path_keys(p):
                        last_ref_idx[k] = i
            continue

        prev = _previous_visible(log, i)
        # System / tool output message: extract structured read/write/command metadata
        # from the header only (O(1) per message instead of scanning 50KB bodies).
        read_paths, is_full_read = _extract_read_subject_paths(m, prev)
        for p in read_paths:
            clean = _canonical_path(p)
            if not clean:
                continue
            _record_dir_path(clean, dir_paths_by_base)
            if is_full_read:
                base = _path_basename(clean)
                full_reads_by_base.setdefault(base, {})[clean] = i

        written_paths = _extract_written_paths(m, prev)
        for p in written_paths:
            clean = _canonical_path(p)
            if not clean:
                continue
            _record_dir_path(clean, dir_paths_by_base)
            base = _path_basename(clean)
            writes_by_base.setdefault(base, {})[clean] = i

        cmd = _extract_ran_command(m.content[:1200])
        if cmd:
            cmd_key = _normalize_command_key(cmd)
            if cmd_key:
                if not cmd_key.startswith(("cd /", "cd ~")):
                    cmd_key = f"{cwd_epoch}:{cmd_key}"
                last_cmd_idx[cmd_key] = i
                cmd_key_by_idx[i] = cmd_key
            if _CWD_CHANGE_RE.search(cmd):
                cwd_epoch += 1

    return _LogScoringContext(
        log_length=log_length,
        last_ref_idx=last_ref_idx,
        full_reads_by_base=full_reads_by_base,
        writes_by_base=writes_by_base,
        dir_paths_by_base=dir_paths_by_base,
        last_cmd_idx=last_cmd_idx,
        cmd_key_by_idx=cmd_key_by_idx,
    )


def _previous_visible(log: list[Message], idx: int) -> Message | None:
    """The message before ``idx``, skipping UI-only notices between call and result."""
    return next((log[i] for i in range(idx - 1, -1, -1) if not log[i].ui_only), None)


def _head_and_tail(content: str) -> str:
    """Bounded scan window: shell output names its artifacts at either end
    (``Wrote report to ...``, a traceback's last frame)."""
    if len(content) <= 2 * _HEADER_SCAN_CHARS:
        return content
    return content[:_HEADER_SCAN_CHARS] + "\n" + content[-_HEADER_SCAN_CHARS:]


def _has_recent_ref(paths: set[str], idx: int, ctx: _LogScoringContext) -> bool:
    """True if any path in ``paths`` was referenced within ``_REF_RECENCY_WINDOW``."""
    recency_floor = max(idx + 1, ctx.log_length - _REF_RECENCY_WINDOW)
    for p in paths:
        if ctx.last_ref_idx.get(p, -1) >= recency_floor:
            return True
        for k in _path_keys(p):
            if ctx.last_ref_idx.get(k, -1) >= recency_floor:
                return True
    return False


def score_tool_output_relevance(
    msg: Message,
    idx: int,
    log: list[Message],
    *,
    _ctx: _LogScoringContext | None = None,
) -> float:
    """Score a tool-output message for 'still needed?'

    Returns a float in roughly [-2, 5].  Higher = more likely to be needed.
    Callers should keep anything >= a threshold (e.g. 1.0) and drop the rest.

    Eligibility guards (hard-coded):
    - Pinned messages always score max.
    - Messages within the last ``_PRUNE_MIN_AGE`` positions always score max.
    - Only ``role=="system"`` messages are scored (callers still must filter
      to actual tool outputs so instructions/knowledge are not pruned).
    - Superseded file reads (same file later fully re-read or modified),
      superseded repeatable shell commands, and resolved ``Patch failed`` dumps
      score low so stale snapshots are reclaimed even if the file is still active.
    - Genuine unresolved error/failure outputs score max (unless ancient and
      no longer referenced).
    - Tool outputs whose subject/header file paths were recently referenced by
      a later user/assistant message score max (non-file-read snapshots expire
      after ``_SNAPSHOT_MAX_AGE`` messages).

    Heuristics (for outputs that are not a hard keep):
    - Age penalty: -0.15 per position from the end (capped at -2.0)
    """
    if msg.role != "system":
        return 5.0  # non-tool messages: don't touch

    if msg.pinned:
        return 5.0

    ctx = _ctx if _ctx is not None else build_log_scoring_context(log)
    log_length = ctx.log_length
    distance_from_end = log_length - idx - 1

    if distance_from_end < _PRUNE_MIN_AGE:
        return 5.0  # too recent — always keep

    prev = _previous_visible(log, idx)
    age_score = 0.0 - min(distance_from_end * 0.15, 2.0)

    # 1. Superseded file read: same file was later fully re-read or modified.
    read_paths, _is_full_read = _extract_read_subject_paths(msg, prev)
    if read_paths:
        if all(
            _has_later_file_event(p, idx, ctx.full_reads_by_base, ctx.dir_paths_by_base)
            or _has_later_file_event(p, idx, ctx.writes_by_base, ctx.dir_paths_by_base)
            for p in read_paths
        ):
            return age_score

    # 2. Superseded repeatable shell command (e.g. git status/diff, pytest, lint,
    #    exact sed) run again later from the same working directory.
    cmd_key = ctx.cmd_key_by_idx.get(idx)
    if cmd_key and ctx.last_cmd_idx.get(cmd_key, -1) > idx:
        return age_score

    # 3. Resolved Patch failed error: target file was subsequently patched/saved.
    head = msg.content[:400]
    patch_failed = _PATCH_FAILED_RE.search(head)
    if patch_failed:
        # Only the failure line names the target; the dump after it is the
        # file's own contents, whose imports/paths are unrelated files.
        line_start = head.rfind("\n", 0, patch_failed.start()) + 1
        line_end = head.find("\n", patch_failed.end())
        failure_line = head[line_start : line_end if line_end != -1 else None]
        failed_targets: set[str] = {
            p for p in _extract_file_paths(failure_line) if _is_concrete_file_path(p)
        }
        if not failed_targets and prev is not None and prev.role == "assistant":
            prev_targets: set[str] = set()
            for m in _TOOL_WRITE_CALL_RE.finditer(prev.content):
                prev_targets.add(m.group(1).strip("`'\",;:"))
            if "@patch(" in prev.content or "@save(" in prev.content:
                for m in _STRUCTURED_WRITE_CALL_RE.finditer(prev.content):
                    prev_targets.add(m.group(1).strip("`'\",;:"))
            if len(prev_targets) == 1:
                failed_targets = prev_targets
        if failed_targets and any(
            _has_later_file_event(p, idx, ctx.writes_by_base, ctx.dir_paths_by_base)
            for p in failed_targets
        ):
            return age_score

    # 4. Fail-safe: genuine unresolved tool errors are kept unless ancient &
    #    either unreferenced or their referenced files were subsequently modified.
    if _is_tool_error(msg.content):
        if distance_from_end < _ERROR_MAX_AGE:
            return 5.0
        err_paths = {
            p
            for p in _extract_file_paths(_head_and_tail(msg.content))
            if _is_concrete_file_path(p)
        }
        unmodified_err_paths = {
            p
            for p in err_paths
            if not _has_later_file_event(
                p, idx, ctx.writes_by_base, ctx.dir_paths_by_base
            )
        }
        if unmodified_err_paths and _has_recent_ref(unmodified_err_paths, idx, ctx):
            return 5.0
        return age_score

    # 5. Active path reference check:
    #    - File reads are protected whenever their subject file is in the active
    #      recent working set.
    #    - Non-file-read snapshots (git/grep/shell runs) are only protected
    #      within _SNAPSHOT_MAX_AGE; older snapshots are stale even if a file
    #      they once mentioned is still being edited.
    if read_paths:
        if _has_recent_ref(read_paths, idx, ctx):
            return 5.0
        return age_score

    if distance_from_end < _SNAPSHOT_MAX_AGE:
        header_paths = {
            p
            for p in _extract_file_paths(_head_and_tail(msg.content))
            if _is_concrete_file_path(p)
        }
        if header_paths and _has_recent_ref(header_paths, idx, ctx):
            return 5.0

    # Age penalty: older = less relevant (capped)
    return age_score
