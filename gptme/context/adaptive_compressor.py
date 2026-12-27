"""Adaptive context compressor using task complexity analysis.

This module provides adaptive compression that adjusts compression ratios
based on task complexity. It integrates the task analyzer to classify tasks
and select appropriate compression strategies.

The compression uses extractive summarization that:
- Preserves code blocks (always kept)
- Scores sentences by importance (positional, key terms, length)
- Selects top sentences to meet target ratio
"""

import itertools
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .task_analyzer import (
    TaskClassification,
    TaskFeatures,
    classify_task,
    extract_features,
    select_compression_ratio,
)

logger = logging.getLogger(__name__)


@dataclass
class CompressionResult:
    """Result of adaptive compression operation.

    Attributes:
        original_content: Original context content
        compressed_content: Compressed context content
        compression_ratio: Actual compression ratio achieved
        task_classification: Classification of the task
        rationale: Explanation of compression decisions
    """

    original_content: str
    compressed_content: str
    compression_ratio: float
    task_classification: TaskClassification
    rationale: str

    @property
    def tokens_saved(self) -> int:
        """Estimate tokens saved by compression."""
        original_len = len(self.original_content)
        compressed_len = len(self.compressed_content)
        # Rough estimate: 4 chars per token
        return (original_len - compressed_len) // 4


def extract_code_blocks(content: str) -> tuple[str, list[tuple[str, str]]]:
    """
    Extract code blocks from content, returning cleaned content and blocks.

    Backtick blocks keep the previous non-greedy behaviour: a block starts at a
    ``` run and ends at the next ``` run. In addition, a line that is a valid
    CommonMark closing fence (same character, at least as long as the opening
    fence, nothing after it) also ends the block, even if a shorter ``` run
    appears earlier inside it. That keeps nested blocks such as a ````
    markdown block containing ``` python fences intact, and a closing fence of
    an inline block (``` preceded by prose on its line) is never mistaken for
    the start of a later block because it is consumed with its inline block.
    Tilde fences (~~~) at the start of a line are extracted the same way.

    Args:
        content: Message content with potential code blocks

    Returns:
        Tuple of (content without code blocks, list of (marker, code block) tuples)
    """
    # Reserve literals in prose and inside fences: restoration must never
    # substitute a marker embedded in an already restored block.
    reserved = set(re.findall(r"__CODE_BLOCK_[0-9]+__", content))
    markers = (
        marker
        for i in itertools.count()
        if (marker := f"__CODE_BLOCK_{i}__") not in reserved
    )

    code_blocks: list[tuple[str, str]] = []
    out: list[str] = []
    pos = 0
    while True:
        start = _find_next_fence_start(content, pos)
        if start is None:
            out.append(content[pos:])
            break
        end = _find_block_end(content, start)
        if end is None:
            # Unterminated fence: keep it as plain text
            out.append(content[pos : start + 3])
            pos = start + 3
            continue
        out.append(content[pos:start])
        marker = next(markers)
        code_blocks.append((marker, content[start:end]))
        out.append(marker)
        pos = end
    return "".join(out), code_blocks


def _line_bounds(content: str, idx: int) -> tuple[int, int]:
    """Return (start, end) of the line containing index ``idx`` (end excludes newline)."""
    ls = content.rfind("\n", 0, idx) + 1
    le = content.find("\n", idx)
    return ls, len(content) if le == -1 else le


def _find_next_fence_start(content: str, pos: int) -> int | None:
    """Find the next ``` run, or ~~~ line-starting fence, at or after ``pos``."""
    candidates = []
    b = content.find("```", pos)
    if b != -1:
        candidates.append(b)
    t = _TILDE_OPEN_RE.search(content, pos)
    if t is not None:
        candidates.append(t.start(1))
    return min(candidates) if candidates else None


def _opening_fence_run(content: str, start: int) -> tuple[str, bool]:
    """Return (fence run, is_line_start) for the fence at ``start``."""
    ch = content[start]
    end = start
    while end < len(content) and content[end] == ch:
        end += 1
    ls, _ = _line_bounds(content, start)
    prefix = content[ls:start]
    is_line_start = prefix.strip(" ") == "" and len(prefix) <= 3
    return content[start:end], is_line_start


def _find_block_end(content: str, start: int) -> int | None:
    """Return the end offset of the code block starting at ``start``, if closed."""
    fence, is_line_start = _opening_fence_run(content, start)
    if fence[0] == "`":
        nxt = content.find("```", start + len(fence))
        regex_end = None if nxt == -1 else nxt + 3
    else:
        regex_end = None

    # Look for a CommonMark closing fence line after the opening line. Only
    # meaningful when the opening fence starts its line.
    _, open_le = _line_bounds(content, start)
    closes_on_opening_line = regex_end is not None and regex_end <= open_le
    if is_line_start and not closes_on_opening_line:
        pos = open_le + 1
        while open_le < len(content) and pos <= len(content):
            ls = pos
            le = content.find("\n", ls)
            le = len(content) if le == -1 else le
            line = content[ls:le]
            if _is_fence_close(line, fence):
                # The closing fence line ends the block completely, even if it
                # is longer than the next ``` run found on it (e.g. ``` closed
                # by ``````); otherwise leftover fence characters would be
                # treated as a new fence and flip fence pairing afterwards.
                return le
            if le >= len(content):
                break
            pos = le + 1
    return regex_end


# Fenced code blocks (CommonMark-style): up to 3 spaces of indentation, then
# 3+ backticks or tildes. A closing fence uses the same character, is at least
# as long as the opening fence, and has nothing but whitespace after it, so a
# longer outer fence can contain shorter inner fences.
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*$")
_TILDE_OPEN_RE = re.compile(r"^ {0,3}(~{3,})", re.MULTILINE)


def _is_fence_close(line: str, fence: str) -> bool:
    """Whether the line closes a block opened with the given fence."""
    m = _FENCE_CLOSE_RE.match(line.rstrip("\r"))
    return m is not None and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence)


# A kept sentence that begins with a code block marker on its own line
_LINE_START_MARKER_RE = re.compile(r"[ \t]*__CODE_BLOCK_\d+__")


def _split_sentences(text: str) -> tuple[list[str], list[str]]:
    """Split text into sentences on ``.``/``!``/``?`` followed by whitespace.

    Returns the sentences and, for each sentence, the whitespace separator that
    preceded it (empty for the first sentence).
    """
    parts = re.split(r"(?<=[.!?])(\s+)", text)
    sentences = parts[0::2]
    separators = [""] + parts[1::2]
    return sentences, separators


def score_sentence(
    sentence: str,
    position: int,
    total: int,
    task_type: str = "mixed",
) -> float:
    """
    Score sentence importance using task-aware heuristics.

    Higher scores for:
    - Sentences at beginning/end (positional bias)
    - Sentences with key terms
    - Shorter sentences (more information-dense)
    - Task-relevant keywords

    Args:
        sentence: The sentence to score
        position: Position in message (0-indexed)
        total: Total number of sentences
        task_type: Task classification for context-aware scoring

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

    lower_sentence = sentence.lower()

    # Universal key terms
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
        "important",
        "critical",
        "must",
        "should",
    ]
    for term in key_terms:
        if term.lower() in lower_sentence:
            score += 0.5

    # Task-specific term boosting
    task_terms: dict[str, list[str]] = {
        "diagnostic": ["error", "exception", "traceback", "stack", "debug", "log"],
        "fix": ["fix", "bug", "patch", "correct", "resolve", "repair"],
        "implementation": [
            "design",
            "architecture",
            "interface",
            "pattern",
            "structure",
            "component",
        ],
        "exploration": ["explore", "investigate", "research", "understand", "analyze"],
    }
    if task_type in task_terms:
        for term in task_terms[task_type]:
            if term in lower_sentence:
                score += 0.3

    # Length penalty: prefer shorter, denser sentences
    # But not too short (less than 10 chars is probably not useful)
    length = len(sentence)
    if length < 10:
        score -= 1.0
    elif length < 50:
        score += 0.3
    elif length > 200:
        score -= 0.2

    return score


def extractive_compress(
    content: str,
    target_ratio: float = 0.7,
    task_type: str = "mixed",
) -> str:
    """
    Compress content using extractive summarization.

    Preserves:
    - Code blocks (always kept)
    - Important sentences based on scoring
    - Overall structure

    Args:
        content: Content to compress
        target_ratio: Target length as ratio of original (0.7 = 30% reduction)
        task_type: Task classification for context-aware compression

    Returns:
        Compressed content
    """
    # Extract and preserve code blocks
    cleaned, code_blocks = extract_code_blocks(content)

    # Split into sentences (simple split on . ! ?), remembering the whitespace
    # that separated them so kept neighbours can be rejoined as they were
    sentences, separators = _split_sentences(cleaned)
    if len(sentences) <= 3:
        # Too few sentences to compress meaningfully
        return content

    # Keep sentences that contain code block markers (don't score them)
    marker_sentences: list[tuple[int, str]] = []
    scoreable_sentences: list[tuple[int, str]] = []
    for i, sent in enumerate(sentences):
        if "__CODE_BLOCK_" in sent:
            marker_sentences.append((i, sent))
        else:
            scoreable_sentences.append((i, sent))

    # Score scoreable sentences
    scored = [
        (score_sentence(sent, i, len(sentences), task_type), i, sent)
        for i, sent in scoreable_sentences
    ]

    # Sort by score descending
    scored.sort(reverse=True)

    # Calculate how many sentences to keep
    original_scoreable_len = sum(len(sent) for _, sent in scoreable_sentences)
    code_block_len = sum(len(block) for _, block in code_blocks)
    marker_len = sum(len(sent) for _, sent in marker_sentences)

    # Target length minus code blocks and markers (those are always kept)
    available_len = (
        int((original_scoreable_len + code_block_len + marker_len) * target_ratio)
        - code_block_len
        - marker_len
    )
    available_len = max(available_len, 0)

    # Select top sentences up to target length. Skip sentences that do not fit
    # and keep considering lower-scored ones, so a single oversized sentence
    # does not drop all the prose that follows it.
    selected_indices: set[int] = set()
    current_len = 0
    for _score, idx, sent in scored:
        if current_len + len(sent) > available_len:
            continue
        selected_indices.add(idx)
        current_len += len(sent)

    # Reconstruct in original order
    # Combine marker sentences and selected scoreable sentences
    all_kept = list(marker_sentences)
    all_kept.extend(
        [(idx, sent) for idx, sent in scoreable_sentences if idx in selected_indices]
    )
    all_kept.sort(key=lambda x: x[0])  # Sort by original position

    # Join sentences: neighbours that were adjacent in the original keep their
    # original separator (e.g. a newline before a code block); otherwise fall
    # back to a single space, as before.
    pieces: list[str] = []
    prev_idx: int | None = None
    for idx, sent in all_kept:
        if prev_idx is not None:
            adjacent = idx == prev_idx + 1 and separators[idx]
            if adjacent:
                joiner = separators[idx]
            elif _LINE_START_MARKER_RE.match(sent) and "\n" in separators[idx]:
                # A line-starting code block must stay at the start of its line
                # even if the sentence(s) directly before it were dropped. Keep
                # its indentation too: the block's inner lines still have it.
                joiner = "\n" + separators[idx].rpartition("\n")[2]
            else:
                joiner = " "
            pieces.append(joiner)
        pieces.append(sent)
        prev_idx = idx
    compressed = "".join(pieces)

    # Restore code blocks
    for marker, block in code_blocks:
        compressed = compressed.replace(marker, block)

    return compressed


# Stand-in path for context entries that are content rather than usable paths
_CONTENT_ENTRY_PLACEHOLDER = "__context_content__"


class AdaptiveCompressor:
    """Adaptive context compressor using task analysis.

    This compressor analyzes task complexity to select appropriate
    compression ratios, providing aggressive compression for simple
    tasks and conservative compression for complex architectural work.

    Uses extractive summarization that:
    - Preserves all code blocks
    - Scores sentences by importance
    - Adapts scoring to task type

    Example:
        >>> compressor = AdaptiveCompressor()
        >>> result = compressor.compress(
        ...     prompt="Fix the counter increment bug in utils.py",
        ...     context_files=["utils.py", "tests/test_utils.py"]
        ... )
        >>> print(f"Task type: {result.task_classification.primary_type}")
        >>> print(f"Ratio: {result.compression_ratio:.2f}")
        >>> print(f"Tokens saved: {result.tokens_saved}")
    """

    def __init__(
        self,
        workspace_root: Path | None = None,
        enable_logging: bool = True,
    ):
        """Initialize adaptive compressor.

        Args:
            workspace_root: Root directory of workspace for context analysis
            enable_logging: Whether to log compression decisions
        """
        self.workspace_root = workspace_root or Path.cwd()
        self.enable_logging = enable_logging

    def compress(
        self,
        prompt: str,
        context_files: list[str] | None = None,
        current_context: list[str] | None = None,
    ) -> CompressionResult:
        """Compress context adaptively based on task analysis.

        Args:
            prompt: Task prompt/description
            context_files: List of context items (file paths or content strings).
                The count affects task classification; content is used for compression.
            current_context: Current conversation context

        Returns:
            CompressionResult with compressed content and metadata
        """
        # Extract task features
        # Note: workspace_paths is used for metrics (file count, directory spread)
        # even when context_files contains content strings rather than actual paths
        workspace_paths = (
            [self._context_entry_path(f) for f in context_files]
            if context_files
            else None
        )
        features = extract_features(
            prompt=prompt,
            workspace_files=workspace_paths,
            current_context=current_context,
        )

        # Classify task
        classification = classify_task(features)

        # Select compression ratio
        ratio = select_compression_ratio(classification, features)

        # Perform extractive compression
        compressed = self._compress_content(
            context_files or [],
            ratio,
            classification,
        )

        # Generate rationale
        rationale = self._generate_rationale(classification, features, ratio)

        if self.enable_logging:
            self._log_compression(classification, ratio, rationale)

        # Combine into single content string
        original = "\n\n".join(context_files or [])

        return CompressionResult(
            original_content=original,
            compressed_content=compressed,
            compression_ratio=ratio,
            task_classification=classification,
            rationale=rationale,
        )

    def _context_entry_path(self, entry: str) -> Path:
        """Map a context entry to a path for task-feature metrics.

        ``context_files`` may contain file paths or raw content strings. Content
        that cannot be a filesystem path (embedded NUL, a component longer than
        NAME_MAX, or a path the OS rejects) is mapped to a placeholder path
        under the workspace root, so it still counts as one context entry
        without touching the filesystem with an invalid path. The entry's text is still compressed
        as content either way.
        """
        if "\x00" not in entry:
            try:
                path = Path(entry)
                candidate = path if path.is_absolute() else self.workspace_root / path
                # Probe the filesystem so over-long paths fail here, not later
                candidate.exists()
                return candidate
            except (OSError, ValueError):
                pass
        return self.workspace_root / _CONTENT_ENTRY_PLACEHOLDER

    def _compress_content(
        self,
        content_pieces: list[str],
        ratio: float,
        classification: TaskClassification,
    ) -> str:
        """Compress content using extractive summarization.

        Uses sentence-level importance scoring with task-aware heuristics:
        - Code blocks are always preserved
        - Sentences scored by position, key terms, and length
        - Task type influences which terms are prioritized
        - Top sentences selected to meet target ratio

        Args:
            content_pieces: List of content strings to compress
            ratio: Target compression ratio
            classification: Task classification for context

        Returns:
            Compressed content string
        """
        combined = "\n\n".join(content_pieces)

        # Skip compression if content is too short (need enough for meaningful extraction)
        if len(combined) < 100:
            return combined

        # Apply extractive compression with task type awareness
        task_type = classification.primary_type
        compressed = extractive_compress(combined, ratio, task_type)

        # Ensure we didn't accidentally expand
        if len(compressed) > len(combined):
            return combined

        return compressed

    def _generate_rationale(
        self,
        classification: TaskClassification,
        features: TaskFeatures,
        ratio: float,
    ) -> str:
        """Generate human-readable rationale for compression decisions."""
        lines = [
            f"Task Type: {classification.primary_type}",
            f"Confidence: {classification.confidence:.2f}",
            f"Compression Ratio: {ratio:.2f}",
            "",
            "Key Factors:",
        ]

        if features.files_to_modify > 0:
            lines.append(f"- Files to modify: {features.files_to_modify}")

        if features.has_reference_impl:
            lines.append("- Reference implementation available")

        if features.import_depth > 2:
            lines.append(f"- Complex dependencies (depth: {features.import_depth})")

        lines.append("")
        lines.append("Compression Method: Extractive summarization")
        lines.append("- Code blocks preserved")
        lines.append("- Sentences scored by importance")
        lines.append(f"- Task-aware term boosting ({classification.primary_type})")

        lines.extend(["", classification.rationale])

        return "\n".join(lines)

    def _log_compression(
        self,
        classification: TaskClassification,
        ratio: float,
        rationale: str,
    ) -> None:
        """Log compression decision for debugging."""
        logger.info(
            f"Adaptive compression: type={classification.primary_type}, "
            f"ratio={ratio:.2f}, confidence={classification.confidence:.2f}"
        )
        logger.debug(f"Rationale:\n{rationale}")
