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
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ...context.adaptive_compressor import extract_code_blocks

if TYPE_CHECKING:
    from collections.abc import Iterable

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
# Unix paths: /path/to/file.ext, ~/path/to/file, /usr/bin/script (extension optional)
# Windows paths: C:\path\to\file.ext, C:/path/to/file (extension optional)
# Matches may end in '.', '/' or '\'; _find_absolute_paths() strips those.
_FILE_PATH_PATTERN = re.compile(
    r"(?:[/~][a-zA-Z0-9_\-./]+(?:\.[a-zA-Z0-9]+)?|[A-Za-z]:[/\\][a-zA-Z0-9_\-./\\]+(?:\.[a-zA-Z0-9]+)?)"
)
# Relative paths the absolute/home/drive pattern misses, e.g. src/config.py.
# Requires at least one slash and a file extension so "and/or" does not match.
# Negative lookbehind avoids matching inside URLs (https://host/path/file.py).
_RELATIVE_FILE_PATH_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:\./)?(?:[A-Za-z0-9_.-]+/)+\.?[A-Za-z0-9_.-]+\.[A-Za-z0-9]+"
)
_URL_PATTERN = re.compile(r'https?://[^\s<>"\')]+')
# Bare filenames such as data1.csv or README.md, so `cat data1.csv` output is
# protected when a later message names data1.csv. The stem must contain a
# letter and be at least two characters ("1.2", "e.g" don't match) and the
# extension must start with a letter ("v1.2", "python3.11" don't match).
_BARE_FILENAME_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_./~\\-])[A-Za-z0-9_-][A-Za-z0-9_.-]{1,254}"
    r"(?![A-Za-z0-9_./\\(-])"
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


# The pointers to the full text that the engine appended to a compressed message
# (see create_master_context_reference). Only whole ones at the very end count:
# an answer can also quote one.
_RECOVERY_REFERENCES_RE = re.compile(
    r"(?:\n\n\[Content truncated - \d+ tokens\]\nMaster context: [^\n]+"
    r"(?:\nPreview: [^\n]*)?\nTo recover: [^\n]+)+\Z"
)

# Whitespace between two sentences, or before a list item: items often have no
# full stop, and a whole list must not count as one sentence.
_SENTENCE_GAP_RE = re.compile(
    r"((?<=[.!?])\s+|\n\s{0,80}(?=(?:[-*+]|\d{1,9}[.)])[ \t]))"
)

# An indented list item: the gap before it, joined with its marker.
_NESTED_ITEM_RE = re.compile(r"\n(?:[ ]{2,}|[ ]*\t[ \t]*)(?:[-*+]|\d{1,9}[.)])(?:\s|$)")

_LIST_ITEM_RE = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])(?:\s|$)")

# The number of an ordered-list item, alone on its line.
_LIST_NUMBER_RE = re.compile(r"(?:^|\n)[ \t]*\d+\.$")


def _split_sentences(text: str) -> tuple[list[str], list[str]]:
    """Split text into sentences and list items, with the whitespace before each.

    A list item stays whole, with its number, all its sentences and the indented
    items below it: a part alone would seem to belong to another item.
    """
    parts = _SENTENCE_GAP_RE.split(text)
    sentences = [parts[0]]
    separators = [""]
    for separator, sentence in zip(parts[1::2], parts[2::2]):
        starts_item = "\n" in separator and _LIST_ITEM_RE.match(sentence)
        continues_item = (
            not starts_item
            and _LIST_ITEM_RE.match(sentences[-1])
            # A sentence on the same line is part of the item; one on a new line
            # only if indented. Otherwise all the text after a single list line
            # would become one long item that compression never shortens.
            and ("\n" not in separator or separator.endswith(("  ", "\t")))
        )
        if (
            continues_item
            or _LIST_NUMBER_RE.search(sentences[-1])
            or _NESTED_ITEM_RE.search(separator + sentence[:12])
        ):
            sentences[-1] += separator + sentence
        else:
            sentences.append(sentence)
            separators.append(separator)
    return sentences, separators


def _join_kept(kept: list[tuple[int, str]], separators: list[str]) -> str:
    """Join the kept sentences with the line and paragraph breaks between them."""
    pieces: list[str] = []
    prev = -1
    for i, sentence in kept:
        if pieces:
            separator = separators[i]
            breaks = max(sep.count("\n") for sep in separators[prev + 1 : i + 1])
            if separator.count("\n") < breaks:
                # The break came before a dropped sentence; keep the indentation
                # of this one if it starts a line itself.
                _, newline, indent = separator.rpartition("\n")
                separator = "\n" * breaks + (indent if newline else "")
            pieces.append(separator)
        pieces.append(sentence)
        prev = i
    return "".join(pieces)


def compress_content(content: str, target_ratio: float = 0.7) -> str:
    """
    Compress content using extractive summarization.

    Preserves:
    - Code blocks (always kept)
    - Important sentences based on scoring
    - Line breaks, paragraphs and list numbers
    - The pointer to the full text left by an earlier compression

    Args:
        content: Content to compress
        target_ratio: Target length as ratio of original (0.7 = 30% reduction)

    Returns:
        Compressed content
    """
    # A message compressed before ends with the pointer to its full text. Scoring
    # could drop it, and then the removed sentences could not be found again.
    match = _RECOVERY_REFERENCES_RE.search(content)
    reference = match.group() if match else ""
    body = content.removesuffix(reference)

    # Extract and preserve code and reasoning blocks. Reasoning blocks are
    # opaque: rewriting them destroys the provider signature.
    cleaned, code_blocks = extract_code_blocks(body)
    cleaned, think_blocks = extract_think_blocks(cleaned)

    # Split into sentences (simple split on . ! ?)
    sentences, separators = _split_sentences(cleaned)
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
    compressed = _join_kept(all_selected, separators)

    # Restore reasoning blocks first: they were extracted last, so they can
    # contain the marker of a code block.
    for marker, think_block in think_blocks:
        compressed = compressed.replace(marker, think_block)
    for marker, code_block in code_blocks:
        compressed = compressed.replace(marker, code_block)

    return compressed + reference


# ---------------------------------------------------------------------------
# Phase-0 relevance scoring for tool outputs
# ---------------------------------------------------------------------------

# Minimum age (distance from the end of the log) before a tool output is even
# considered for the pre-pass.  Very recent results are always kept verbatim.
_PRUNE_MIN_AGE = 3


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
    bare_paths = set()
    for candidate in _BARE_FILENAME_PATTERN.findall(content):
        candidate = candidate.rstrip(".")
        stem, dot, extension = candidate.rpartition(".")
        first_stem = stem.split(".", 1)[0]
        if (
            dot
            and len(first_stem) >= 2
            and any(char.isalpha() for char in first_stem)
            and 1 <= len(extension) <= 10
            and extension[0].isalpha()
            and extension.isalnum()
        ):
            bare_paths.add(candidate)
    return (
        _find_absolute_paths(content)
        | set(_RELATIVE_FILE_PATH_PATTERN.findall(content))
        | bare_paths
    )


# Maximal run of characters that can appear in any path returned by
# _extract_file_paths(). Since no extracted path contains whitespace or
# newlines, `p in "\n".join(later)` holds iff `p` is a substring of some
# maximal run in a later message.
_PATH_RUN_PATTERN = re.compile(r"[A-Za-z0-9_\-./~:\\]+")

# 1-entry cache so back-to-back callers on the same log (should_auto_compact ->
# shadow_prune_stale_tool_outputs -> prune_stale_tool_outputs) reuse the scores
# without retaining references to message content strings.
_LAST_SCORES_CACHE: tuple[bytes, frozenset[int], dict[int, float]] | None = None


def _log_scoring_digest(log: list[Message]) -> bytes:
    """Content digest of the fields that affect relevance scoring."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{len(log)}\0".encode())
    for msg in log:
        # Length-prefix every field so content containing NUL bytes cannot
        # shift a message boundary and collide with a different log.
        role = msg.role.encode()
        content = msg.content.encode("utf-8", errors="surrogatepass")
        h.update(f"{len(role)}\0".encode())
        h.update(role)
        h.update(b"\x01" if msg.pinned else b"\x00")
        h.update(f"{len(content)}\0".encode())
        h.update(content)
    return h.digest()


def _last_seen_path_indices(
    log: list[Message],
    all_paths: set[str],
    min_idx: int,
) -> dict[str, int]:
    """Find for every path in ``all_paths`` the last message index > ``min_idx`` containing it.

    Uses an Aho-Corasick automaton over ``all_paths`` in a single reverse pass
    over unique path-character runs so the scan is linear in total text length
    instead of quadratic in the number of messages and paths.
    """
    goto: list[dict[str, int]] = [{}]
    out: list[list[str]] = [[]]

    for path in all_paths:
        state = 0
        for ch in path:
            nxt = goto[state].get(ch)
            if nxt is None:
                nxt = len(goto)
                goto[state][ch] = nxt
                goto.append({})
                out.append([])
            state = nxt
        out[state].append(path)

    fail = [0] * len(goto)
    queue: deque[int] = deque(goto[0].values())
    while queue:
        r = queue.popleft()
        for ch, u in goto[r].items():
            queue.append(u)
            f = fail[r]
            while f and ch not in goto[f]:
                f = fail[f]
            fail[u] = goto[f].get(ch, 0)
            if out[fail[u]]:
                out[u].extend(out[fail[u]])

    last_seen: dict[str, int] = {}
    seen_runs: set[str] = set()
    remaining = len(all_paths)

    for j in range(len(log) - 1, min_idx, -1):
        if remaining == 0:
            break
        for run in _PATH_RUN_PATTERN.findall(log[j].content):
            if run in seen_runs:
                continue
            seen_runs.add(run)
            state = 0
            for ch in run:
                while state and ch not in goto[state]:
                    state = fail[state]
                state = goto[state].get(ch, 0)
                if out[state]:
                    for path in out[state]:
                        if path not in last_seen:
                            last_seen[path] = j
                            remaining -= 1

    return last_seen


def score_tool_outputs_relevance(
    log: list[Message],
    indices: Iterable[int] | None = None,
) -> dict[int, float]:
    """Batch-score tool-output messages in a single pass over ``log``.

    Returns ``{idx: score}`` with the exact same values as calling
    :func:`score_tool_output_relevance` for each ``idx``.
    """
    global _LAST_SCORES_CACHE

    log_length = len(log)
    target_indices = (
        frozenset(range(log_length)) if indices is None else frozenset(indices)
    )
    if not target_indices:
        return {}

    digest = _log_scoring_digest(log)
    # Read the shared slot once: server conversations run in separate threads
    # and another one may replace the entry between the check and the copy.
    cached = _LAST_SCORES_CACHE
    if cached is not None and cached[0] == digest and cached[1] == target_indices:
        return dict(cached[2])

    scores: dict[int, float] = {}
    pending: dict[int, set[str]] = {}

    for idx in sorted(target_indices):
        msg = log[idx]
        if msg.role != "system" or msg.pinned:
            scores[idx] = 5.0
            continue

        distance_from_end = log_length - idx - 1
        if distance_from_end < _PRUNE_MIN_AGE:
            scores[idx] = 5.0
            continue

        if any(pattern.search(msg.content) for pattern in _ERROR_INDICATOR_PATTERNS):
            scores[idx] = 5.0
            continue

        own_paths = _extract_file_paths(msg.content)
        if not own_paths:
            scores[idx] = 0.0 - min(distance_from_end * 0.15, 2.0)
            continue

        pending[idx] = own_paths

    if pending:
        all_paths: set[str] = set()
        for paths in pending.values():
            all_paths |= paths
        last_seen = _last_seen_path_indices(log, all_paths, min(pending))
        for idx, own_paths in pending.items():
            if any(last_seen.get(p, -1) > idx for p in own_paths):
                scores[idx] = 5.0
            else:
                distance_from_end = log_length - idx - 1
                scores[idx] = 0.0 - min(distance_from_end * 0.15, 2.0)

    _LAST_SCORES_CACHE = (digest, target_indices, dict(scores))
    return scores


def score_tool_output_relevance(
    msg: Message,
    idx: int,
    log: list[Message],
) -> float:
    """Score a tool-output message for 'still needed?'

    Returns a float in roughly [0, 5].  Higher = more likely to be needed.
    Callers should keep anything >= a threshold (e.g. 1.0) and drop the rest.

    Eligibility guards (hard-coded):
    - Pinned messages always score max.
    - Messages within the last ``_PRUNE_MIN_AGE`` positions always score max.
    - Only ``role=="system"`` messages are scored (callers still must filter
      to actual tool outputs so instructions/knowledge are not pruned).
    - Error/failure content always scores max (age must not override this).
    - File paths still referenced by a later message always score max.

    Heuristics (additive, for outputs that are not a hard keep):
    - Age penalty: -0.15 per position from the end (capped at -2.0)
    """
    if msg.role != "system":
        return 5.0  # non-tool messages: don't touch

    if msg.pinned:
        return 5.0

    log_length = len(log)
    distance_from_end = log_length - idx - 1

    if distance_from_end < _PRUNE_MIN_AGE:
        return 5.0  # too recent — always keep

    # Fail-safe: errors and still-referenced paths are always kept. An additive
    # boost is not enough — the age cap of -2.0 would otherwise drop an
    # unreferenced error (2.0 - 2.0 = 0.0) below the prune threshold.
    for pattern in _ERROR_INDICATOR_PATTERNS:
        if pattern.search(msg.content):
            return 5.0

    own_paths = _extract_file_paths(msg.content)
    if own_paths:
        later_content = "\n".join(m.content for m in log[idx + 1 :])
        if any(p in later_content for p in own_paths):
            return 5.0

    # Age penalty: older = less relevant (capped)
    return 0.0 - min(distance_from_end * 0.15, 2.0)
