"""Find conversations by what was said in them.

Newest conversations first, bounded in time, and resumable: a search that runs
out of time says where it stopped, so the caller can offer to look further back.
"""

import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..message import Message
from ..util.redact import redact_secret_values_from_output, redact_secrets_from_text
from .conversations import ConversationMeta
from .manager import LogManager

logger = logging.getLogger(__name__)

_EXCERPT_CHARS = 160

# What a log holds verbatim: printable ASCII, except the characters JSON escapes.
_NOT_VERBATIM = re.compile(r"[^ !#-\[\]-~]+")
# The only other characters that lowercase to an ASCII letter ("i" and "k").
_FOLD_TO_ASCII = (b"\xc4\xb0", b"\xe2\x84\xaa", b"\\u0130", b"\\u212a")


@dataclass(frozen=True)
class TextHit:
    """The first message of a conversation that contains the query."""

    conversation: ConversationMeta
    message_index: int  # 0-based position in the log, hidden messages included
    role: str
    before: str
    match: str
    after: str


@dataclass
class TextSearch:
    hits: list[TextHit] = field(default_factory=list)
    searched: int = 0
    # The last conversation looked at, when older ones are left.
    stopped_at: ConversationMeta | None = None


def matching_messages(
    messages: Iterable[Message], query: str, system: bool = False
) -> list[tuple[int, Message]]:
    """Messages that contain the query (any case), with their log positions."""
    if not query.strip():
        return []
    needle = query.lower()
    matching = []
    for i, msg in enumerate(messages):
        if msg.role == "system" and not system:
            continue
        if not isinstance(msg.content, str):
            logger.warning(
                f"Skipping message with non-string content: {type(msg.content).__name__}"
            )
            continue
        if needle in msg.content.lower():
            matching.append((i, msg))
    return matching


def _may_contain(path: Path, needle: str) -> bool:
    """Whether a log can contain the lowercase needle, from its raw bytes.

    Never wrong about a log that gptme wrote when it says no, and far cheaper
    than parsing each one.
    """
    # A compacted conversation shows a view, not conversation.jsonl.
    if (path.parent / "views" / ".current").exists():
        return True
    raw = path.read_bytes().lower()
    parts = _NOT_VERBATIM.split(needle)
    return all(part.encode("ascii") in raw for part in parts) or any(
        char in raw for char in _FOLD_TO_ASCII
    )


# What str.splitlines() splits on, so the line found here is the one it yields.
_LINE_BREAKS = frozenset("\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")


def _excerpt(content: str, query: str) -> tuple[str, str, str] | None:
    """The line around the first match, as (before, match, after)."""
    needle = query.lower()
    for line in content.splitlines():
        start = line.lower().find(needle)
        if start < 0:
            continue
        if len(line.lower()) != len(line):
            # Lowercasing changed the length (Turkish dotted I), so the offsets
            # do not fit the original line. Use the unmarked window below.
            break
        end = start + len(needle)
        left = max(0, start - _EXCERPT_CHARS // 3)
        right = min(len(line), max(end, left + _EXCERPT_CHARS))
        before = ("…" if left else "") + line[left:start]
        after = line[end:right] + ("…" if right < len(line) else "")
        return before.lstrip(), line[start:end], after.rstrip()
    found = content.lower().find(needle)
    if found < 0:
        return None
    # A spanning query or changed lowercase offsets: show a window on the line
    # it starts on, unmarked, but still centred around the searched words.
    # Lowercasing can change a character's length (Turkish dotted I), so walk to
    # the match in lowercase offsets rather than indexing the original.
    offset = line_start = 0
    for i, char in enumerate(content):
        if offset >= found:
            break
        if char in _LINE_BREAKS:
            line_start = i + 1
        offset += len(char.lower())
    line = content[line_start:].splitlines()[0]
    start = i - line_start
    left = max(0, start - _EXCERPT_CHARS // 3)
    right = min(len(line), left + _EXCERPT_CHARS)
    window = ("…" if left else "") + line[left:right].strip()
    return window + ("…" if right < len(line) else ""), "", ""


def _first_hit(conv: ConversationMeta, query: str) -> TextHit | None:
    path = Path(conv.path)
    if not _may_contain(path, query.lower()):
        return None
    # Not .full_log, which `chats search` reads: after a compaction the page shows
    # the summary and what came after it, and message_index is a place on the page.
    log = LogManager.load(path, lock=False).log
    for index, msg in matching_messages(log, query):
        if msg.hide:
            continue
        # Redact the whole message before cutting: half a key is still a key, and
        # a match inside a secret must not confirm a guess.
        text, _ = redact_secret_values_from_output(
            redact_secrets_from_text(msg.content)
        )
        excerpt = _excerpt(text, query)
        if excerpt:
            return TextHit(conv, index, msg.role, *excerpt)
    return None


def search_text(
    conversations: Iterable[ConversationMeta],
    query: str,
    *,
    limit: int = 20,
    timeout: float | None = None,
) -> TextSearch:
    """Search the messages of ``conversations``, in the order given.

    Stops after ``limit`` hits or ``timeout`` seconds, and always looks at one
    conversation at least, so resuming from ``stopped_at`` makes progress.
    """
    result = TextSearch()
    if not query.strip():
        return result
    deadline = None if timeout is None else time.monotonic() + timeout
    last: ConversationMeta | None = None
    for conv in conversations:
        if last and (
            len(result.hits) >= limit
            or (deadline is not None and time.monotonic() >= deadline)
        ):
            result.stopped_at = last
            break
        last = conv
        result.searched += 1
        try:
            hit = _first_hit(conv, query)
        except (OSError, ValueError) as e:
            # Deleted, unreadable or broken: the others still count.
            logger.warning("Not searching conversation %s: %s", conv.id, e)
            continue
        if hit:
            result.hits.append(hit)
    return result
