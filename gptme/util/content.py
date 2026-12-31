import re
from bisect import bisect_right

_OPENING_TAG = re.compile(r"<([A-Za-z][\w.:-]*)(?=[\s>])")
_CLOSING_TAG = re.compile(r"</([A-Za-z][\w.:-]*)\s*>")


def is_message_command(content: str) -> bool:
    """
    Check if message content is a command (starts with / and first word has exactly one slash).

    Examples:
        /shell, /log, /python - these are commands (returns True)
        /path/to/file.md - this is a file path (returns False)

    Args:
        content: Message content to check

    Returns:
        True if content is a command, False otherwise
    """
    if not content or not content.startswith("/"):
        return False

    words = content.split()
    first_word = words[0] if words else ""
    return first_word.count("/") == 1


def _remove_tag_blocks(content: str) -> str:
    """
    Remove each ``<tag ...>...</tag>`` block, up to the first closing tag of that name.

    A tag that is never closed is left alone. One regex with a backreference would
    search to the end of the text for each of those, so the closing tags are
    collected once instead.
    """
    closing: dict[str, list[tuple[int, int]]] = {}
    for m in _CLOSING_TAG.finditer(content):
        closing.setdefault(m[1].lower(), []).append(m.span())

    kept = []
    pos = 0  # end of the last removed block
    tag_end = -1  # the first ">" after the opening tag's name
    for m in _OPENING_TAG.finditer(content):
        if m.start() < pos:
            continue
        if tag_end < m.end():
            tag_end = content.find(">", m.end())
            if tag_end == -1:
                break
        if content[tag_end - 1] == "/":  # self-closing
            continue
        spans = closing.get(m[1].lower(), [])
        i = bisect_right(spans, (tag_end, len(content)))
        if i < len(spans):
            kept.append(content[pos : m.start()])
            pos = spans[i][1]
    kept.append(content[pos:])
    return "".join(kept)


def extract_content_summary(content: str, max_words: int = 100) -> str:
    """
    Extract a summary from message content.

    Filters out tool usage blocks, XML tags, and technical artifacts, focusing on the main content.
    """
    # Remove code blocks with various backtick patterns (handles escaped and malformed ones)
    content = re.sub(r"`{3,4}[\s\S]*?`{3,4}", "", content)
    content = re.sub(r"` ` `[\s\S]*?` ` `", "", content)  # Handle spaced backticks

    # Remove inline code and single backticks that might be artifacts
    content = re.sub(r"`[^`\n]*`", "", content)

    # Remove matched XML-like tags (thinking, think, and any others)
    content = _remove_tag_blocks(content)

    # Remove standalone XML tags
    content = re.sub(r"<[^>]*>", "", content)

    # Remove shell command patterns that might be artifacts
    content = re.sub(r"\$\([^)]*\)", "", content)
    content = re.sub(r'EOF["\']?\)', "", content)

    # Clean up extra whitespace and newlines. This comes before the patterns that
    # start with \s*, which are very slow on a long run of whitespace.
    content = re.sub(r"\s+", " ", content)

    # Remove interrupted patterns from the end
    content = re.sub(
        r"\.\.\.?\s*\^\s*C\s+Interrupted\s*$", "", content, flags=re.IGNORECASE
    )
    content = re.sub(
        r"\s*\[?(interrupted|aborted|cancelled)\]?\s*$",
        "",
        content,
        flags=re.IGNORECASE,
    )

    # Remove common technical artifacts
    content = re.sub(r"\{[^}]*\}", "", content)  # Remove template-like content
    content = re.sub(r"[\[\](){}]", " ", content)  # Remove brackets and parens

    # Remove **bold** and __underline__ markers
    content = re.sub(r"(\*\*|__)(.*?)\1", r"\2", content)

    # Clean up and truncate
    words = content.strip().split()
    if len(words) > max_words:
        words = words[:max_words]
        return " ".join(words) + "..."

    return " ".join(words).strip()
