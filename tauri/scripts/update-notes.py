"""Print what is new in a release in a few sentences, on one line.

Usage: python3 tauri/scripts/update-notes.py < release_body.md

The desktop app shows this text when it offers the update.
"""

import re
import sys

MAX_SENTENCES = 3
MAX_CHARS = 400


def _cut(sentence: str) -> str:
    """The start of a sentence that alone is longer than MAX_CHARS."""
    return sentence[: MAX_CHARS - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def summarize(body: str) -> str:
    """The first sentences of the "## Summary" section, as plain text."""
    match = re.search(
        r"^## Summary\s*$(.*?)(?=^## |\Z)", body, re.MULTILINE | re.DOTALL
    )
    if not match:
        return ""
    sentences: list[str] = []
    for raw in match.group(1).splitlines():
        line = re.sub(r"^[-*•]\s+", "", raw.strip())
        # Skip headings, also those written as a bold line of their own.
        if (
            not line
            or line.startswith(("#", "```", "<"))
            or re.fullmatch(r"\*\*[^*]+\*\*", line)
        ):
            continue
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        line = re.sub(r"\*\*|`", "", line)
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            # The app updates itself; the commands for the CLI don't apply.
            if re.search(r"\b(uv tool|pipx|pip) (upgrade|install)\b", sentence):
                continue
            if len(" ".join([*sentences, sentence])) > MAX_CHARS:
                # A first sentence that is too long alone still says something.
                return " ".join(sentences) or _cut(sentence)
            sentences.append(sentence)
            if len(sentences) == MAX_SENTENCES:
                return " ".join(sentences)
    return " ".join(sentences)


if __name__ == "__main__":
    # Bytes: on the Windows runner, text mode is neither UTF-8 nor free of CR.
    sys.stdout.buffer.write(summarize(sys.stdin.buffer.read().decode()).encode())
