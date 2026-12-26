"""Put a short summary of the release notes into the updater's latest.json.

Usage: python3 tauri/scripts/latest-json-notes.py latest.json release_body.md

The desktop app shows this text when it offers the update. Notes that are
already in the manifest are kept.
"""

import json
import re
import sys
from pathlib import Path

MAX_SENTENCES = 3
MAX_CHARS = 400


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
                return " ".join(sentences)
            sentences.append(sentence)
            if len(sentences) == MAX_SENTENCES:
                return " ".join(sentences)
    return " ".join(sentences)


def main() -> None:
    manifest_path, body_path = Path(sys.argv[1]), Path(sys.argv[2])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    notes = summarize(body_path.read_text(encoding="utf-8"))
    if manifest.get("notes") or not notes:
        print("latest.json left as it is")
        return
    manifest["notes"] = notes
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Notes: {notes}")


if __name__ == "__main__":
    main()
