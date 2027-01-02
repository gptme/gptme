import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "tauri" / "scripts" / "update-notes.py"
BODY = """These are the release notes for gptme version v0.41.0.

## Summary

Mostly fixes since v0.40.2. `uv tool upgrade gptme` or `pipx upgrade gptme` gets it.

**In the desktop app**

 - **The window keeps its place – always.** See [the docs](https://gptme.org/docs).
 - A fourth sentence.

## Changes

 - feat: something (#1)
"""


def notes(body: str) -> str:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=body.encode(),
        capture_output=True,
        check=True,
    )
    return result.stdout.decode()


def test_takes_the_first_sentences_of_the_summary():
    assert notes(BODY) == (
        "Mostly fixes since v0.40.2. The window keeps its place – always. See the docs."
    )
    assert notes(BODY.replace("\n", "\r\n")) == notes(BODY)


def test_no_summary_gives_no_notes():
    assert notes("## Changes\n\n - feat: x\n") == ""


def test_a_first_sentence_longer_than_the_limit_is_cut_not_dropped():
    long_first = "word " * 90 + "end."
    result = notes(f"## Summary\n\n - {long_first} Second.\n\n## Changes\n")
    assert result.startswith("word word")
    assert result.endswith("…")
    assert 0 < len(result) <= 400
