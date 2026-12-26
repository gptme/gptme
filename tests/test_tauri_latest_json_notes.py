import json
import runpy
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tauri" / "scripts" / "latest-json-notes.py"
BODY = """These are the release notes for gptme version v0.41.0.

## Summary

Mostly fixes since v0.40.2. `uv tool upgrade gptme` or `pipx upgrade gptme` gets it.

**In the desktop app**

 - **The window keeps its place.** See [the docs](https://gptme.org/docs).
 - A fourth sentence.

## Changes

 - feat: something (#1)
"""


def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str, notes: str) -> dict:
    manifest, notes_md = tmp_path / "latest.json", tmp_path / "body.md"
    manifest.write_text(
        json.dumps({"version": "0.41.0", "notes": notes, "platforms": {"x": 1}})
    )
    notes_md.write_text(body)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(manifest), str(notes_md)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    return json.loads(manifest.read_text())


def test_takes_the_first_sentences_of_the_summary(monkeypatch, tmp_path):
    assert run(monkeypatch, tmp_path, BODY, "") == {
        "version": "0.41.0",
        "notes": "Mostly fixes since v0.40.2. The window keeps its place. See the docs.",
        "platforms": {"x": 1},
    }


@pytest.mark.parametrize(
    ("body", "notes"), [(BODY, "Written by hand."), ("## Changes\n\n - feat: x\n", "")]
)
def test_leaves_the_manifest_alone(monkeypatch, tmp_path, body, notes):
    assert run(monkeypatch, tmp_path, body, notes)["notes"] == notes
