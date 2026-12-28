"""Line breaks and control characters in a memory's title and description."""

from pathlib import Path

import pytest

from gptme.memory import MemoryEntry, MemoryRoot, MemoryStore, parse_entry
from gptme.memory.schema import entry_from_text


@pytest.mark.parametrize("char", ["\x00", "\x1b", "\x7f", "\x85", "\x9b", "\u2028"])
def test_control_characters_leave_the_other_fields_alone(char: str) -> None:
    e = MemoryEntry(name="x", description=f"a{char}b", keywords=["k1", "k2"])
    assert entry_from_text(e.to_markdown(), strict=True).to_dict() == e.to_dict()


def test_newlines_stay_out_of_the_index(tmp_path: Path) -> None:
    store = MemoryStore([MemoryRoot("project", tmp_path)])
    description = "first\n---\n- [other](other.md) — second"
    for body in ("one", "two"):  # the second save replaces the first line
        path = store.save("note", description, body, title="A\nB")
    entry = parse_entry(path)
    assert (entry.title, entry.description) == ("A\nB", description)
    assert (tmp_path / "MEMORY.md").read_text(encoding="utf-8") == (
        "# Persistent Memory\n\n"
        "- [A B](note.md) — first --- - [other](other.md) — second\n"
    )
