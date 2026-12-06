"""Two-way next-session handoff between gptme memory and Claude Code auto-memory.

gptme/gptme#5675: both harnesses share one memory directory. These tests check
the handoff through each side's real read path, with a fresh store per
"session", not only that the file formats look alike.
"""

from pathlib import Path

import pytest
import yaml

from gptme.memory import MemoryRoot
from gptme.memory.store import MemoryStore

# Claude Code loads only the first 200 lines of MEMORY.md into a new session.
CC_INDEX_LOAD_LINES = 200


def _fresh_store(memory_dir: Path) -> MemoryStore:
    return MemoryStore([MemoryRoot("cc", memory_dir)])


def _cc_next_session_index(memory_dir: Path) -> list[str]:
    """What a new Claude Code session sees of the index."""
    lines = (memory_dir / "MEMORY.md").read_text(encoding="utf-8").splitlines()
    return lines[:CC_INDEX_LOAD_LINES]


def _frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    return yaml.safe_load(text.split("---\n", 2)[1])


def test_cc_save_is_read_by_next_gptme_session(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    # Written the way Claude Code's auto-memory instructions specify.
    (memory_dir / "cc-fact.md").write_text(
        "---\n"
        "name: cc-fact\n"
        "description: A fact Claude Code saved\n"
        "metadata:\n"
        "  type: project\n"
        "---\n"
        "\n"
        "The body CC wrote.\n"
    )
    (memory_dir / "MEMORY.md").write_text(
        "# Persistent Memory\n\n- [cc-fact](cc-fact.md) — A fact Claude Code saved\n"
    )

    store = _fresh_store(memory_dir)
    entry = store.get("cc-fact")

    assert entry is not None
    assert entry.description == "A fact Claude Code saved"
    assert entry.type == "project"
    assert "The body CC wrote." in entry.body
    assert "cc-fact" in [e.name for e in store.index_entries()]


def test_gptme_save_is_read_by_next_cc_session(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()

    path = _fresh_store(memory_dir).save(
        "gptme-fact", "A fact gptme saved", "Body from gptme.", type="feedback"
    )

    # CC follows the index pointer, then reads the entry's frontmatter.
    index = _cc_next_session_index(memory_dir)
    assert "- [gptme-fact](gptme-fact.md) — A fact gptme saved" in index
    assert path == memory_dir / "gptme-fact.md"
    meta = _frontmatter(path)
    assert meta["name"] == "gptme-fact"
    assert meta["description"] == "A fact gptme saved"
    assert meta["metadata"]["type"] == "feedback"
    assert "Body from gptme." in path.read_text(encoding="utf-8")


class _OutsideCCIndexWindow(AssertionError):
    """Only the known CC index visibility gap may count as expected failure."""


@pytest.mark.xfail(
    strict=True,
    raises=_OutsideCCIndexWindow,
    reason=(
        "gptme/gptme#5675: on a root without .memory-index.json, save appends "
        "the pointer, so past 200 index lines a new memory is outside what a "
        "new Claude Code session loads"
    ),
)
def test_gptme_save_on_large_index_stays_visible_to_cc(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    old = [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(250)]
    (memory_dir / "MEMORY.md").write_text(
        "\n".join(["# Persistent Memory", "", *old]) + "\n"
    )

    _fresh_store(memory_dir).save("late-fact", "Saved after 250 lines", "x")

    # gptme still finds it either way; the gap is CC's always-on index.
    assert _fresh_store(memory_dir).get("late-fact") is not None
    if not any("late-fact.md" in line for line in _cc_next_session_index(memory_dir)):
        raise _OutsideCCIndexWindow("late-fact is outside CC's first 200 index lines")
