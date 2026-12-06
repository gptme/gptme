"""gptme/gptme#5675: a save on a long legacy index stays inside Claude Code's window."""

from pathlib import Path

import pytest

from gptme.memory import MemoryRoot, MemoryStore


class TestLegacyIndexClaudeCodeWindow:
    """gptme/gptme#5675: a save on a long legacy index stays inside CC's window."""

    def _write_index(self, root: Path, lines: list[str]) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        index = root / "MEMORY.md"
        index.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return index

    def test_short_index_still_appends(self, tmp_path):
        root = tmp_path / "mem"
        index = self._write_index(
            root, ["# Persistent Memory", "", "- [old](old.md) — old"]
        )
        MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")
        assert "late-fact.md" in index.read_text().splitlines()[-1]

    def test_long_index_inserts_at_top_of_pointer_list(self, tmp_path):
        root = tmp_path / "mem"
        old = [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(250)]
        index = self._write_index(root, ["# Persistent Memory", "", *old])

        MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")

        lines = index.read_text().splitlines()
        position = next(i for i, line in enumerate(lines) if "late-fact.md" in line)
        assert position == 2
        assert lines[3:] == old  # existing pointers keep their order
        assert MemoryStore([MemoryRoot("explicit", root)]).get("late-fact") is not None

    def test_long_index_without_early_pointer_inserts_after_title(self, tmp_path):
        root = tmp_path / "mem"
        prose = [f"note line {i}" for i in range(260)]
        index = self._write_index(root, ["# Persistent Memory", "", *prose])

        MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")

        lines = index.read_text().splitlines()
        assert "late-fact.md" in lines[2]
        assert lines[3:] == prose

    def test_existing_pointer_updates_in_place(self, tmp_path):
        root = tmp_path / "mem"
        store = MemoryStore([MemoryRoot("explicit", root)])
        old = [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(250)]
        index = self._write_index(root, ["# Persistent Memory", "", *old])
        store.save("late-fact", "First")
        store.save("late-fact", "Second")
        text = index.read_text()
        assert text.count("late-fact.md") == 1
        assert "Second" in text


@pytest.mark.parametrize("existing", [199, 200])
@pytest.mark.parametrize("trailing_newline", [True, False])
def test_cutoff_keeps_new_pointer_in_window(tmp_path, existing, trailing_newline):
    root = tmp_path / "mem"
    root.mkdir()
    lines = ["# Persistent Memory", ""]
    lines += [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(existing - 2)]
    text = "\n".join(lines) + ("\n" if trailing_newline else "")
    (root / "MEMORY.md").write_text(text, encoding="utf-8")

    MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")

    result = (root / "MEMORY.md").read_text(encoding="utf-8").splitlines()
    position = next(i for i, line in enumerate(result) if "late-fact.md" in line)
    assert position < 200
    # 199 lines: appended as line 200; 200 lines: inserted at the top of the list.
    assert position == (199 if existing == 199 else 2)
    assert [line for line in result if "late-fact" not in line] == lines
