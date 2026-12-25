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

    @pytest.mark.parametrize("trailing_newline", [True, False])
    @pytest.mark.parametrize(
        ("existing", "expected_position"),
        [
            # 199 existing lines: appending makes the new pointer line 200, the
            # last line Claude Code loads.
            (199, 199),
            # 200 existing lines: appending would be line 201, so it is inserted
            # at the top of the pointer list (index 2 after title + blank).
            (200, 2),
        ],
    )
    def test_200_line_cutoff(
        self, tmp_path, existing, expected_position, trailing_newline
    ):
        root = tmp_path / "mem"
        old = [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(existing - 2)]
        lines = ["# Persistent Memory", "", *old]
        assert len(lines) == existing
        root.mkdir(parents=True)
        index = root / "MEMORY.md"
        index.write_text(
            "\n".join(lines) + ("\n" if trailing_newline else ""), encoding="utf-8"
        )

        MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")

        saved = index.read_text().splitlines()
        position = next(i for i, line in enumerate(saved) if "late-fact.md" in line)
        assert position == expected_position
        assert position < 200  # inside Claude Code's always-on window
        assert [line for line in saved if "late-fact.md" not in line] == lines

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

    @pytest.mark.parametrize(
        "task",
        [
            "- [ ] follow up",
            "- [x] done item",
            "- [ ] review [PR](https://github.com/x/y/pull/1) — before release",
            "- [x] review [entry](old-0.md) — done",
        ],
    )
    def test_long_index_skips_checklist_items_above_pointers(self, tmp_path, task):
        """A task line, even with a link, is not a pointer insertion anchor."""
        root = tmp_path / "mem"
        checklist = ["## Todo", task, "- [x] done item", ""]
        old = [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(250)]
        header = ["# Persistent Memory", "", *checklist]
        index = self._write_index(root, [*header, *old])

        MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")

        lines = index.read_text().splitlines()
        assert lines[: len(header)] == header  # the checklist is untouched
        assert "late-fact.md" in lines[len(header)]
        assert lines[len(header) + 1 :] == old

    @pytest.mark.parametrize(
        "description", ["reference", "see [entry](old-0.md) — details"]
    )
    @pytest.mark.parametrize("title", ["Docs", r"Escaped \[Docs\]", "Unmatched [Docs"])
    @pytest.mark.parametrize(
        "destination",
        [
            "https://example.com",
            "https://example.com/guide.md",
            "../docs/design.md",
            "/tmp/design.md",
            "docs/design.md",
            "notes.txt",
        ],
    )
    def test_long_index_skips_reference_links_above_pointers(
        self, tmp_path: Path, title: str, destination: str, description: str
    ) -> None:
        """References are not memory pointers, including raw-title fallback links."""
        root = tmp_path / "mem"
        header = [
            "# Persistent Memory",
            "",
            "## References",
            f"- [{title}]({destination}) — {description}",
            "",
            "## Memories",
        ]
        old = [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(250)]
        index = self._write_index(root, [*header, *old])

        MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")

        lines = index.read_text().splitlines()
        assert lines[: len(header)] == header
        assert "late-fact.md" in lines[len(header)]
        assert lines[len(header) + 1 :] == old

    @pytest.mark.parametrize("title", [r"Escaped \[title\]", "Unmatched [title"])
    def test_long_index_anchors_on_raw_title_fallback(
        self, tmp_path: Path, title: str
    ) -> None:
        """Raw legacy titles still anchor inserts, but malformed prose does not."""
        root = tmp_path / "mem"
        header = ["# Persistent Memory", "", "- [unterminated note", ""]
        old = [f"- [{title}](old-0.md) — old 0"]
        old += [f"- [old-{i}](old-{i}.md) — old {i}" for i in range(1, 250)]
        index = self._write_index(root, [*header, *old])

        MemoryStore([MemoryRoot("explicit", root)]).save("late-fact", "Late")

        lines = index.read_text().splitlines()
        assert lines[: len(header)] == header
        assert "late-fact.md" in lines[len(header)]
        assert lines[len(header) + 1 :] == old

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
