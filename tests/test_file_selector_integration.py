"""Tests for file context selector integration."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from gptme.context.selector import FileItem, FileSelectorConfig, select_relevant_files
from gptme.message import Message


@pytest.fixture
def temp_files(tmp_path: Path) -> dict[str, Path]:
    """Create temporary test files."""
    files = {
        "recent_py": tmp_path / "recent.py",
        "old_py": tmp_path / "old.py",
        "config": tmp_path / "config.toml",
        "readme": tmp_path / "README.md",
    }

    # Create files with different content and mtimes
    for name, path in files.items():
        content = f"# {name}\nContent for {name}"
        path.write_text(content)

    # Set different modification times (simulate recency)
    import os

    now = datetime.now(tz=timezone.utc).timestamp()
    files["recent_py"].touch()  # Most recent
    os.utime(files["old_py"], times=(now - 86400, now - 86400))  # 1 day old
    os.utime(files["config"], times=(now - 3600, now - 3600))  # 1 hour old
    os.utime(files["readme"], times=(now - 604800, now - 604800))  # 1 week old

    return files


class TestFileItem:
    """Test FileItem wrapper."""

    def test_file_item_creation(self, tmp_path: Path):
        """Test creating a FileItem."""
        f = tmp_path / "test.py"
        f.write_text("print('hello')")

        item = FileItem(f, mention_count=3, mtime=f.stat().st_mtime)

        assert item.path == f
        assert item.mention_count == 3
        assert item.identifier == str(f)

    def test_file_item_content(self, tmp_path: Path):
        """Test FileItem content property."""
        f = tmp_path / "test.py"
        f.write_text("print('hello')")

        item = FileItem(f, mention_count=1)
        assert "print('hello')" in item.content

    def test_file_item_content_utf8(self, tmp_path: Path, monkeypatch):
        """FileItem reads UTF-8 whatever the machine locale (cp1252 on Windows)."""
        real_read_text = Path.read_text

        def locale_read_text(self, *args, **kwargs):
            if "encoding" not in kwargs:
                raise UnicodeDecodeError(
                    "cp1252", b"\xc3\x81", 1, 2, "simulated locale"
                )
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", locale_read_text)

        f = tmp_path / "notes.md"
        text = "Ángel: café → 中文"
        f.write_bytes(text.encode("utf-8"))

        assert FileItem(f, mention_count=1).content == text

    def test_file_item_content_falls_back_to_locale(self, tmp_path: Path, monkeypatch):
        """A file that really is in the locale encoding still reads as text."""
        import locale

        monkeypatch.setattr(locale, "getpreferredencoding", lambda *a, **k: "cp1252")
        f = tmp_path / "notes.txt"
        f.write_bytes(b"caf\xe9 au lait")  # 0xe9 is cp1252, invalid UTF-8

        assert FileItem(f, mention_count=1).content == "café au lait"

    def test_file_item_content_large_file(self, tmp_path: Path):
        """Test FileItem content truncation for large files."""
        f = tmp_path / "large.py"
        f.write_text("x" * 3000)  # Large file

        item = FileItem(f, mention_count=1)
        content = item.content

        assert len(content) < 2000  # Truncated
        assert "[File size:" in content  # Has size metadata

    def test_file_item_metadata(self, tmp_path: Path):
        """Test FileItem metadata."""
        f = tmp_path / "test.py"
        f.write_text("content")
        mtime = f.stat().st_mtime

        item = FileItem(f, mention_count=5, mtime=mtime)
        metadata = item.metadata

        assert metadata["mention_count"] == 5
        assert metadata["mtime"] == mtime
        assert metadata["file_type"] == "py"
        assert metadata["file_size"] > 0


class TestFileSelectorConfig:
    """Test FileSelectorConfig boost calculations."""

    def test_mention_boost(self):
        """Test mention count boost calculation."""
        config = FileSelectorConfig()

        assert config.get_mention_boost(10) == 3.0  # 10+ mentions
        assert config.get_mention_boost(5) == 2.0  # 5-9 mentions
        assert config.get_mention_boost(2) == 1.5  # 2-4 mentions
        assert config.get_mention_boost(1) == 1.0  # 1 mention

    def test_recency_boost(self):
        """Test recency boost calculation."""
        config = FileSelectorConfig()

        assert config.get_recency_boost(0.5) == 1.3  # Last hour
        assert config.get_recency_boost(12.0) == 1.1  # Today
        assert config.get_recency_boost(100.0) == 1.05  # This week
        assert config.get_recency_boost(200.0) == 1.0  # Older

    def test_file_type_weight(self):
        """Test file type weight calculation."""
        config = FileSelectorConfig()

        assert config.get_file_type_weight("py") == 1.3
        assert config.get_file_type_weight("md") == 1.2
        assert config.get_file_type_weight("unknown") == 1.0

    def test_custom_boosts(self):
        """Test custom boost configuration."""
        config = FileSelectorConfig(
            mention_boost_thresholds={20: 5.0, 10: 3.0},
            file_type_weights={"rs": 1.5, "py": 1.3},
        )

        assert config.get_mention_boost(20) == 5.0
        assert config.get_file_type_weight("rs") == 1.5


class TestSelectRelevantFiles:
    """Test select_relevant_files function."""

    def test_rule_based_selection(self, temp_files: dict[str, Path]):
        """Test rule-based file selection."""
        # Create messages mentioning files multiple times
        msgs = [
            Message("user", "Look at recent.py", files=[temp_files["recent_py"]]),
            Message("user", "Also check config.toml", files=[temp_files["config"]]),
            Message("user", "And recent.py again", files=[temp_files["recent_py"]]),
        ]

        config = FileSelectorConfig(strategy="rule")
        selected = select_relevant_files(
            msgs,
            workspace=temp_files["recent_py"].parent,
            max_files=2,
            use_selector=True,
            config=config,
        )

        # recent.py should be first (2 mentions + recent)
        assert len(selected) <= 2
        assert temp_files["recent_py"] in selected

    def test_fallback_without_selector(self, temp_files: dict[str, Path]):
        """Test fallback to simple sorting when selector disabled."""
        msgs = [
            Message("user", "Look at old.py", files=[temp_files["old_py"]]),
            Message("user", "And README.md", files=[temp_files["readme"]]),
        ]

        selected = select_relevant_files(
            msgs,
            workspace=temp_files["old_py"].parent,
            max_files=2,
            use_selector=False,  # Disabled
        )

        assert len(selected) <= 2

    def test_empty_messages(self):
        """Test with no messages."""
        selected = select_relevant_files(
            [],
            workspace=None,
            max_files=10,
            use_selector=True,
        )

        assert selected == []

    def test_no_files_mentioned(self):
        """Test with messages but no files."""
        msgs = [
            Message("user", "Hello"),
            Message("assistant", "Hi there"),
        ]

        selected = select_relevant_files(
            msgs,
            workspace=None,
            max_files=10,
            use_selector=True,
        )

        assert selected == []

    def test_mention_count_boost(self, temp_files: dict[str, Path]):
        """Test that frequently mentioned files rank higher."""
        msgs = [
            Message("user", "Check old.py", files=[temp_files["old_py"]]),
            Message("user", "Also old.py", files=[temp_files["old_py"]]),
            Message("user", "And old.py again", files=[temp_files["old_py"]]),
            Message("user", "Look at recent.py", files=[temp_files["recent_py"]]),
        ]

        config = FileSelectorConfig(strategy="rule")
        selected = select_relevant_files(
            msgs,
            workspace=temp_files["old_py"].parent,
            max_files=1,
            use_selector=True,
            config=config,
        )

        # old.py should rank first despite being older (3 mentions vs 1)
        assert selected[0] == temp_files["old_py"]

    @pytest.mark.parametrize(
        ("response_content", "falls_back"),
        [("I could not select files", True), ("<selected></selected>", False)],
    )
    def test_llm_response_failure_uses_scored_fallback(
        self,
        temp_files: dict[str, Path],
        response_content: str,
        falls_back: bool,
    ) -> None:
        msgs = [
            Message(
                "user",
                "Review old recent",
                files=[temp_files["old_py"], temp_files["recent_py"]],
            )
        ]
        # Both candidates match the query, forcing real hybrid LLM refinement.
        query = "old recent"
        expected = select_relevant_files(
            msgs,
            workspace=None,
            query=query,
            max_files=1,
            use_selector=True,
            config=FileSelectorConfig(strategy="rule"),
        )
        assert len(expected) == 1

        with patch(
            "gptme.llm.reply", return_value=Message("assistant", response_content)
        ) as reply:
            selected = select_relevant_files(
                msgs,
                workspace=None,
                query=query,
                max_files=1,
                use_selector=True,
                config=FileSelectorConfig(strategy="hybrid"),
            )

        reply.assert_called_once()
        assert selected == (expected if falls_back else [])

    def test_llm_strategy_uses_llm_selector(self, tmp_path: Path) -> None:
        """strategy="llm" asks the model even when the candidates already fit,
        bounded by max_candidates (#5192 item 12)."""
        files = []
        for i in range(4):
            f = tmp_path / f"mod{i}.py"
            f.write_text(f"x = {i}\n")
            files.append(f)
        msgs = [Message("user", "Review the modules", files=[*files])]
        picked: list[Path] = []

        def fake_reply(messages, **kwargs):
            # The model picks one file it was actually shown.
            prompt = "\n".join(m.content for m in messages)
            shown = [f for f in files if str(f) in prompt]
            assert len(shown) == 3  # bounded by max_candidates
            picked.append(shown[-1])
            return Message("assistant", f"<selected>\n{shown[-1]}\n</selected>")

        with patch("gptme.llm.reply", side_effect=fake_reply) as reply:
            selected = select_relevant_files(
                msgs,
                workspace=None,
                max_files=5,
                use_selector=True,
                config=FileSelectorConfig(strategy="llm", max_candidates=3),
            )

        # Hybrid would skip the model here, since 4 candidates fit in max_files=5.
        reply.assert_called_once()
        assert selected == picked


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_project_max_selected_caps_selection(tmp_path: Path):
    """[context.selector] max_selected bounds the selection when the caller
    does not pass max_files, as the active-context hook does (#5192 item 12)."""
    (tmp_path / "gptme.toml").write_text(
        '[context.selector]\nstrategy = "rule"\nmax_selected = 2\n'
    )
    files = []
    for i in range(5):
        f = tmp_path / f"mod{i}.py"
        f.write_text(f"x = {i}\n")
        files.append(f)
    msgs = [Message("user", f"Look at {f.name}", files=[f]) for f in files]

    selected = select_relevant_files(msgs, workspace=tmp_path, use_selector=True)

    assert len(selected) == 2


def test_git_status_files_handles_quoted_and_renamed_paths(tmp_path: Path):
    """Modified files with spaces/non-ASCII names and renamed files get boosted.

    ``git status --short`` C-quotes such paths and renders renames as
    ``old -> new``, which never matches workspace paths. The parser must use
    NUL-delimited output and keep the destination of rename entries.
    """
    import os
    import subprocess

    from gptme.context.selector.file_selector import get_git_status_files
    from gptme.util.git_cmd import GIT_CMD

    def git(*args: str) -> None:
        subprocess.run([GIT_CMD, *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    tracked = ["plain.py", "old name.py", "café.py", "renamed_src.py"]
    for name in tracked:
        (tmp_path / name).write_text("original\n")
    git("add", "-A")
    git("commit", "-qm", "initial")

    (tmp_path / "old name.py").write_text("changed\n")
    (tmp_path / "café.py").write_text("changed\n")
    git("mv", "renamed_src.py", "renamed_dst.py")
    (tmp_path / "new file.py").write_text("new\n")

    # Keep recency identical so the git-status boost is the only differentiator.
    old = datetime.now(tz=timezone.utc).timestamp() - 30 * 86400
    for name in ["plain.py", "old name.py", "café.py", "renamed_dst.py"]:
        os.utime(tmp_path / name, (old, old))

    status_map = get_git_status_files(tmp_path)
    expected = {
        (tmp_path / "old name.py").resolve(): "modified",
        (tmp_path / "café.py").resolve(): "modified",
        (tmp_path / "new file.py").resolve(): "untracked",
        (tmp_path / "renamed_dst.py").resolve(): "staged",
    }
    for path, status in expected.items():
        assert status_map.get(path) == status, f"{path}: {status_map.get(path)!r}"

    selected = select_relevant_files(
        [Message("user", "Review the project files")],
        workspace=tmp_path,
        max_files=3,
        use_selector=True,
        config=FileSelectorConfig(strategy="rule"),
    )
    selected_names = {path.name for path in selected}
    assert selected_names == {"old name.py", "café.py", "renamed_dst.py"}
