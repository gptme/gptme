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

    def test_hybrid_preserves_ranked_candidates_without_recent_filename_match(
        self, tmp_path: Path
    ) -> None:
        """Hybrid selection must not drop active files when recent messages omit filenames."""
        import subprocess

        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=tmp_path,
            check=True,
        )
        subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
        imp = tmp_path / "important_module.py"
        imp.write_text("def core(): return 1\n")
        other = tmp_path / "other.py"
        other.write_text("x = 2\n")
        subprocess.run(["git", "add", "important_module.py"], cwd=tmp_path, check=True)

        msgs = [
            Message("user", "inspect important_module.py", files=[imp]),
            Message("assistant", "checked", files=[imp]),
            Message("user", "update important_module.py", files=[imp]),
            Message("assistant", "updated", files=[imp]),
            Message("user", "review important_module.py", files=[imp]),
            Message("user", "please run the failing tests again"),
            Message("assistant", "running tests now please wait"),
            Message("user", "please run the failing tests again"),
            Message("assistant", "still running tests please wait"),
            Message("user", "please run the failing tests again"),
        ]

        rule_selected = select_relevant_files(
            msgs,
            workspace=tmp_path,
            use_selector=True,
            config=FileSelectorConfig(strategy="rule"),
        )
        with patch("gptme.llm.reply") as reply:
            hybrid_selected = select_relevant_files(
                msgs,
                workspace=tmp_path,
                use_selector=True,
                config=FileSelectorConfig(strategy="hybrid"),
            )

        reply.assert_not_called()
        assert rule_selected[0] == imp.resolve()
        assert hybrid_selected == rule_selected

    def test_hybrid_refines_ranked_candidates_with_llm_when_exceeding_max_files(
        self, tmp_path: Path
    ) -> None:
        """When candidates exceed max_files, hybrid passes ranked files to LLM even without keyword hits."""
        f1 = tmp_path / "important_module.py"
        f2 = tmp_path / "helper_utils.py"
        f1.write_text("a = 1\n")
        f2.write_text("b = 2\n")
        msgs = [
            Message("user", "work on important_module.py", files=[f1]),
            Message("user", "also helper_utils.py", files=[f2]),
            Message("user", "please run the failing tests again"),
        ]
        response = Message("assistant", f"<selected>\n{f1.resolve()}\n</selected>")
        with patch("gptme.llm.reply", return_value=response) as reply:
            selected = select_relevant_files(
                msgs,
                workspace=tmp_path,
                max_files=1,
                use_selector=True,
                config=FileSelectorConfig(strategy="hybrid"),
            )

        reply.assert_called_once()
        assert selected == [f1.resolve()]

    def test_symlink_workspace_no_duplicates_and_preserves_git_boost(
        self, tmp_path: Path
    ) -> None:
        """Symlinked workspaces must not duplicate files or drop git status boosts."""
        import subprocess

        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)

        subprocess.run(["git", "init", "-q"], cwd=real, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"], cwd=real, check=True
        )
        subprocess.run(["git", "config", "user.name", "Test"], cwd=real, check=True)
        (real / "a.py").write_text("a = 1\n")
        (real / "b.py").write_text("b = 2\n")
        subprocess.run(["git", "add", "a.py", "b.py"], cwd=real, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=real, check=True)
        (real / "staged_new.py").write_text("s = 3\n")
        subprocess.run(["git", "add", "staged_new.py"], cwd=real, check=True)

        msgs = [Message("user", "check a.py", files=[Path("a.py")])]
        cfg = FileSelectorConfig(strategy="rule")

        selected_real = select_relevant_files(
            msgs, workspace=real, use_selector=True, config=cfg
        )
        selected_link = select_relevant_files(
            msgs, workspace=link, use_selector=True, config=cfg
        )

        assert selected_real == [
            (real / "staged_new.py").resolve(),
            (real / "a.py").resolve(),
            (real / "b.py").resolve(),
        ]
        assert selected_link == selected_real
        assert len(selected_link) == len(set(selected_link))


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
