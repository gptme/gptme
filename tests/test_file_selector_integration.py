"""Tests for file context selector integration."""

import os
import subprocess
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

    @pytest.mark.slow
    def test_hybrid_keeps_ranked_files_when_recent_messages_lack_keywords(
        self, tmp_path: Path
    ) -> None:
        """Mentions older than the query window must not empty the hybrid result.

        The keyword pre-filter only sees the last five messages, so a file ranked
        by earlier mentions used to come back as ``[]`` (gptme/gptme#5138 item 9).
        """
        ws = tmp_path
        subprocess.run(["git", "init", "-q", str(ws)], check=True)
        module = ws / "important_module.py"
        module.write_text("x = 1\n")
        (ws / "other.py").write_text("y = 2\n")
        subprocess.run(["git", "-C", str(ws), "add", module.name], check=True)
        msgs = [
            Message("user", "look at important_module.py", files=[module])
            for _ in range(5)
        ]
        # Short acknowledgments produce an empty query regardless of basetemp's
        # path keywords, so this always exercises the empty pre-filter branch.
        msgs += [Message("assistant", "done")] * 4
        msgs.append(Message("user", "ok"))

        rule = select_relevant_files(
            msgs,
            workspace=ws,
            use_selector=True,
            config=FileSelectorConfig(strategy="rule"),
        )
        with patch("gptme.llm.reply") as reply:
            hybrid = select_relevant_files(
                msgs,
                workspace=ws,
                use_selector=True,
                config=FileSelectorConfig(strategy="hybrid"),
            )

        reply.assert_not_called()
        assert rule == [module]
        assert hybrid == rule

    @pytest.mark.slow
    @pytest.mark.parametrize("subdirectory", [False, True])
    @pytest.mark.parametrize(
        "signal", ["mentioned", "staged", "modified", "renamed", "none"]
    )
    @pytest.mark.parametrize(
        "filename",
        [
            "important_module.py",
            "café.py",
            "with space.py",
            " leading.py",
            pytest.param(
                'with"quote.py',
                marks=pytest.mark.skipif(
                    os.name == "nt", reason="Invalid Windows filename"
                ),
            ),
            pytest.param(
                "with\\backslash.py",
                marks=pytest.mark.skipif(
                    os.name == "nt", reason="Backslash is a Windows separator"
                ),
            ),
            pytest.param(
                "with\nnewline.py",
                marks=pytest.mark.skipif(
                    os.name == "nt", reason="Invalid Windows filename"
                ),
            ),
        ],
    )
    def test_hybrid_fallback_excludes_unrelated_clean_files(
        self, tmp_path: Path, signal: str, filename: str, subdirectory: bool
    ) -> None:
        """An empty pre-filter retains active files, not arbitrary workspace files."""
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        ws = tmp_path / "pkg" if subdirectory else tmp_path
        ws.mkdir(exist_ok=True)
        module = ws / ("original.py" if signal == "renamed" else filename)
        module.write_text("x = 1\n")
        unrelated = ws / "unrelated.py"
        unrelated.write_text("y = 2\n")
        subprocess.run(["git", "-C", str(ws), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(ws),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                "commit",
                "-qm",
                "Initial files",
            ],
            check=True,
        )
        msgs = []
        if signal == "mentioned":
            msgs = [Message("user", "look at important_module.py", files=[module])]
        elif signal == "renamed":
            subprocess.run(
                ["git", "-C", str(ws), "mv", module.name, filename], check=True
            )
            module = ws / filename
        elif signal in {"staged", "modified"}:
            module.write_text("x = 3\n")
            if signal == "staged":
                subprocess.run(["git", "-C", str(ws), "add", module.name], check=True)

        # These are actual keyword-less turns through query=None, not a mock of
        # HybridSelector. Even a basetemp containing query words cannot match.
        msgs += [Message("assistant", "done")] * 4 + [Message("user", "ok")]

        with patch("gptme.llm.reply") as reply:
            selected = select_relevant_files(
                msgs,
                workspace=ws,
                max_files=2,
                use_selector=True,
                config=FileSelectorConfig(strategy="hybrid"),
            )

        reply.assert_not_called()
        assert selected == ([] if signal == "none" else [module])

    @pytest.mark.parametrize("signal", ["mentioned", "staged", "modified", "none"])
    def test_hybrid_fallback_without_git_processes(
        self, temp_files: dict[str, Path], signal: str
    ) -> None:
        """Keep the fallback covered in PR CI, which excludes process-spawning tests."""
        module = temp_files["recent_py"]
        msgs = (
            [Message("user", "look at recent.py", files=[module])]
            if signal == "mentioned"
            else []
        )
        msgs += [Message("assistant", "done")] * 4 + [Message("user", "ok")]
        status = {module: signal} if signal in {"staged", "modified"} else {}
        with (
            patch(
                "gptme.context.selector.file_selector.get_workspace_files",
                return_value=list(temp_files.values()),
            ),
            patch(
                "gptme.context.selector.file_selector.get_git_status_files",
                return_value=status,
            ),
            patch("gptme.llm.reply") as reply,
        ):
            selected = select_relevant_files(
                msgs,
                workspace=module.parent,
                max_files=2,
                use_selector=True,
                config=FileSelectorConfig(strategy="hybrid"),
            )
        reply.assert_not_called()
        assert selected == ([] if signal == "none" else [module])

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


@pytest.mark.slow
@pytest.mark.parametrize(
    ("signal", "filename"),
    [
        ("unmerged", "conflict.py"),
        ("intent-to-add", "intent.py"),
    ],
)
def test_hybrid_fallback_keeps_unmerged_and_intent_to_add_files(
    tmp_path: Path, signal: str, filename: str
) -> None:
    """Active-but-unstaged git states survive the hybrid fallback filter.

    The filter is membership in `get_git_status_files`, so an unmerged conflict
    or a `git add -N` file is the only relevant file in a keyword-less turn
    (gptme/gptme#6303 P2). Worktree typechanges are covered at the parser level:
    `get_workspace_files` resolves a symlink to its target, so the candidate set
    already holds the resolved path.
    """
    git = [
        "git",
        "-C",
        str(tmp_path),
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    subprocess.run(["git", "init", "-q", "-b", "master", str(tmp_path)], check=True)
    (tmp_path / "unrelated.py").write_text("y = 2\n")
    subprocess.run(git + ["add", "unrelated.py"], check=True)
    subprocess.run(git + ["commit", "-qm", "Unrelated file"], check=True)

    module = tmp_path / filename
    if signal == "unmerged":
        module.write_text("base\n")
        subprocess.run(git + ["add", filename], check=True)
        subprocess.run(git + ["commit", "-qm", "Base"], check=True)
        subprocess.run(git + ["checkout", "-qb", "other"], check=True)
        module.write_text("theirs\n")
        subprocess.run(git + ["commit", "-qam", "Theirs"], check=True)
        subprocess.run(git + ["checkout", "-q", "master"], check=True)
        module.write_text("ours\n")
        subprocess.run(git + ["commit", "-qam", "Ours"], check=True)
        subprocess.run(git + ["merge", "other"], check=False)
    else:
        module.write_text("x = 1\n")
        subprocess.run(git + ["add", "-N", filename], check=True)

    msgs = [Message("assistant", "done")] * 4 + [Message("user", "ok")]

    with patch("gptme.llm.reply") as reply:
        selected = select_relevant_files(
            msgs,
            workspace=tmp_path,
            max_files=2,
            use_selector=True,
            config=FileSelectorConfig(strategy="hybrid"),
        )

    reply.assert_not_called()
    assert selected == [module]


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


@pytest.mark.parametrize("subdirectory", [False, True])
@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (b"", {}),
        (
            b"R  new.py\0old.py\0 M next.py\0",
            {"new.py": "staged", "next.py": "modified"},
        ),
        (
            b"C  copy.py\0old.py\0?? fresh.py\0",
            {"copy.py": "staged", "fresh.py": "untracked"},
        ),
        (
            ' M café.py\0A  with space.py\0A  with"quote.py\0'.encode(),
            {
                "café.py": "modified",
                "with space.py": "staged",
                'with"quote.py': "staged",
            },
        ),
        (
            b" M  leading.py\0 M with\nnewline.py\0",
            {" leading.py": "modified", "with\nnewline.py": "modified"},
        ),
        (
            # Real `git status --porcelain=v1` records for the active states the
            # hybrid fallback filter must not drop: mid-merge, `git add -N` and
            # worktree typechange (gptme/gptme#6303 P2).
            b"UU conflict.py\0 A intent.py\0 T typechanged.py\0AA both.py\0",
            {
                "conflict.py": "modified",
                "intent.py": "modified",
                "typechanged.py": "modified",
                "both.py": "modified",
            },
        ),
    ],
)
def test_git_status_nul_records(
    tmp_path: Path, output: bytes, expected: dict[str, str], subdirectory: bool
) -> None:
    """Porcelain paths stay root-relative, with unquoted rename destinations first."""
    from gptme.context.selector.file_selector import get_git_status_files

    workspace = tmp_path / "pkg" if subdirectory else tmp_path
    with (
        patch(
            "gptme.context.selector.file_selector.git_inspect_cmd",
            return_value=["inspect"],
        ) as inspect,
        patch(
            "gptme.context.selector.file_selector.subprocess.run",
            side_effect=[
                subprocess.CompletedProcess(
                    [], 0, stdout=os.fsencode(tmp_path) + b"\n", stderr=b""
                ),
                subprocess.CompletedProcess([], 0, stdout=output, stderr=b""),
            ],
        ) as run,
    ):
        assert get_git_status_files(workspace) == {
            tmp_path / name: status for name, status in expected.items()
        }
    assert run.call_count == 2
    assert run.call_args_list[0].args[0][1:] == ["rev-parse", "--show-toplevel"]
    assert run.call_args_list[1].args[0] == [
        "inspect",
        "status",
        "--porcelain=v1",
        "-z",
        "--ignore-submodules=dirty",
    ]
    inspect.assert_called_once_with(workspace)
    assert all(call.kwargs["cwd"] == workspace for call in run.call_args_list)
