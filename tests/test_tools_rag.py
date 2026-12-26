"""Tests for the RAG tool."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gptme.config import RagConfig
from gptme.message import Message
from gptme.tools.rag import (
    _has_gptme_rag,
    _project_persist_dir,
    _rag_context_hook,
    _sanitize_project_name,
    get_rag_context,
    rag_index,
    rag_index_conversations,
    rag_search,
    rag_status,
)


@pytest.mark.skipif(not _has_gptme_rag(), reason="RAG is not available")
def test_rag_context_hook():
    """Test that RAG context hook yields context messages."""
    messages = [
        Message("user", "Tell me about Python"),
        Message("assistant", "Python is a programming language"),
        Message("user", "Tell me more"),
    ]

    # Mock the config to enable RAG
    mock_config = MagicMock()
    mock_config.rag = RagConfig(enabled=True)
    with (
        patch("gptme.tools.rag.get_project_config", return_value=mock_config),
        patch("gptme.tools.rag.get_rag_context") as mock_rag_context,
    ):
        mock_rag_context.return_value = Message("system", "Here's some RAG context")
        context_msgs = list(_rag_context_hook(messages, workspace=None))

        assert len(context_msgs) >= 1
        assert all(msg.role == "system" for msg in context_msgs)
        mock_rag_context.assert_called_once_with("Tell me more", mock_config.rag, None)


def test_rag_context_hook_no_rag():
    """Test that hook returns nothing when RAG is unavailable."""
    with patch("gptme.tools.rag._has_gptme_rag", return_value=False):
        messages = [
            Message("user", "Tell me about Python"),
            Message("assistant", "Python is a programming language"),
        ]

        context_msgs = list(_rag_context_hook(messages, workspace=None))

        # Should yield nothing when RAG is not available
        assert len(context_msgs) == 0


def test_rag_context_hook_disabled():
    """Test hook when RAG is disabled in config."""
    with (
        patch("subprocess.run", return_value=type("Proc", (), {"returncode": 0})),
        patch("gptme.tools.rag.get_project_config") as mock_config,
    ):
        mock_config.return_value.rag = RagConfig(enabled=False)
        messages = [
            Message("user", "Tell me about Python"),
            Message("assistant", "Python is a programming language"),
        ]

        context_msgs = list(_rag_context_hook(messages, workspace=None))

        # Should yield nothing when RAG is disabled
        assert len(context_msgs) == 0


def _write_conversation(conv_dir: Path, messages: list[dict]) -> None:
    """Write a fake conversation.jsonl for testing."""
    conv_dir.mkdir(parents=True, exist_ok=True)
    with open(conv_dir / "conversation.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(msg) + "\n" for msg in messages)


def test_rag_index_conversations_no_conversations(tmp_path):
    """Test that rag_index_conversations returns a message when there are no conversations."""
    with patch("gptme.tools.rag.get_logs_dir", return_value=tmp_path):
        result = rag_index_conversations(output_dir=str(tmp_path / "export"))
    assert "No conversations found" in result


def test_rag_index_conversations_exports_user_assistant_only(tmp_path):
    """Test that only user/assistant messages are exported, not system messages."""
    logs_dir = tmp_path / "logs"
    conv_dir = logs_dir / "test-conv-1"
    _write_conversation(
        conv_dir,
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I am doing well, thanks!"},
            {
                "role": "user",
                "content": '[{"name": "metadata-only-server"}]',
                "metadata": {"context_only": True},
            },
        ],
    )

    export_dir = tmp_path / "export"

    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc),
    ):
        result = rag_index_conversations(output_dir=str(export_dir))

    assert "Indexed 1 conversations" in result

    # Check the exported file
    exported_files = list(export_dir.glob("*.md"))
    assert len(exported_files) == 1

    content = exported_files[0].read_text()
    assert "**User**: Hello, how are you?" in content
    assert "**Assistant**: I am doing well, thanks!" in content
    # System message should NOT appear
    assert "You are a helpful assistant" not in content
    assert "metadata-only-server" not in content


def test_rag_index_conversations_skips_empty(tmp_path):
    """Test that conversations with no user/assistant messages are skipped."""
    logs_dir = tmp_path / "logs"
    # Conversation with only system messages
    _write_conversation(
        logs_dir / "system-only",
        [{"role": "system", "content": "System only conversation"}],
    )
    # Normal conversation
    _write_conversation(
        logs_dir / "normal-conv",
        [
            {"role": "user", "content": "A question"},
            {"role": "assistant", "content": "An answer"},
        ],
    )

    export_dir = tmp_path / "export"
    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc),
    ):
        result = rag_index_conversations(output_dir=str(export_dir))

    assert "Indexed 1 conversations" in result
    exported_files = list(export_dir.glob("*.md"))
    assert len(exported_files) == 1


def test_rag_index_conversations_removes_stale_export(tmp_path):
    """A reused export dir must not keep a file for a conversation that now exports nothing."""
    logs_dir = tmp_path / "logs"
    _write_conversation(
        logs_dir / "context-only",
        [
            {
                "role": "user",
                "content": '[{"name": "metadata-only-server"}]',
                "metadata": {"context_only": True},
            }
        ],
    )
    _write_conversation(
        logs_dir / "normal-conv",
        [
            {"role": "user", "content": "A question"},
            {"role": "assistant", "content": "An answer"},
        ],
    )

    export_dir = tmp_path / "export"
    export_dir.mkdir()
    # A marked export from a previous run can be safely removed.
    (export_dir / "context-only.md").write_text(
        '<!-- gptme:conversation-export:v1 -->\n\n**User**: [{"name": "metadata-only-server"}]',
        encoding="utf-8",
        newline="\n",
    )
    unrelated = export_dir / "notes.md"
    unrelated.write_text("user file", encoding="utf-8")

    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc),
    ):
        result = rag_index_conversations(output_dir=str(export_dir))

    assert "Indexed 1 conversations" in result
    assert not (export_dir / "context-only.md").exists()
    assert (export_dir / "normal-conv.md").exists()
    assert unrelated.read_text(encoding="utf-8") == "user file"


@pytest.mark.parametrize(
    "user_content", ["# My todos", "**User**: buy milk", "**Assistant**: my notes"]
)
def test_rag_index_conversations_preserves_unrelated_user_file(tmp_path, user_content):
    """A reused output dir must keep user-written files, even if named like a log id."""
    logs_dir = tmp_path / "logs"
    _write_conversation(
        logs_dir / "todo",
        [{"role": "system", "content": "System only conversation"}],
    )
    _write_conversation(
        logs_dir / "normal-conv",
        [
            {"role": "user", "content": "A question"},
            {"role": "assistant", "content": "An answer"},
        ],
    )

    export_dir = tmp_path / "export"
    export_dir.mkdir()
    user_file = export_dir / "todo.md"
    user_file.write_text(user_content, encoding="utf-8")

    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc),
    ):
        result = rag_index_conversations(output_dir=str(export_dir))

    assert "Indexed 1 conversations" in result
    assert user_file.exists()
    assert user_file.read_text(encoding="utf-8") == user_content
    assert (export_dir / "normal-conv.md").exists()


@pytest.mark.parametrize(
    "user_content", ["# My todos", "**User**: buy milk", "**Assistant**: my notes"]
)
def test_rag_index_conversations_does_not_overwrite_user_file(tmp_path, user_content):
    """Exporting a conversation must not clobber a user file named like its id."""
    logs_dir = tmp_path / "logs"
    _write_conversation(
        logs_dir / "todo",
        [
            {"role": "user", "content": "A question"},
            {"role": "assistant", "content": "An answer"},
        ],
    )
    _write_conversation(
        logs_dir / "normal-conv",
        [
            {"role": "user", "content": "Another question"},
            {"role": "assistant", "content": "Another answer"},
        ],
    )

    export_dir = tmp_path / "export"
    export_dir.mkdir()
    user_file = export_dir / "todo.md"
    user_file.write_text(user_content, encoding="utf-8")
    # An export from an older run is still refreshed.
    stale_export = export_dir / "normal-conv.md"
    stale_export.write_text(
        "<!-- gptme:conversation-export:v1 -->\n\n**User**: old text",
        encoding="utf-8",
        newline="\n",
    )

    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc),
    ):
        result = rag_index_conversations(output_dir=str(export_dir))

    assert "Indexed 1 conversations" in result
    assert "Skipped 1 conversation(s)" in result
    assert "todo" in result
    assert user_file.read_text(encoding="utf-8") == user_content
    assert stale_export.read_text(encoding="utf-8") == (
        "<!-- gptme:conversation-export:v1 -->\n\n"
        "**User**: Another question\n\n**Assistant**: Another answer"
    )


def test_is_conversation_export_reads_only_prefix(tmp_path):
    """Detection looks at the prefix only, so undecodable tails don't matter."""
    from gptme.tools.rag import _is_conversation_export

    export = tmp_path / "export.md"
    export.write_bytes(
        b"<!-- gptme:conversation-export:v1 -->\n\n**Assistant**: hi \xff\xfe"
    )
    assert _is_conversation_export(export)

    other = tmp_path / "other.md"
    other.write_bytes(b"\xff\xfe**User**: hi")
    assert not _is_conversation_export(other)

    assert not _is_conversation_export(tmp_path / "missing.md")


def test_rag_index_conversations_export_lifecycle(tmp_path):
    """Real exports are recognised on later refresh and cleanup runs."""
    logs_dir = tmp_path / "logs"
    conv_dir = logs_dir / "dialogue"
    export_dir = tmp_path / "export"
    export = export_dir / "dialogue.md"
    mock_proc = MagicMock(stdout="Indexed 1 paths")

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as index,
    ):
        _write_conversation(conv_dir, [{"role": "user", "content": "original"}])
        assert "Indexed 1 conversations" in rag_index_conversations(
            output_dir=str(export_dir)
        )
        assert export.read_text().startswith("<!-- gptme:conversation-export:v1 -->\n")

        _write_conversation(conv_dir, [{"role": "assistant", "content": "updated"}])
        assert "Indexed 1 conversations" in rag_index_conversations(
            output_dir=str(export_dir)
        )
        assert "**Assistant**: updated" in export.read_text()
        assert "original" not in export.read_text()

        _write_conversation(conv_dir, [{"role": "system", "content": "no dialogue"}])
        assert rag_index_conversations(output_dir=str(export_dir)) == (
            "No conversation content to index."
        )
        assert not export.exists()
        assert index.call_count == 2


def test_rag_index_conversations_all_exports_collide(tmp_path):
    """Report skipped legacy/unowned exports even when there is nothing to index."""
    logs_dir = tmp_path / "logs"
    _write_conversation(logs_dir / "todo", [{"role": "user", "content": "new"}])
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    export = export_dir / "todo.md"
    export.write_text("**User**: legacy or handwritten transcript", encoding="utf-8")

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd") as index,
    ):
        result = rag_index_conversations(output_dir=str(export_dir))

    assert "No conversation content to index." in result
    assert "Skipped 1 conversation(s)" in result
    assert "todo" in result
    assert export.read_text() == "**User**: legacy or handwritten transcript"
    index.assert_not_called()


def test_rag_index_conversations_respects_n_limit(tmp_path):
    """Test that the n parameter limits the number of conversations indexed."""
    logs_dir = tmp_path / "logs"
    for i in range(5):
        conv_dir = logs_dir / f"conv-{i}"
        _write_conversation(
            conv_dir,
            [
                {"role": "user", "content": f"Question {i}"},
                {"role": "assistant", "content": f"Answer {i}"},
            ],
        )
        mtime = 1_700_000_000 + i
        os.utime(conv_dir / "conversation.jsonl", (mtime, mtime))

    export_dir = tmp_path / "export"
    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 3 paths\n"

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc),
    ):
        result = rag_index_conversations(n=3, output_dir=str(export_dir))

    exported_files = list(export_dir.glob("*.md"))
    assert len(exported_files) == 3
    assert {path.stem for path in exported_files} == {"conv-2", "conv-3", "conv-4"}
    assert "Indexed 3 conversations" in result


def test_rag_index_conversations_rejects_non_positive_n(tmp_path):
    """Test that non-positive n is rejected instead of silently mis-indexing."""
    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=tmp_path),
        pytest.raises(ValueError, match="n must be a positive integer"),
    ):
        rag_index_conversations(n=0, output_dir=str(tmp_path / "export"))


def test_rag_index_conversations_writes_utf8_exports(tmp_path):
    """Test that exported conversations are always written as UTF-8."""
    logs_dir = tmp_path / "logs"
    _write_conversation(
        logs_dir / "unicode-conv",
        [
            {"role": "user", "content": "Hej 👋"},
            {"role": "assistant", "content": "Hallå världen"},
        ],
    )

    export_dir = tmp_path / "export"
    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc),
        patch("pathlib.Path.write_text", autospec=True) as mock_write_text,
    ):
        result = rag_index_conversations(output_dir=str(export_dir))

    assert "Indexed 1 conversations" in result
    mock_write_text.assert_called_once_with(
        export_dir / "unicode-conv.md",
        "<!-- gptme:conversation-export:v1 -->\n\n"
        "**User**: Hej 👋\n\n**Assistant**: Hallå världen",
        encoding="utf-8",
        newline="\n",
    )


def test_rag_index_conversations_uses_tmpdir_by_default(tmp_path):
    """Test that a temp dir is used when no output_dir is specified."""
    logs_dir = tmp_path / "logs"
    _write_conversation(
        logs_dir / "my-conv",
        [
            {"role": "user", "content": "A question"},
            {"role": "assistant", "content": "An answer"},
        ],
    )

    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"
    captured_cmd = []

    def mock_run_rag_cmd(cmd):
        captured_cmd.extend(cmd)
        return mock_proc

    with (
        patch("gptme.tools.rag.get_logs_dir", return_value=logs_dir),
        patch("gptme.tools.rag._run_rag_cmd", side_effect=mock_run_rag_cmd),
    ):
        result = rag_index_conversations()

    assert "Indexed 1 conversations" in result
    # The temp dir path should have been passed to gptme-rag index
    assert "gptme-rag-convs-" in captured_cmd[-1]


# --- Project-specific index tests ---


def test_sanitize_project_name_basic():
    assert _sanitize_project_name("myproject") == "myproject"


def test_sanitize_project_name_slashes():
    assert _sanitize_project_name("org/repo") == "org_repo"


def test_sanitize_project_name_spaces():
    assert _sanitize_project_name("my project") == "my_project"


def test_sanitize_project_name_special_chars():
    result = _sanitize_project_name("proj!@#$")
    assert "/" not in result
    assert " " not in result
    assert len(result) > 0


def test_sanitize_project_name_dot_traversal():
    # "." and ".." must not survive as the sanitized name (path-traversal hazard)
    assert _sanitize_project_name(".") == "default"
    assert _sanitize_project_name("..") == "default"
    # Internal dots in valid names must be preserved
    assert _sanitize_project_name("v1.2.3") == "v1.2.3"
    assert _sanitize_project_name("my.project") == "my.project"


def test_project_persist_dir_dot_traversal(tmp_path):
    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        d_dot = _project_persist_dir(".")
        d_dotdot = _project_persist_dir("..")
    assert d_dot is not None
    # Must stay under rag/ — not resolve to rag/../ or rag/ root itself
    assert d_dot.parent == tmp_path / "rag" / "projects-v2"
    assert d_dotdot is not None
    assert d_dotdot.parent == d_dot.parent
    assert d_dotdot != d_dot


def test_project_persist_dir_none():
    assert _project_persist_dir(None) is None


def test_project_persist_dir_empty_string():
    assert _project_persist_dir("") is None


def test_project_persist_dir_returns_path(tmp_path):
    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        d = _project_persist_dir("myproject")
    assert d is not None
    assert (
        d == tmp_path / "rag" / "projects-v2" / hashlib.sha256(b"myproject").hexdigest()
    )


def test_project_persist_dir_sanitizes_name(tmp_path):
    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        d = _project_persist_dir("org/repo")
    assert d is not None
    assert d.name == hashlib.sha256(b"org/repo").hexdigest()


def test_rag_index_no_project_no_persist_dir():
    """Without project, no --persist-dir is passed to the CLI."""
    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"
    with patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run:
        rag_index(".")
    cmd = mock_run.call_args[0][0]
    assert "--persist-dir" not in cmd


def test_rag_index_with_project_passes_persist_dir(tmp_path):
    """With project set, --persist-dir is appended pointing to the project dir."""
    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"
    with (
        patch("gptme.tools.rag.get_data_dir", return_value=tmp_path),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run,
    ):
        rag_index(".", project="myproject")
    cmd = mock_run.call_args[0][0]
    assert "--persist-dir" in cmd
    persist_dir_idx = cmd.index("--persist-dir")
    assert cmd[persist_dir_idx + 1] == str(
        tmp_path / "rag" / "projects-v2" / hashlib.sha256(b"myproject").hexdigest()
    )


def test_rag_index_glob_uses_pattern_flag():
    """glob maps to gptme-rag's --pattern option, which is the real flag."""
    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"
    with patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run:
        rag_index(".", glob="*.md")
    cmd = mock_run.call_args[0][0]
    assert "--glob" not in cmd
    assert cmd[cmd.index("--pattern") + 1] == "*.md"


def test_rag_index_without_glob_omits_pattern():
    """No glob means the pattern flag is omitted so gptme-rag uses its default."""
    mock_proc = MagicMock()
    mock_proc.stdout = "Indexed 1 paths\n"
    with patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run:
        rag_index(".")
    cmd = mock_run.call_args[0][0]
    assert "--pattern" not in cmd
    assert "--glob" not in cmd


def test_rag_search_no_project_no_persist_dir():
    """Without project, no --persist-dir is passed."""
    mock_proc = MagicMock()
    mock_proc.stdout = "results\n"
    with patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run:
        rag_search("query")
    cmd = mock_run.call_args[0][0]
    assert "--persist-dir" not in cmd


def test_rag_search_with_project_passes_persist_dir(tmp_path):
    """With project set, search is scoped to the project-specific persist dir."""
    mock_proc = MagicMock()
    mock_proc.stdout = "results\n"
    with (
        patch("gptme.tools.rag.get_data_dir", return_value=tmp_path),
        patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run,
    ):
        rag_search("query", project="myproject")
    cmd = mock_run.call_args[0][0]
    assert "--persist-dir" in cmd
    persist_dir_idx = cmd.index("--persist-dir")
    assert cmd[persist_dir_idx + 1] == str(
        tmp_path / "rag" / "projects-v2" / hashlib.sha256(b"myproject").hexdigest()
    )


@pytest.mark.parametrize(
    "query", ["ordinary query", "-literal query", "--literal-query"]
)
def test_rag_search_keeps_query_after_option_terminator(query):
    with (
        patch("gptme.tools.rag._run_rag_cmd") as run,
        patch("gptme.tools.rag._project_persist_dir", return_value=Path("/tmp/index")),
    ):
        run.return_value.stdout = "results"
        assert (
            rag_search(query, top_k=3, return_full=True, project="myproject")
            == "results"
        )

    cmd = run.call_args.args[0]
    assert cmd[-2:] == ["--", query]
    assert cmd[cmd.index("--n-results") + 1] == "3"
    assert cmd[cmd.index("--persist-dir") + 1] == "/tmp/index"
    assert cmd[cmd.index("--format") + 1] == "full"
    assert "--raw" in cmd


@pytest.mark.parametrize(
    "query", ["ordinary query", "-literal query", "--literal-query"]
)
@pytest.mark.parametrize("workspace_only", [True, False])
def test_rag_context_keeps_query_after_option_terminator(query, workspace_only):
    config = RagConfig(
        post_process=False, paths=["docs"], workspace_only=workspace_only
    )
    with patch("gptme.tools.rag._run_rag_cmd") as run:
        run.return_value.stdout = "results"
        get_rag_context(query, config, workspace=Path("/tmp/ws"))

    cmd = run.call_args.args[0]
    searched = "/tmp/ws" if workspace_only else "docs"
    assert cmd[cmd.index("--") :] == ["--", query, searched]
    assert cmd[cmd.index("--format") + 1] == "full"
    assert "--score" in cmd


def test_rag_search_top_k_uses_n_results_flag():
    """top_k maps to gptme-rag's --n-results option, which is the real flag."""
    mock_proc = MagicMock()
    mock_proc.stdout = "results\n"
    with patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run:
        rag_search("query", top_k=3)
    cmd = mock_run.call_args[0][0]
    assert "--top-k" not in cmd
    assert cmd[cmd.index("--n-results") + 1] == "3"


def test_rag_search_return_full_requests_full_format():
    """return_full asks gptme-rag for full content, not just raw output."""
    mock_proc = MagicMock()
    mock_proc.stdout = "results\n"
    with patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run:
        rag_search("query", return_full=True)
    cmd = mock_run.call_args[0][0]
    assert cmd[cmd.index("--format") + 1] == "full"
    assert "--raw" in cmd


def test_rag_status_no_project_calls_cli():
    """Without project, delegates to gptme-rag status CLI."""
    mock_proc = MagicMock()
    mock_proc.stdout = "Index contains 42 documents\n"
    with patch("gptme.tools.rag._run_rag_cmd", return_value=mock_proc) as mock_run:
        result = rag_status()
    assert "42 documents" in result
    cmd = mock_run.call_args[0][0]
    assert cmd == ["gptme-rag", "status"]


def test_rag_status_with_project_not_found(tmp_path):
    """project status reports missing index cleanly when dir doesn't exist."""
    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        result = rag_status(project="myproject")
    assert "not found" in result
    assert "myproject" in result


def test_rag_status_with_project_found(tmp_path):
    """project status reports directory info when the index dir exists."""
    project_dir = (
        tmp_path / "rag" / "projects-v2" / hashlib.sha256(b"myproject").hexdigest()
    )
    project_dir.mkdir(parents=True)
    (project_dir / "chroma.sqlite3").write_bytes(b"x" * 1024)

    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        result = rag_status(project="myproject")

    assert "myproject" in result
    assert str(project_dir) in result


def test_project_isolation(tmp_path):
    """Index in project A must not appear when searching project B."""
    calls = []

    def fake_run_rag_cmd(cmd):
        calls.append(cmd[:])
        proc = MagicMock()
        proc.stdout = "results\n"
        return proc

    with (
        patch("gptme.tools.rag.get_data_dir", return_value=tmp_path),
        patch("gptme.tools.rag._run_rag_cmd", side_effect=fake_run_rag_cmd),
    ):
        rag_index(".", project="projectA")
        rag_search("query", project="projectB")

        index_cmd, search_cmd = calls
        # Both commands use --persist-dir
        assert "--persist-dir" in index_cmd
        assert "--persist-dir" in search_cmd

        # The persist dirs must differ between project A and project B
        idx_persist = index_cmd[index_cmd.index("--persist-dir") + 1]
        search_persist = search_cmd[search_cmd.index("--persist-dir") + 1]
        assert idx_persist != search_persist

        # Global search (no project) must not pass --persist-dir at all
        calls.clear()
        rag_search("query")
        global_cmd = calls[0]
        assert "--persist-dir" not in global_cmd


@pytest.mark.parametrize(
    "names",
    [
        ["client/a", "client_a", "client\\a"],
        ["client b", "client_b", "client  b", "client\tb"],
        [".", "..", "default", "___"],
        ["client!", "client?", "client_", "client"],
        ["Alpha", "alpha", "βeta", "beta"],
    ],
)
def test_project_identities_are_distinct_stable_and_confined(tmp_path, names):
    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        paths = [_project_persist_dir(name) for name in names]
        assert len(set(paths)) == len(names)
        for name, path in zip(names, paths, strict=True):
            assert path is not None
            assert path == _project_persist_dir(name)
            assert path.resolve().is_relative_to((tmp_path / "rag").resolve())


@pytest.mark.parametrize(
    "project", ["client/a", "client_a", "client b", "client_b", "..", "default"]
)
def test_project_operations_agree_and_do_not_reuse_legacy(tmp_path, project, caplog):
    legacy = tmp_path / "rag" / _sanitize_project_name(project)
    legacy.mkdir(parents=True)
    marker = legacy / "legacy-data"
    marker.write_bytes(b"ambiguous old index; never select or mutate")
    proc = MagicMock(stdout="ok\n")
    with (
        patch("gptme.tools.rag.get_data_dir", return_value=tmp_path),
        patch("gptme.tools.rag._run_rag_cmd", return_value=proc) as run,
    ):
        selected = _project_persist_dir(project)
        assert selected is not None and selected != legacy
        assert not selected.exists()
        for _ in range(2):
            rag_index(".", project=project)
            rag_search("token", project=project)
            for call in run.call_args_list:
                cmd = call.args[0]
                assert cmd[cmd.index("--persist-dir") + 1] == str(selected)
            assert str(selected) in rag_status(project=project)
            assert "not found" in rag_status(project=project)
        selected.mkdir(parents=True)
        (selected / "new-data").write_bytes(b"new index")
        assert str(selected) in rag_status(project=project)
        assert "Storage files: 1" in rag_status(project=project)
    assert marker.read_bytes() == b"ambiguous old index; never select or mutate"
    assert list(legacy.iterdir()) == [marker]
    assert "rebuild" in caplog.text.lower()


@pytest.mark.parametrize("project", [None, ""])
def test_global_project_semantics_unchanged(project):
    proc = MagicMock(stdout="ok\n")
    with patch("gptme.tools.rag._run_rag_cmd", return_value=proc) as run:
        rag_index(".", project=project)
        rag_search("token", project=project)
        rag_status(project=project)
    assert all("--persist-dir" not in call.args[0] for call in run.call_args_list)


def test_project_identity_is_bounded_for_long_names(tmp_path):
    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        path = _project_persist_dir("long/project/" * 1000)
    assert path is not None
    assert len(path.name.encode()) <= 255
    path.mkdir(parents=True)


@pytest.mark.parametrize("project", ["projects-v2", "projects-v2.", "projects-v2!"])
@pytest.mark.parametrize("has_legacy_index", [False, True])
def test_project_namespace_only_warns_for_actual_legacy_index(
    tmp_path, caplog, project, has_legacy_index
):
    namespace = tmp_path / "rag" / "projects-v2"
    new_index = namespace / hashlib.sha256(b"another project").hexdigest()
    new_index.mkdir(parents=True)
    (new_index / "chroma.sqlite3").write_bytes(b"new project index")
    if has_legacy_index:
        (namespace / "chroma.sqlite3").write_bytes(b"legacy project index")
    before = {
        path: path.read_bytes() for path in namespace.rglob("*") if path.is_file()
    }

    with patch("gptme.tools.rag.get_data_dir", return_value=tmp_path):
        selected = _project_persist_dir(project)

    assert selected == namespace / hashlib.sha256(project.encode("utf-8")).hexdigest()
    assert ("Legacy RAG index" in caplog.text) == has_legacy_index
    assert {
        path: path.read_bytes() for path in namespace.rglob("*") if path.is_file()
    } == before


def test_rag_init_hint_names_the_real_cause(tmp_path):
    """Installed but switched off: the hint points at the config, not the install."""
    from gptme.tools.rag import init

    with patch("gptme.tools.rag._has_gptme_rag", return_value=False):
        assert "uv tool install" in (init().available_hint or "")
    with (
        patch("gptme.tools.rag._has_gptme_rag", return_value=True),
        patch("gptme.tools.rag.get_project_gptme_dir", return_value=tmp_path),
        patch("gptme.tools.rag.get_project_config") as mock_config,
    ):
        mock_config.return_value.rag = RagConfig(enabled=False)
        spec = init()
    assert not spec.is_available
    assert "enabled = true" in (spec.available_hint or "")
    # The setting is withheld until the project is approved.
    assert "approve the project" in (spec.available_hint or "")


def test_indexing_may_take_longer_than_a_search():
    """200 short notes need minutes on two CPU cores; a search does not."""
    from gptme.tools.rag import rag_index, rag_search

    with patch("gptme.tools.rag.subprocess.run") as run:
        rag_search("boiler")
        search_timeout = run.call_args.kwargs["timeout"]
        rag_index("notes")
        assert run.call_args.kwargs["timeout"] >= 30 * 60 > search_timeout


@pytest.mark.parametrize(
    ("project", "advice"),
    [(None, "gptme-util context index"), ("notes", "rag_index(PATH, project=")],
)
def test_search_without_an_index_says_so(project, advice):
    """No Python traceback from the gptme-rag command."""
    from gptme.tools.rag import rag_search

    stderr = (
        "Traceback (most recent call last):\n  File ...\n"
        "RuntimeError: Collection 'default' could not be opened and recreation is "
        "disabled for this command; not creating or deleting it. "
        "Error: Collection [default] does not exist\n"
    )
    error = subprocess.CalledProcessError(1, ["gptme-rag"], stderr=stderr)
    with (
        patch("gptme.tools.rag.subprocess.run", side_effect=error),
        pytest.raises(RuntimeError) as exc,
    ):
        rag_search("boiler", project=project)
    assert advice in str(exc.value)
    assert "Traceback" not in str(exc.value)


def test_context_index_reports_a_failure_without_a_traceback(tmp_path):
    from click.testing import CliRunner

    from gptme.cli.util import main

    with (
        patch("gptme.tools.rag._has_gptme_rag", return_value=True),
        patch("gptme.tools.rag.rag_index", side_effect=RuntimeError("no space left")),
    ):
        result = CliRunner().invoke(main, ["context", "index", str(tmp_path)])
    assert result.exit_code == 1
    assert "Error: no space left" in result.output
    assert isinstance(result.exception, SystemExit)
