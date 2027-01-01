"""Tests for the gptme-util CLI."""

import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.logmanager import ConversationMeta
from gptme.profiles import Profile


def test_tokens_count(tmp_path):
    """Test the tokens count command."""
    runner = CliRunner()

    # Test basic token counting
    result = runner.invoke(main, ["tokens", "count", "Hello, world!"])
    assert result.exit_code == 0
    assert "Token count" in result.output
    assert "gpt-4" in result.output  # default model

    # Provider-prefixed model names (gptme's canonical "provider/model" form)
    # must count, not error. Regression: tiktoken doesn't know the "openai/"
    # prefix, so the old raw encoding_for_model() rejected valid models.
    result = runner.invoke(
        main, ["tokens", "count", "--model", "openai/gpt-4o", "Hello, world!"]
    )
    assert result.exit_code == 0
    assert "Token count" in result.output
    m = re.search(r"Token count [^:]+: (\d+)", result.output)
    assert m and int(m.group(1)) > 0

    # Models tiktoken doesn't natively recognize fall back to an estimate
    # (cl100k_base) rather than erroring — a counter should count, not refuse.
    result = runner.invoke(
        main, ["tokens", "count", "--model", "anthropic/claude-3-5-sonnet", "test"]
    )
    assert result.exit_code == 0
    assert "Token count" in result.output
    m = re.search(r"Token count [^:]+: (\d+)", result.output)
    assert m and int(m.group(1)) > 0

    # Provider-prefixed models needing prefix-strip (e.g. openai/o1) should
    # get the correct encoding (o200k_base), not fall back to cl100k_base.
    result = runner.invoke(main, ["tokens", "count", "--model", "openai/o1", "test"])
    assert result.exit_code == 0
    assert "Token count" in result.output
    m = re.search(r"Token count [^:]+: (\d+)", result.output)
    assert m and int(m.group(1)) > 0

    # Test file input
    tmp_file = Path(tmp_path) / "test.txt"
    tmp_file.write_text("Hello from file!")
    result = runner.invoke(main, ["tokens", "count", "-f", str(tmp_file)])
    assert result.exit_code == 0
    assert "Token count" in result.output

    # Test no input: should exit nonzero (error), not silently succeed
    result = runner.invoke(main, ["tokens", "count"], input="")
    assert result.exit_code != 0
    assert "No text provided" in result.output

    # Test stdin via "-" argument (Unix convention: "-" means read from stdin)
    result = runner.invoke(main, ["tokens", "count", "-"], input="Hello, world!")
    assert result.exit_code == 0
    assert "Token count" in result.output
    # Should count actual tokens, not 1 (the dash character)
    count = int(result.output.split(": ", 1)[1].strip())
    assert count > 1

    # Test directory passed to --file: should fail cleanly, not raise
    # IsADirectoryError as an uncaught traceback.
    result = runner.invoke(main, ["tokens", "count", "-f", str(tmp_path)])
    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "is a directory" in result.output.lower()

    # Test `--file -` reads from stdin (Unix convention: '-' as file = stdin).
    # Regression: prior to allow_dash=True on --file, this failed with
    # click.Path validation ("File '-' does not exist") even though the
    # error message advertised '-' for stdin.
    result = runner.invoke(
        main, ["tokens", "count", "-f", "-"], input="stdin via file flag"
    )
    assert result.exit_code == 0
    assert "Token count" in result.output
    count = int(result.output.split(": ", 1)[1].strip())
    assert count > 1

    # Test `--file -` with empty stdin: should still error with the same
    # "No text provided" path, not crash with click validation or
    # FileNotFoundError.
    result = runner.invoke(main, ["tokens", "count", "-f", "-"], input="")
    assert result.exit_code == 1
    assert "No text provided" in result.output

    # Unknown model → warning emitted on stderr (count still succeeds on stdout).
    result = runner.invoke(
        main, ["tokens", "count", "--model", "claude-3-5-sonnet", "hello"]
    )
    assert result.exit_code == 0
    assert "Token count" in result.stdout
    assert "No native tokenizer" in result.stderr
    assert "count is an estimate" in result.stderr
    assert "cl100k_base" not in result.stderr

    # Known model → no warning emitted.
    result = runner.invoke(main, ["tokens", "count", "--model", "gpt-4o", "hello"])
    assert result.exit_code == 0
    assert "Token count" in result.stdout
    assert result.stderr == ""

    # Routed OpenAI model names retain native tokenizer detection.
    result = runner.invoke(
        main,
        [
            "tokens",
            "count",
            "--model",
            "requesty/openai/gpt-4o-mini",
            "hello",
        ],
    )
    assert result.exit_code == 0
    assert "Token count" in result.stdout
    assert result.stderr == ""

    # A custom model merely containing a known model name remains unknown.
    result = runner.invoke(
        main, ["tokens", "count", "--model", "local/gpt-4o-gguf", "hello"]
    )
    assert result.exit_code == 0
    assert "Token count" in result.stdout
    assert "No native tokenizer" in result.stderr

    # Both --file and text argument provided → file takes precedence + warning.
    tmp_file2 = Path(tmp_path) / "file2.txt"
    tmp_file2.write_text("from file")
    result = runner.invoke(
        main, ["tokens", "count", "-f", str(tmp_file2), "text arg ignored"]
    )
    assert result.exit_code == 0
    assert "Token count" in result.stdout
    assert "text argument ignored" in result.stderr


def test_chats_list(tmp_path, mocker):
    """Test the chats list command."""
    runner = CliRunner()

    mocker.patch("gptme.tools.browser.browser", "playwright")

    # Create test conversations
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    # Mock list_conversations at the package level (picked up by lazy imports in tools/chats.py)
    mocker.patch("gptme.logmanager.list_conversations", return_value=[])

    # Test empty list
    result = runner.invoke(main, ["chats", "list"])
    assert result.exit_code == 0
    assert "No conversations found" in result.output
    assert "Using browser tool with" not in result.output

    # Create test conversation files with names that won't be filtered
    conv1_dir = logs_dir / "2024-01-01-chat-one"
    conv1_dir.mkdir()
    (conv1_dir / "conversation.jsonl").write_text(
        '{"role": "user", "content": "hello", "timestamp": "2024-01-01T00:00:00"}\n'
    )

    conv2_dir = logs_dir / "2024-01-01-chat-two"
    conv2_dir.mkdir()
    (conv2_dir / "conversation.jsonl").write_text(
        '{"role": "user", "content": "hello", "timestamp": "2024-01-01T00:00:00"}\n'
        '{"role": "assistant", "content": "hi", "timestamp": "2024-01-01T00:00:01"}\n'
    )

    # Create ConversationMeta objects for our test conversations

    conv1 = ConversationMeta(
        id="2024-01-01-chat-one",
        name="Chat One",
        path=str(conv1_dir / "conversation.jsonl"),
        created=time.time(),
        modified=time.time(),
        messages=1,
        branches=1,
        workspace=".",
    )
    conv2 = ConversationMeta(
        id="2024-01-01-chat-two",
        name="Chat Two",
        path=str(conv2_dir / "conversation.jsonl"),
        created=time.time(),
        modified=time.time(),
        messages=2,
        branches=1,
        workspace=".",
    )

    # Update the mock to return our test conversations
    mocker.patch("gptme.logmanager.list_conversations", return_value=[conv1, conv2])

    # Test with conversations
    result = runner.invoke(main, ["chats", "list"])
    assert result.exit_code == 0
    assert "Chat One" in result.output
    assert "Chat Two" in result.output
    assert "(1 msgs)" in result.output  # First chat has 1 message
    assert "(2 msgs)" in result.output  # Second chat has 2 messages
    assert "Using browser tool with" not in result.output


def test_chats_list_negative_limit():
    """A negative --limit should be rejected cleanly, not crash islice()."""
    runner = CliRunner()

    # Both plain and --json paths funnel through list_conversations(limit),
    # which previously passed a negative limit straight to islice() (ValueError).
    for extra in ([], ["--json"]):
        result = runner.invoke(main, ["chats", "list", "--limit", "-5", *extra])
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        # click.IntRange emits a clear range-violation message
        assert "-5" in result.output


def test_chats_read_nonexistent_exits_nonzero(tmp_path, monkeypatch):
    """Reading a missing conversation should fail (exit!=0), like rename/send/export.

    Previously `chats read` delegated to read_chat() which only printed
    "not found" and returned, so the CLI exited 0 on an error.
    """
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    runner = CliRunner()

    result = runner.invoke(main, ["chats", "read", "no-such-conversation"])
    assert result.exit_code != 0
    assert "not found" in result.output
    assert "Traceback" not in result.output


def test_chats_read_too_long_id_exits_cleanly(tmp_path, monkeypatch):
    """``chats read`` with a >255-byte ID must exit non-zero without an OSError traceback.

    Passing a 300-character ID previously caused ``OSError: [Errno 36] File name too long``
    to bubble up unhandled from ``Path.exists()`` inside the command.
    """
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    runner = CliRunner()

    long_id = "a" * 300
    result = runner.invoke(main, ["chats", "read", long_id])
    assert result.exit_code != 0
    assert "not found" in result.output
    assert "Traceback" not in result.output
    assert "OSError" not in result.output


def test_chats_read_dot_id_exits_cleanly(tmp_path, monkeypatch):
    """``chats read .`` must exit non-zero without accessing the logs root directory.

    A single-dot ID resolves to the logs root directory itself, which can exist and
    cause ``chats_send``/``chats_export`` to operate on the whole log tree.
    """
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    runner = CliRunner()

    result = runner.invoke(main, ["chats", "read", "."])
    assert result.exit_code != 0
    assert "not found" in result.output
    assert "Traceback" not in result.output


def test_chats_read_finds_conversation_beyond_recent_limit(tmp_path, monkeypatch):
    """`chats read` must find any conversation, not just the 20 most recent.

    read_chat() used list_conversations() (default limit 20), so reading an
    older conversation by id reported it as "not found" even though it existed.
    """
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    runner = CliRunner()

    # Create 25 conversations with strictly increasing mtimes so recency order
    # is deterministic; the oldest sits well outside the old 20-conversation window.
    target_id = "0000-01-01-oldest-chat"
    base = time.time() - 10_000
    for i in range(25):
        conv_id = "0000-01-01-oldest-chat" if i == 0 else f"2026-01-01-chat-{i:02d}"
        conv_dir = tmp_path / conv_id
        conv_dir.mkdir()
        jsonl = conv_dir / "conversation.jsonl"
        jsonl.write_text(
            '{"role": "user", "content": "hello", "timestamp": "2026-01-01T00:00:00+00:00"}\n'
        )
        # i=0 (target) is the oldest, i=24 the newest.
        os.utime(jsonl, (base + i, base + i))

    result = runner.invoke(main, ["chats", "read", target_id])
    assert result.exit_code == 0, result.output
    assert "not found" not in result.output
    assert target_id in result.output


def test_chats_search_matches_and_context_options(tmp_path, monkeypatch, mocker):
    """`chats search` should honor --matches and line-based --context."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    mocker.patch("gptme.cli.cmd_chats.get_tools", return_value=[SimpleNamespace()])
    runner = CliRunner()

    conv_dir = tmp_path / "2026-01-01-demo"
    conv_dir.mkdir()
    (conv_dir / "conversation.jsonl").write_text(
        '{"role": "user", "content": "before\\nneedle first\\nafter", "timestamp": "2026-01-01T00:00:00+00:00"}\n'
        '{"role": "assistant", "content": "one\\nneedle second\\ntwo", "timestamp": "2026-01-01T00:00:01+00:00"}\n'
    )

    result = runner.invoke(
        main,
        ["chats", "search", "needle", "--matches", "2", "--context", "1"],
    )

    assert result.exit_code == 0, result.output
    assert "Match 1 (message 1, user):" in result.output
    assert "Match 2 (message 2, assistant):" in result.output
    assert "1| before" in result.output
    assert "2| **needle** first" in result.output
    assert "1| one" in result.output
    assert "2| **needle** second" in result.output


def test_chats_search_scans_history_before_applying_limit(
    tmp_path, monkeypatch, mocker
):
    """Search limits matching conversations, not the history scan."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    mocker.patch("gptme.cli.cmd_chats.get_tools", return_value=[SimpleNamespace()])
    runner = CliRunner()

    base = time.time() - 10_000
    for index in range(12):
        conv_id = f"2026-01-01-chat-{index:02d}"
        conv_dir = tmp_path / conv_id
        conv_dir.mkdir()
        metadata = (
            {
                "model": "test-model",
                "cost": 0.125,
                "usage": {"input_tokens": 10, "output_tokens": 4},
            }
            if index == 1
            else None
        )
        message: dict[str, object] = {
            "role": "user",
            "content": "history-needle" if index < 2 else "unmatched",
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
        if metadata:
            message["metadata"] = metadata
        (conv_dir / "conversation.jsonl").write_text(json.dumps(message) + "\n")
        # The two matching conversations are older than the ten unmatched ones.
        os.utime(conv_dir / "conversation.jsonl", (base + index, base + index))

    # Matching test output must remain excluded from native user history.
    test_dir = tmp_path / "test-ignored-match"
    test_dir.mkdir()
    (test_dir / "conversation.jsonl").write_text(
        json.dumps(
            {
                "role": "user",
                "content": "history-needle",
                "timestamp": "2026-01-01T00:00:00+00:00",
            }
        )
        + "\n"
    )
    os.utime(test_dir / "conversation.jsonl", (base + 100, base + 100))

    text_result = runner.invoke(
        main, ["chats", "search", "history-needle", "--limit", "1"]
    )
    assert text_result.exit_code == 0, text_result.output
    assert "2026-01-01-chat-01" in text_result.output
    assert "2026-01-01-chat-00" not in text_result.output
    assert "test-ignored-match" not in text_result.output
    assert "Search results for 'history-needle' (showing 1):" in text_result.output
    assert "(2 conversations, showing 1)" not in text_result.output

    json_result = runner.invoke(
        main, ["chats", "search", "history-needle", "--limit", "1", "--json"]
    )
    assert json_result.exit_code == 0, json_result.output
    results = json.loads(json_result.output)
    assert [result["id"] for result in results] == ["2026-01-01-chat-01"]
    assert all(result["matches"] == 1 for result in results)
    assert results[0]["model"] == "test-model"
    assert results[0]["total_cost"] == 0.125
    assert results[0]["total_input_tokens"] == 10
    assert results[0]["total_output_tokens"] == 4
    assert "test-ignored-match" not in json_result.output


def test_chats_read_start_and_context_options(tmp_path, monkeypatch, mocker):
    """`chats read` should include prior messages when --context is requested."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    mocker.patch("gptme.cli.cmd_chats.get_tools", return_value=[SimpleNamespace()])
    runner = CliRunner()

    conv_id = "2026-01-01-demo"
    conv_dir = tmp_path / conv_id
    conv_dir.mkdir()
    (conv_dir / "conversation.jsonl").write_text(
        '{"role": "user", "content": "first line", "timestamp": "2026-01-01T00:00:00+00:00"}\n'
        '{"role": "assistant", "content": "second line", "timestamp": "2026-01-01T00:00:01+00:00"}\n'
        '{"role": "user", "content": "third line", "timestamp": "2026-01-01T00:00:02+00:00"}\n'
    )

    result = runner.invoke(
        main,
        ["chats", "read", conv_id, "--start", "2", "--context", "1", "--limit", "2"],
    )

    assert result.exit_code == 0, result.output
    assert f"Reading conversation: {conv_id} ({conv_id})" in result.output
    assert "1. User: first line" in result.output
    assert "2. Assistant: second line" in result.output
    assert "3. User: third line" not in result.output


def test_context_index_and_retrieve(tmp_path):
    """Test the context index and retrieve commands."""
    # Skip if gptme-rag not available
    from gptme.tools.rag import _has_gptme_rag

    if not _has_gptme_rag():
        pytest.skip("gptme-rag not available")

    # Create a test file
    test_file = tmp_path / "test.txt"
    test_file.write_text("Hello, world!")

    runner = CliRunner()
    result = runner.invoke(main, ["context", "index", str(test_file)])

    assert result.exit_code == 0
    indexed = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.output)
    indexed = re.sub(r"\x1b\]8;.*?(?:\x1b\\|\x07)", "", indexed).lower()
    assert "indexed 1" in indexed

    # Indexing is isolated; retrieval ranking is not — the global RAG store
    # can outrank this file. Keep CLI exit-code coverage; xfail only the
    # content assertion when the shared index interferes.
    result = runner.invoke(main, ["context", "retrieve", "test query"])
    assert result.exit_code == 0
    if result.output.count("Hello, world!") == 0:
        pytest.xfail(
            "shared RAG index ranks other documents above the isolated test file"
        )

    result = runner.invoke(main, ["context", "retrieve", "--full", "test query"])
    assert result.exit_code == 0
    if result.output.count("Hello, world!") == 0:
        pytest.xfail(
            "shared RAG index ranks other documents above the isolated test file"
        )


def _runner_separate_stderr() -> CliRunner:
    # Click < 8.2 defaults to mix_stderr=True; Click 8.2 removed that kwarg
    # and separates streams by default. Use try/except to handle both.
    try:
        return CliRunner(mix_stderr=False)  # type: ignore[call-arg]
    except TypeError:
        return CliRunner()


def test_prompts_expand_ignores_disable_path_include(tmp_path, monkeypatch):
    """`prompts expand` should still show path expansion under disabled include env.

    The command is an inspection/debugging surface for path expansion itself, so
    it must not inherit the ambient automation env that disables expansion in
    normal chat prompts.
    """
    runner = CliRunner()
    test_file = tmp_path / "hello.txt"
    test_file.write_text("attached-content-marker\n")

    monkeypatch.setenv("GPTME_DISABLE_PATH_INCLUDE", "1")
    result = runner.invoke(main, ["prompts", "expand", f"@{test_file}"])

    assert result.exit_code == 0
    assert "attached-content-marker" in result.output
    assert str(test_file) in result.output
    assert os.environ["GPTME_DISABLE_PATH_INCLUDE"] == "1"


def test_prompts_expand_warns_on_missing_path(tmp_path, monkeypatch):
    """Missing explicit paths warn on stderr; stdout stays the unexpanded path."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    missing = "/nonexistent/gptme-prompts-expand-missing.txt"

    result = runner.invoke(main, ["prompts", "expand", missing])

    assert result.exit_code == 0
    assert f"warning: path not found, not expanded: {missing}" in result.stderr
    assert missing in result.stdout
    assert "warning:" not in result.stdout


def test_prompts_expand_no_warning_for_existing_path(tmp_path, monkeypatch):
    """Existing files expand on stdout and do not emit a missing-path warning."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    test_file = tmp_path / "hello.txt"
    test_file.write_text("attached-content-marker\n")

    result = runner.invoke(main, ["prompts", "expand", f"@{test_file}"])

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "attached-content-marker" in result.stdout
    assert str(test_file) in result.stdout


def test_prompts_expand_warns_on_parent_relative_and_windows_paths(
    tmp_path, monkeypatch
):
    """Whole-prompt parent-relative and Windows drive paths still warn."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()

    parent = runner.invoke(
        main, ["prompts", "expand", "../gptme-definitely-missing.txt"]
    )
    windows = runner.invoke(
        main, ["prompts", "expand", "C:/gptme-definitely-missing.txt"]
    )

    assert parent.exit_code == 0
    assert windows.exit_code == 0
    assert "warning: path not found, not expanded: ../gptme-definitely-missing.txt" in (
        parent.stderr
    )
    assert "warning: path not found, not expanded: C:/gptme-definitely-missing.txt" in (
        windows.stderr
    )
    assert "warning:" not in parent.stdout
    assert "warning:" not in windows.stdout


def test_prompts_expand_skips_slash_commands(tmp_path, monkeypatch):
    """Slash commands are not missing files — include_paths skips them too."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()

    result = runner.invoke(main, ["prompts", "expand", "/shell"])

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "/shell" in result.stdout


def test_prompts_expand_warns_on_single_component_missing_path(tmp_path, monkeypatch):
    """Single-component absolute paths are files, not slash commands."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    missing = "/nonexistent"

    result = runner.invoke(main, ["prompts", "expand", missing])

    assert result.exit_code == 0
    assert f"warning: path not found, not expanded: {missing}" in result.stderr
    assert missing in result.stdout
    assert "warning:" not in result.stdout


def test_prompts_expand_mixed_prompt_does_not_warn(tmp_path, monkeypatch):
    """Heuristic mixed text stays silent even if a later token looks like a path."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    first = "/tmp" if Path("/tmp").exists() else "/nonexistent-cmd-lookalike"
    missing = "/nonexistent/gptme-prompts-expand-later.txt"

    result = runner.invoke(main, ["prompts", "expand", first, missing])

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "warning:" not in result.stdout


def test_prompts_expand_mixed_relative_path_no_warning(tmp_path, monkeypatch):
    """Expand README; missing ./file.txt in the same sentence is not a warning."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "README.md").write_text("hello from readme\n")
    runner = _runner_separate_stderr()

    result = runner.invoke(
        main,
        ["prompts", "expand", "see @README.md about something about a ./file.txt"],
    )

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "hello from readme" in result.stdout


def test_prompts_expand_relative_to_other_path_no_warning(tmp_path, monkeypatch):
    """./file.txt next to proj/README.md may be relative to proj, not cwd."""
    monkeypatch.chdir(tmp_path)
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "README.md").write_text("proj readme\n")
    runner = _runner_separate_stderr()

    result = runner.invoke(
        main,
        ["prompts", "expand", "see @proj/README.md about something about a ./file.txt"],
    )

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "proj readme" in result.stdout


def test_prompts_expand_plain_text_no_warning(tmp_path, monkeypatch):
    """Bare words are not paths and must not warn."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()

    result = runner.invoke(main, ["prompts", "expand", "hello"])

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "hello" in result.stdout


def test_prompts_expand_warns_on_quoted_path_with_spaces(tmp_path, monkeypatch):
    """A single Click argument with spaces is still one explicit path."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    missing = str(tmp_path / "missing file.txt")

    result = runner.invoke(main, ["prompts", "expand", missing])

    assert result.exit_code == 0
    assert f"warning: path not found, not expanded: {missing}" in result.stderr
    assert missing in result.stdout
    assert "warning:" not in result.stdout


def test_prompts_expand_warns_on_relative_and_dotted_dir_spaced_paths(
    tmp_path, monkeypatch
):
    """A dot from `./`, `../`, or a directory component is not prose."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    dotted_dir = tmp_path / "v1.2"
    dotted_dir.mkdir()

    for missing in (
        "./missing file.txt",
        "../missing file.txt",
        str(dotted_dir / "missing file.txt"),
    ):
        result = runner.invoke(main, ["prompts", "expand", missing])

        assert result.exit_code == 0
        assert f"warning: path not found, not expanded: {missing}" in result.stderr
        assert "warning:" not in result.stdout


def test_prompts_expand_no_warning_for_existing_path_with_trailing_punct(
    tmp_path, monkeypatch
):
    """Trailing punctuation is stripped by path discovery; do not false-warn."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    test_file = tmp_path / "hello.txt"
    test_file.write_text("attached-content-marker\n")

    result = runner.invoke(main, ["prompts", "expand", f"@{test_file}."])

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "attached-content-marker" in result.stdout


def test_prompts_expand_quoted_mixed_prose_starting_with_path_no_warning(
    tmp_path, monkeypatch
):
    """Quoted mixed prose that starts with a path prefix stays silent."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()

    result = runner.invoke(
        main, ["prompts", "expand", "./missing.txt is discussed here"]
    )

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "warning:" not in result.stdout


def test_prompts_expand_quoted_mixed_prose_with_dotted_dir_no_warning(
    tmp_path, monkeypatch
):
    """A dot in a directory component still marks the first token as file-ish."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    missing = f"{tmp_path}/v1.2/readme is discussed here"

    result = runner.invoke(main, ["prompts", "expand", missing])

    assert result.exit_code == 0
    assert "warning:" not in result.stderr
    assert "warning:" not in result.stdout


def test_prompts_expand_warns_on_missing_path_with_trailing_punct(
    tmp_path, monkeypatch
):
    """A missing explicit path still warns after trailing-punctuation strip."""
    monkeypatch.chdir(tmp_path)
    runner = _runner_separate_stderr()
    missing = "/nonexistent/gptme-prompts-expand-missing.txt."

    result = runner.invoke(main, ["prompts", "expand", missing])

    assert result.exit_code == 0
    assert f"warning: path not found, not expanded: {missing}" in result.stderr
    assert "warning:" not in result.stdout


def test_chats_send(tmp_path, monkeypatch):
    """Test queueing a prompt for an existing conversation."""
    runner = CliRunner()

    logs_dir = tmp_path / "logs"
    conv_dir = logs_dir / "chat-123"
    conv_dir.mkdir(parents=True)

    monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logs_dir)

    result = runner.invoke(main, ["chats", "send", "chat-123", "follow", "up"])

    assert result.exit_code == 0
    assert "Queued prompt for 'chat-123'" in result.output

    queue_path = conv_dir / "prompt-queue.jsonl"
    records = [json.loads(line) for line in queue_path.read_text().splitlines()]
    assert [record["content"] for record in records] == ["follow up"]


def test_chats_send_help_mentions_queued_follow_up_flow():
    """Test that chats send help explains the queued-follow-up workflow."""
    import re

    runner = CliRunner()

    result = runner.invoke(main, ["chats", "send", "--help"])

    assert result.exit_code == 0
    help_text = " ".join(result.output.lower().split())
    assert re.search(r"queue.*prompt", help_text)
    assert re.search(r"running conversation|gptme process.*busy", help_text)


def test_tools_list(mocker):
    """Test the tools list command."""
    import json

    runner_cls: Any = CliRunner
    try:
        runner = runner_cls(mix_stderr=False)
    except TypeError:
        runner = runner_cls()

    mocker.patch("gptme.tools.browser.browser", "playwright")

    # Test basic list
    result = runner.invoke(main, ["tools", "list"])
    assert "Available tools" in result.output
    assert result.exit_code == 0
    assert "\x1b[" not in result.output
    assert "Using browser tool with" not in result.output
    assert "Failed to register hook" not in getattr(result, "stderr", "")

    # Test langtags
    result = runner.invoke(main, ["tools", "list", "--langtags"])
    assert result.exit_code == 0
    assert "language tags" in result.output.lower()

    # Test JSON output
    result = runner.invoke(main, ["tools", "list", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) > 0
    # Check required fields (stable schema — all keys always present)
    tool = data[0]
    assert "name" in tool
    assert "desc" in tool
    assert "available" in tool
    assert isinstance(tool["available"], bool)
    assert "block_types" in tool
    assert isinstance(tool["block_types"], list)
    assert "functions" in tool
    assert isinstance(tool["functions"], list)
    assert "commands" in tool
    assert isinstance(tool["commands"], list)
    assert "is_mcp" in tool
    assert isinstance(tool["is_mcp"], bool)
    # Default --available filter: all tools should be available
    assert all(t["available"] for t in data)

    # Test JSON with --all (includes unavailable)
    result = runner.invoke(main, ["tools", "list", "--all", "--json"])
    assert result.exit_code == 0
    data_all = json.loads(result.output)
    assert isinstance(data_all, list)
    assert len(data_all) >= len(data)


def test_tools_info():
    """Test the tools info command."""
    import json

    runner = CliRunner()

    # Test valid tool
    result = runner.invoke(main, ["tools", "info", "ipython"])
    assert result.exit_code == 0
    assert "# ipython" in result.output
    assert "Status:" in result.output
    assert "## Instructions" in result.output

    # Test invalid tool
    result = runner.invoke(main, ["tools", "info", "nonexistent-tool"])
    assert result.exit_code != 0  # returns non-zero for not found tool
    assert "not found" in result.output

    # Error message must only list tools whose dependencies are installed
    from gptme.tools import get_available_tools as _get_available_tools

    available_in_env = {t.name for t in _get_available_tools() if t.is_available}
    listed_in_error = {
        line.strip().lstrip("- ")
        for line in result.output.splitlines()
        if line.strip().startswith("- ")
    }
    assert listed_in_error.issubset(available_in_env), (
        f"tools info error lists unavailable tools: {listed_in_error - available_in_env}"
    )

    # Test JSON output (stable schema — instructions/examples always present)
    result = runner.invoke(main, ["tools", "info", "shell", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["instructions"]
    assert "{%" not in data["instructions"]
    assert data["name"] == "shell"
    assert data["available"] is True
    assert "instructions" in data
    assert isinstance(data["instructions"], str)
    assert len(data["instructions"]) > 0
    assert "examples" in data
    assert isinstance(data["examples"], str)
    assert "is_mcp" in data
    assert isinstance(data["is_mcp"], bool)


def test_tools_commands_survive_a_broken_plugin(monkeypatch: pytest.MonkeyPatch):
    """A plugin that crashes on load is reported, and the built-in tools still show."""

    def boom() -> None:
        print("plugin noise")
        raise RuntimeError("plugin startup exploded")

    monkeypatch.setattr("gptme.init._init_plugins", boom)
    runner_cls: Any = CliRunner
    try:
        runner = runner_cls(mix_stderr=False)
    except TypeError:  # click >= 8.2 always keeps them apart
        runner = runner_cls()

    for args in (["list", "--langtags"], ["info", "shell"], ["list", "--json"]):
        result = runner.invoke(main, ["tools", *args])
        assert result.exit_code == 0, result.output
        assert "shell" in result.stdout
        assert "plugin noise" not in result.stdout
        assert "plugin startup exploded" in result.stderr


def test_tools_json_ignores_log_handlers_bound_to_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """A plugin warning logged to the real stdout must not precede the JSON."""
    import logging
    import sys

    log = logging.getLogger("gptme.plugins")
    monkeypatch.setattr("gptme.init._init_plugins", lambda: log.warning("blocked"))
    handler = logging.StreamHandler(sys.stdout)
    log.addHandler(handler)
    try:
        for args in (["list", "--json"], ["info", "shell", "--json"]):
            main(["tools", *args], standalone_mode=False)
            json.loads(capsys.readouterr().out)
    finally:
        log.removeHandler(handler)


def test_tools_call_loads_plugins(monkeypatch: pytest.MonkeyPatch):
    """``tools call`` reaches the plugin tools that ``tools list`` shows."""
    calls: list[str] = []
    monkeypatch.setattr("gptme.init._init_plugins", lambda: calls.append("plugins"))
    CliRunner().invoke(main, ["tools", "call", "subagent", "nosuchfn"])
    assert calls == ["plugins"]


def test_tools_info_json_invalid_tool_stays_machine_readable():
    """tools info --json should return a JSON error payload for missing tools."""
    import json

    runner = CliRunner()

    result = runner.invoke(main, ["tools", "info", "nonexistent-tool", "--json"])

    assert result.exit_code == 1
    data = json.loads(result.output)
    assert data["tool"] == "nonexistent-tool"
    assert "not found" in data["error"]
    assert "shell" in data["available_tools"]

    # available_tools must only contain tools whose deps are installed
    from gptme.tools import get_available_tools as _get_available_tools

    available_in_env = {t.name for t in _get_available_tools() if t.is_available}
    assert set(data["available_tools"]).issubset(available_in_env), (
        f"JSON available_tools contains unavailable tools: "
        f"{set(data['available_tools']) - available_in_env}"
    )


@pytest.mark.parametrize(
    "args",
    [
        ["tools", "info", "nonexistent-tool"],
        ["tools", "info", "nonexistent-tool", "--json"],
        ["tools", "call", "nonexistent-tool", "fn"],
    ],
    ids=["info-text", "info-json", "call-text"],
)
def test_missing_tool_suggestions_exclude_unavailable(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """Suggestions filter mixed discovery results regardless of host dependencies."""
    discovered = [
        SimpleNamespace(name="unavailable-tool", is_available=False),
        SimpleNamespace(name="available-tool", is_available=True),
    ]
    monkeypatch.setattr("gptme.tools.get_available_tools", lambda **kw: discovered)
    monkeypatch.setattr("gptme.tools.get_tool", lambda name: None)
    monkeypatch.setattr("gptme.tools.init_tools", lambda: None)
    monkeypatch.setattr("gptme.init._init_plugins", lambda: None)

    result = CliRunner().invoke(main, args)

    assert result.exit_code == 1
    if "--json" in args:
        data = json.loads(result.output)
        assert data["tool"] == "nonexistent-tool"
        assert "not found" in data["error"]
        assert data["available_tools"] == ["available-tool"]
    else:
        assert "Tool 'nonexistent-tool' not found. Available tools:" in result.output
        listed = [
            line.strip().removeprefix("- ")
            for line in result.output.splitlines()
            if line.strip().startswith("- ")
        ]
        assert listed == ["available-tool"]


def test_tools_call_non_default_tool():
    """Non-default tools that expose functions must be callable.

    Tools like ``subagent`` are not loaded by default, but they expose
    callable functions and ``tools call`` should still reach them instead of
    reporting the tool as missing. Regression test for the bare ``init_tools()``
    that left non-default tools uncallable.
    """
    runner = CliRunner()

    # subagent is not in the default toolchain but exposes functions.
    # Calling without the required arg should reach the function (and fail on
    # the missing argument), NOT report the tool as not found.
    result = runner.invoke(main, ["tools", "call", "subagent", "subagent_status"])
    assert result.exit_code != 0
    assert "Tool 'subagent' not found" not in result.output
    assert "Error calling function" in result.output

    # Unknown function on a loaded non-default tool lists its functions.
    result = runner.invoke(main, ["tools", "call", "subagent", "nosuchfn"])
    assert result.exit_code != 0
    assert "not found in tool 'subagent'" in result.output
    assert "Available functions" in result.output

    # Genuinely unknown tool still errors and lists available tools.
    result = runner.invoke(main, ["tools", "call", "definitely-not-a-tool", "fn"])
    assert result.exit_code != 0
    assert "not found" in result.output
    assert "Available tools" in result.output


def _call_with_args(
    monkeypatch: pytest.MonkeyPatch, fn, *args: str, verbose: bool = False
):
    tool = SimpleNamespace(
        name="t", is_available=True, functions=[SimpleNamespace(name="f", fn=fn)]
    )
    monkeypatch.setattr("gptme.tools.get_available_tools", lambda **kw: [tool])
    monkeypatch.setattr("gptme.tools.get_tool", lambda name: tool)
    monkeypatch.setattr("gptme.tools.init_tools", lambda **kw: None)
    monkeypatch.setattr("gptme.init._init_plugins", lambda: None)
    flags = [part for arg in args for part in ("--arg", arg)]
    top = ["--verbose"] if verbose else []
    return CliRunner().invoke(main, [*top, "tools", "call", "t", "f", *flags])


def test_tools_call_converts_arguments_to_declared_types(
    monkeypatch: pytest.MonkeyPatch,
):
    """Every value arrived as a string: numbers failed and "false" was true."""
    got: dict = {}

    def fn(
        n: int,
        flag: bool,
        name: str,
        ratio: float | None = None,
        ids: list[str] | None = None,
        size: tuple[int, int] | None = None,
        either: str | float | None = None,
        untyped=None,
        hidden: "NotImportedHere | None" = None,  # type: ignore[name-defined]  # noqa: F821
    ):
        got.update({k: v for k, v in locals().items() if k != "got"})

    result = _call_with_args(
        monkeypatch,
        fn,
        "n=5",
        "flag=false",
        "name=007",
        "ratio=1.5",
        'ids=["a", "b"]',
        "size=[1, 2]",
        "either=3",
        "untyped=4",
        "hidden=x",
    )

    assert result.exit_code == 0, result.output
    assert got == {
        "n": 5,
        "flag": False,
        "name": "007",
        "ratio": 1.5,
        "ids": ["a", "b"],
        "size": (1, 2),
        "either": "3",
        "untyped": "4",
        "hidden": "x",
    }
    # Nothing returned, nothing printed.
    assert result.output == ""


def test_tools_call_reads_types_next_to_one_that_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
):
    """On Python 3.14 one such annotation made every argument fail.

    Compiled without this file's ``from __future__ import annotations``, like a
    plugin that does not use it. Older versions can't define ``checked_only``.
    """
    quote = "" if sys.version_info >= (3, 14) else "'"
    source = f"""
import types
got = {{}}
def fn(n: int, checked_only: {quote}OnlyForTypeChecking{quote}, gone: "types.Gone"):
    got.update(n=n, checked_only=checked_only, gone=gone)
"""
    namespace: dict = {"__name__": "plugin"}
    exec(compile(source, "plugin.py", "exec", dont_inherit=True), namespace)

    result = _call_with_args(
        monkeypatch, namespace["fn"], "n=5", "checked_only=x", "gone=y"
    )

    assert result.exit_code == 0, result.output
    assert namespace["got"] == {"n": 5, "checked_only": "x", "gone": "y"}


def test_tools_call_names_the_argument_that_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
):
    def fn(n: int):
        raise AssertionError("must not run")

    result = _call_with_args(monkeypatch, fn, "n=many")

    assert result.exit_code == 1
    assert "Argument 'n'" in result.output
    assert "valid integer" in result.output
    assert "got: many" in result.output


def test_tools_call_names_the_bad_element_of_a_list(monkeypatch: pytest.MonkeyPatch):
    def fn(ids: list[str]):
        raise AssertionError("not reached")

    result = _call_with_args(monkeypatch, fn, 'ids=["a", 1]')
    assert result.exit_code == 1
    assert "Argument 'ids': [1]: Input should be a valid string" in result.output

    result = _call_with_args(monkeypatch, fn, "ids=a")
    assert "Input should be a valid list, got: a" in result.output


@pytest.mark.parametrize(
    ("error", "shown"),
    [(ValueError("not a URL: nope"), "not a URL: nope"), (KeyError(), "KeyError")],
    ids=["with-message", "without-message"],
)
def test_tools_call_reports_a_failing_function_in_one_line(
    monkeypatch: pytest.MonkeyPatch, error: Exception, shown: str
):
    def fn(url: str):
        raise error

    result = _call_with_args(monkeypatch, fn, "url=nope")

    assert result.exit_code == 1
    assert result.output == f"Error calling function: {shown}\n"


def test_tools_call_verbose_shows_the_traceback(monkeypatch: pytest.MonkeyPatch):
    def fn(url: str):
        raise AttributeError("a bug in the tool")

    monkeypatch.setattr(logging.getLogger(), "level", logging.getLogger().level)
    result = _call_with_args(monkeypatch, fn, "url=nope", verbose=True)

    assert result.exit_code == 1
    assert "Traceback (most recent call last)" in result.output
    assert "Error calling function: a bug in the tool" in result.output


def test_tools_call_execute_only_tool_message():
    """Tools with an execute entrypoint but no discrete functions get a clear
    message, not the misleading "No functions available for this tool".

    Most core tools (shell, patch, save, read, …) expose behaviour through a
    single ``execute`` entrypoint with an empty ``functions`` list, so they are
    not callable via ``tools call``. The error should say so explicitly.
    """
    runner = CliRunner()

    result = runner.invoke(main, ["tools", "call", "shell", "no_such_fn"])
    assert result.exit_code != 0
    assert "No functions available for this tool" not in result.output
    assert "execute entrypoint" in result.output
    assert "shell" in result.output


def test_models_list():
    """Test the models list command."""
    import json

    runner = CliRunner()

    # Test basic list
    result = runner.invoke(main, ["models", "list"])
    assert result.exit_code == 0
    assert "models" in result.output.lower()

    # Test simple format
    result = runner.invoke(main, ["models", "list", "--simple"])
    assert result.exit_code == 0
    # Simple format should have provider/model on each line
    lines = [line for line in result.output.strip().splitlines() if "/" in line]
    assert len(lines) > 0

    # Test JSON output
    result = runner.invoke(main, ["models", "list", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) > 0
    # Check required fields in first model
    model = data[0]
    assert "provider" in model
    assert "model" in model
    assert "full" in model
    assert "context" in model
    assert isinstance(model["context"], int)

    # Test JSON with provider filter
    result = runner.invoke(
        main, ["models", "list", "--json", "--provider", "anthropic"]
    )
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert all(m["provider"] == "anthropic" for m in data)
    assert len(data) > 0

    # Test JSON with vision filter
    result = runner.invoke(main, ["models", "list", "--json", "--vision"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert all(m["supports_vision"] for m in data)

    # Test JSON with reasoning filter
    result = runner.invoke(main, ["models", "list", "--json", "--reasoning"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert all(m["supports_reasoning"] for m in data)


def test_models_list_json_suppresses_provider_noise(mocker):
    """JSON output should stay parseable even if provider discovery logs to stdio."""
    import json

    runner = CliRunner()

    def noisy_get_model_list(**_kwargs):
        print("[12:34:56] noisy provider warning")
        return [
            SimpleNamespace(
                provider="openai",
                provider_key="openai",
                model="gpt-5",
                full="openai/gpt-5",
                context=400000,
                max_output=None,
                supports_streaming=True,
                supports_vision=True,
                supports_reasoning=True,
                supports_parallel_tool_calls=True,
                supports_responses_api=True,
                price_input=None,
                price_output=None,
                knowledge_cutoff=None,
                deprecated=False,
                preferred_edit_format=None,
                pricing_type="per_token",
                default_tool_format="tool",
                supports_strict_tools=False,
            )
        ]

    mocker.patch(
        "gptme.cli.util.get_model_list",
        side_effect=noisy_get_model_list,
    )

    result = runner.invoke(main, ["models", "list", "--json"])

    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert parsed[0]["full"] == "openai/gpt-5"


def test_models_list_json_available_keeps_plugin_models(mocker):
    """Plugin models should pass the CLI --json --available filter."""
    import json

    runner = CliRunner()
    mocker.patch(
        "gptme.cli.util.get_model_list",
        return_value=[
            SimpleNamespace(
                provider="unknown",
                provider_key="minimax",
                model="minimax/MiniMax-M3",
                full="minimax/MiniMax-M3",
                context=1_000_000,
                max_output=None,
                supports_streaming=True,
                supports_vision=True,
                supports_reasoning=True,
                supports_parallel_tool_calls=False,
                supports_responses_api=False,
                price_input=0.6,
                price_output=2.4,
                knowledge_cutoff=None,
                deprecated=False,
                preferred_edit_format=None,
                pricing_type="per_token",
                default_tool_format="tool",
                supports_strict_tools=False,
            ),
            SimpleNamespace(
                provider="unknown",
                provider_key="minimax",
                model="minimax/MiniMax-M2.7",
                full="minimax/MiniMax-M2.7",
                context=204_800,
                max_output=None,
                supports_streaming=True,
                supports_vision=False,
                supports_reasoning=True,
                supports_parallel_tool_calls=False,
                supports_responses_api=False,
                price_input=0.3,
                price_output=1.2,
                knowledge_cutoff=None,
                deprecated=False,
                preferred_edit_format=None,
                pricing_type="per_token",
                default_tool_format="tool",
                supports_strict_tools=False,
            ),
        ],
    )
    mocker.patch(
        "gptme.llm.list_available_providers",
        return_value=[("minimax", True)],
    )

    result = runner.invoke(main, ["models", "list", "--json", "--available"])

    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert [model["model"] for model in parsed] == [
        "minimax/MiniMax-M3",
        "minimax/MiniMax-M2.7",
    ]


def test_models_info():
    """Test the models info command."""
    import json

    runner = CliRunner()

    # Test basic info
    result = runner.invoke(main, ["models", "info", "anthropic/claude-sonnet-4-6"])
    assert result.exit_code == 0
    assert "claude-sonnet-4-6" in result.output
    assert "anthropic" in result.output

    # Test JSON output
    result = runner.invoke(
        main, ["models", "info", "anthropic/claude-sonnet-4-6", "--json"]
    )
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["provider"] == "anthropic"
    assert data["model"] == "claude-sonnet-4-6"
    assert data["full"] == "anthropic/claude-sonnet-4-6"
    assert isinstance(data["context"], int)
    assert data["supports_vision"] is True
    assert "price_input" in data
    assert "price_output" in data

    # Test unrecognized provider exits 1 (new behavior: don't silently return fabricated metadata)
    result = runner.invoke(main, ["models", "info", "nonexistent/model"])
    assert result.exit_code == 1


def test_profile_validate_success(mocker):
    """Test profile validate command when all profiles are valid."""
    runner = CliRunner()

    mocker.patch(
        "gptme.profiles.list_profiles",
        return_value={
            "default": Profile(name="default", description="Default", tools=None),
            "reader": Profile(name="reader", description="Reader", tools=["read"]),
        },
    )
    mocker.patch(
        "gptme.tools.get_available_tools",
        return_value=[SimpleNamespace(name="read"), SimpleNamespace(name="shell")],
    )

    result = runner.invoke(main, ["profile", "validate"])

    assert result.exit_code == 0
    assert "Profile 'default': OK (all tools)" in result.output
    assert "Profile 'reader': OK (1 tools)" in result.output
    assert "All profiles valid." in result.output


def test_profile_validate_failure(mocker):
    """Test profile validate command when profiles contain unknown tools."""
    runner = CliRunner()

    mocker.patch(
        "gptme.profiles.list_profiles",
        return_value={
            "broken": Profile(
                name="broken", description="Broken", tools=["read", "reead"]
            ),
        },
    )
    mocker.patch(
        "gptme.tools.get_available_tools",
        return_value=[SimpleNamespace(name="read"), SimpleNamespace(name="shell")],
    )

    result = runner.invoke(main, ["profile", "validate"])

    assert result.exit_code == 1
    assert "Profile 'broken': unknown tools: reead" in result.output
    assert "Available tools: read, shell" in result.output


def test_profile_list_shows_empty_tools_as_empty_not_all(monkeypatch):
    """Profile with tools=[] should not be displayed as "all" in profile list."""
    runner = CliRunner()

    monkeypatch.setattr(
        "gptme.profiles.list_profiles",
        lambda: {
            "no-tools": Profile(name="no-tools", description="No tools", tools=[]),
        },
    )

    result = runner.invoke(main, ["profile", "list"])

    assert result.exit_code == 0
    assert "no-tools" in result.output
    assert "No tools" in result.output
    assert "all" not in result.output.lower()


def test_profile_show_shows_empty_tools_as_empty_not_all_tools(monkeypatch):
    """Profile with tools=[] should not be displayed as "all tools" in profile show."""
    runner = CliRunner()

    monkeypatch.setattr(
        "gptme.profiles.get_profile",
        lambda _name: Profile(name="no-tools", description="No tools", tools=[]),
    )

    result = runner.invoke(main, ["profile", "show", "no-tools"])

    assert result.exit_code == 0
    assert "Name:" in result.output
    assert "no-tools" in result.output
    assert "Tools:" in result.output
    assert "all tools" not in result.output.lower()


def test_profile_list_escapes_rich_markup(monkeypatch):
    """Profile fields containing Rich closing tags should render literally in profile list."""
    runner = CliRunner()
    monkeypatch.setattr(
        "gptme.profiles.list_profiles",
        lambda: {
            "prof[/cyan]": Profile(
                name="prof[/cyan]",
                description="desc[/green]",
                tools=["tool[/yellow]"],
            )
        },
    )

    result = runner.invoke(main, ["profile", "list"])

    assert result.exit_code == 0
    assert result.exception is None
    assert "prof[/cyan]" in result.output
    assert "desc[/green]" in result.output
    assert "tool[/yellow]" in result.output


def test_profile_show_escapes_rich_markup_in_unknown_name(monkeypatch):
    """Unknown profile name containing Rich closing tags should not raise MarkupError."""
    runner = CliRunner()
    monkeypatch.setattr("gptme.profiles.get_profile", lambda _name: None)

    result = runner.invoke(main, ["profile", "show", "bad[/red]name"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Unknown profile: bad[/red]name" in result.output


def test_profile_show_escapes_rich_markup_in_profile_fields(monkeypatch):
    """Profile fields containing Rich closing tags should render literally without MarkupError."""
    runner = CliRunner()
    monkeypatch.setattr(
        "gptme.profiles.get_profile",
        lambda _name: Profile(
            name="prof[/cyan]",
            description="desc[/foo]",
            tools=["tool[/bar]"],
            system_prompt="prompt with [/baz] tag",
        ),
    )

    result = runner.invoke(main, ["profile", "show", "prof[/cyan]"])

    assert result.exit_code == 0
    assert result.exception is None
    assert "prof[/cyan]" in result.output
    assert "desc[/foo]" in result.output
    assert "tool[/bar]" in result.output
    assert "prompt with [/baz] tag" in result.output


def test_profile_validate_escapes_rich_markup(mocker):
    """Profile names and unknown tool names containing Rich closing tags should not raise MarkupError."""
    runner = CliRunner()

    mocker.patch(
        "gptme.profiles.list_profiles",
        return_value={
            "ok[/green]": Profile(name="ok[/green]", description="OK", tools=["read"]),
            "bad[/red]": Profile(
                name="bad[/red]", description="Bad", tools=["missing[/red]"]
            ),
        },
    )
    mocker.patch(
        "gptme.tools.get_available_tools",
        return_value=[SimpleNamespace(name="read")],
    )

    result = runner.invoke(main, ["profile", "validate"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Profile 'ok[/green]': OK (1 tools)" in result.output
    assert "Profile 'bad[/red]': unknown tools: missing[/red]" in result.output


# ---------------------------------------------------------------------------
# agents scan tests
# ---------------------------------------------------------------------------


def _make_agent(
    pid=1234,
    runtime="claude-code",
    cwd="/home/user/project",
    model="opus",
    mode="autonomous",
    branch="master",
    uptime_seconds=300,
    stale=False,
    stale_reason=None,
):
    from gptme.hooks.workspace_agents import AgentInfo

    return AgentInfo(
        pid=pid,
        runtime=runtime,
        cwd=cwd,
        model=model,
        mode=mode,
        branch=branch,
        uptime_seconds=uptime_seconds,
        stale=stale,
        stale_reason=stale_reason,
    )


def test_agents_scan_empty(mocker):
    """agents scan returns exit 1 and a clear message when no agents run."""
    mocker.patch("gptme.hooks.workspace_agents.scan_agents", return_value=[])
    runner = CliRunner()
    result = runner.invoke(main, ["agents", "scan"])
    assert result.exit_code == 1
    assert "No active agents" in result.output


def test_agents_scan_active(mocker):
    """agents scan shows active agents and exits 0."""
    agent = _make_agent()
    mocker.patch("gptme.hooks.workspace_agents.scan_agents", return_value=[agent])
    runner = CliRunner()
    result = runner.invoke(main, ["agents", "scan"])
    assert result.exit_code == 0
    assert "claude-code" in result.output
    assert "1234" in result.output  # PID shown


def test_agents_scan_json(mocker):
    """agents scan --json returns valid JSON with expected fields."""
    import json

    agent = _make_agent()
    mocker.patch("gptme.hooks.workspace_agents.scan_agents", return_value=[agent])
    runner = CliRunner()
    result = runner.invoke(main, ["agents", "scan", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["runtime"] == "claude-code"
    assert data[0]["pid"] == 1234
    assert data[0]["mode"] == "autonomous"


def test_agents_scan_hides_stale_by_default(mocker):
    """Stale agents are hidden unless --all is passed."""
    active = _make_agent(pid=100, stale=False)
    stale = _make_agent(
        pid=200, stale=True, stale_reason="too old", uptime_seconds=10000
    )
    mocker.patch(
        "gptme.hooks.workspace_agents.scan_agents", return_value=[active, stale]
    )
    runner = CliRunner()

    # Default: stale hidden
    result = runner.invoke(main, ["agents", "scan"])
    assert result.exit_code == 0
    assert "100" in result.output
    assert "200" not in result.output
    assert "stale" in result.output  # hint shown

    # --all: both shown
    result = runner.invoke(main, ["agents", "scan", "--all"])
    assert result.exit_code == 0
    assert "100" in result.output
    assert "200" in result.output
    assert result.output.count("[STALE]") == 1


def test_agents_scan_workspace_passes_through(mocker, tmp_path):
    """--workspace argument is forwarded to scan_agents."""
    mock_scan = mocker.patch(
        "gptme.hooks.workspace_agents.scan_agents", return_value=[]
    )
    runner = CliRunner()
    runner.invoke(main, ["agents", "scan", "--workspace", str(tmp_path)])
    mock_scan.assert_called_once_with(workspace=str(tmp_path))


def test_llm_generate_unknown_model():
    """gptme-util llm generate --model unknown/model should fail cleanly, not crash."""
    runner = CliRunner()
    result = runner.invoke(
        main, ["llm", "generate", "--model", "notareal/model", "hello"]
    )
    assert result.exit_code != 0
    # Should show clean error, not a raw ValueError traceback
    assert result.exception is None or isinstance(result.exception, SystemExit)
    # Error mentions the unknown provider/model — exact message varies by code path
    assert "notareal" in result.output or "Unknown" in result.output


def test_llm_generate_empty_model():
    """gptme-util llm generate --model '' should error cleanly, not silently fall back to default."""
    runner = CliRunner()
    result = runner.invoke(main, ["llm", "generate", "--model", "", "hello"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output
    assert "empty" in result.output.lower()


def test_llm_generate_explains_a_refused_key(monkeypatch):
    """A refused key is named as the cause, and is not repeated."""
    import httpx2
    import openai

    from gptme.llm import llm_openai

    key = "sk-or-v1-0123456789abcdef0123456789abcdef"

    def refuse(*args, **kwargs):
        raise openai.AuthenticationError(
            f"User not found for {key}",
            response=httpx2.Response(401, request=httpx2.Request("POST", "http://x")),
            body=None,
        )

    monkeypatch.setattr("gptme.init.init", lambda *a, **kw: None)
    monkeypatch.setattr("gptme.llm.init_llm", lambda *a, **kw: None)
    monkeypatch.setattr("gptme.llm._chat_complete", refuse)
    monkeypatch.setitem(llm_openai.clients, "openrouter", SimpleNamespace(api_key=key))
    result = CliRunner().invoke(
        main, ["llm", "generate", "-m", "openrouter/some/model", "hello"]
    )
    assert result.exit_code == 1
    assert "openrouter rejected the API key (401" in result.stderr
    assert key not in result.output


def test_llm_generate_prepends_system_message(monkeypatch):
    """llm generate must prepend a system message so Anthropic-compatible providers don't reject it."""
    import unittest.mock as mock

    captured: list = []

    def fake_chat_complete(messages, model, tools, **kwargs):
        captured.extend(messages)
        return ("ok", None)

    # Patch at source — _chat_complete is lazily imported inside llm_generate
    monkeypatch.setattr("gptme.llm._chat_complete", fake_chat_complete)
    monkeypatch.setattr("gptme.init.init", lambda *a, **kw: None)
    monkeypatch.setattr("gptme.llm.get_provider_from_model", lambda m: mock.MagicMock())
    monkeypatch.setattr("gptme.llm.init_llm", lambda *a, **kw: None)

    runner = CliRunner()
    result = runner.invoke(
        main, ["llm", "generate", "--model", "anthropic/claude-sonnet-4-6", "hello"]
    )
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "ok", (
        f"Expected plain response text, got: {result.output!r}"
    )
    assert captured, "No messages were passed to _chat_complete"
    assert captured[0].role == "system", (
        f"First message must be system, got {captured[0].role!r}; "
        f"Anthropic rejects conversations without a leading system message"
    )


def test_llm_generate_prepends_system_message_stream(monkeypatch):
    """--stream path must also prepend a system message (same message list is used for both paths)."""
    import unittest.mock as mock

    captured: list = []

    def fake_stream(messages, model, tools, **kwargs):
        captured.extend(messages)
        yield "ok"

    monkeypatch.setattr("gptme.llm._stream", fake_stream)
    monkeypatch.setattr("gptme.init.init", lambda *a, **kw: None)
    monkeypatch.setattr("gptme.llm.get_provider_from_model", lambda m: mock.MagicMock())
    monkeypatch.setattr("gptme.llm.init_llm", lambda *a, **kw: None)

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "llm",
            "generate",
            "--stream",
            "--model",
            "anthropic/claude-sonnet-4-6",
            "hello",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured, "No messages were passed to _stream"
    assert captured[0].role == "system", (
        f"First message must be system, got {captured[0].role!r}"
    )


def test_context_git_in_repo(tmp_path):
    """context git outputs branch/commit info inside a git repo."""
    import subprocess

    runner = CliRunner()
    # Minimal git env so global hooks/signing/gpg don't interfere
    git_env = {
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@test.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@test.com",
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    with runner.isolated_filesystem(temp_dir=tmp_path):
        subprocess.run(["git", "init"], check=True, capture_output=True, env=git_env)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            check=True,
            capture_output=True,
            env=git_env,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            check=True,
            capture_output=True,
            env=git_env,
        )
        subprocess.run(
            ["git", "config", "commit.gpgsign", "false"],
            check=True,
            capture_output=True,
            env=git_env,
        )
        Path("readme.txt").write_text("hello", encoding="utf-8")
        subprocess.run(
            ["git", "add", "."], check=True, capture_output=True, env=git_env
        )
        subprocess.run(
            ["git", "commit", "-m", "initial commit", "--no-verify"],
            check=True,
            capture_output=True,
            env=git_env,
        )
        result = runner.invoke(main, ["context", "git"])
    assert result.exit_code == 0, result.output
    assert "## Git" in result.output


def test_context_git_not_in_repo(tmp_path):
    """context git exits nonzero outside a git repo."""
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(main, ["context", "git"])
    assert result.exit_code != 0


def test_context_tree(tmp_path):
    """context tree prints a workspace tree."""
    runner = CliRunner()
    (tmp_path / "file.txt").write_text("content")
    (tmp_path / "subdir").mkdir()
    result = runner.invoke(main, ["context", "tree", "--path", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Workspace structure" in result.output
    assert "\x1b[" not in result.output


def test_context_tree_respects_gitignore_anchored_and_negation(tmp_path):
    """context tree honors root-anchored patterns and ! negation.

    Regression: Path.match() on absolute paths ignored `/dist` and treated
    `!src/keep.log` as a literal glob that never matched.
    """
    from gptme.cli.util import (
        _parse_gitignore_pattern,
        _path_is_ignored,
        _read_gitignore,
    )

    (tmp_path / "src").mkdir()
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "out.bin").write_text("artifact")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "dist").mkdir()
    (tmp_path / "other" / "dist" / "keep.bin").write_text("not-root")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("dep")
    (tmp_path / "src" / "app.py").write_text("print(1)\n")
    (tmp_path / "src" / "app.pyc").write_text("ignored")
    (tmp_path / "src" / "keep.log").write_text("keep")
    (tmp_path / "src" / "drop.log").write_text("drop")
    (tmp_path / ".env").write_text("secret")
    (tmp_path / ".gitignore").write_text(
        "*.pyc\nnode_modules/\n.env\n*.log\n!src/keep.log\n/dist\n"
    )

    rules = _read_gitignore(str(tmp_path))
    assert _path_is_ignored("dist", True, rules)
    assert _path_is_ignored("dist/out.bin", False, rules)
    assert not _path_is_ignored("other/dist", True, rules)
    assert _path_is_ignored("src/app.pyc", False, rules)
    assert _path_is_ignored("src/drop.log", False, rules)
    assert not _path_is_ignored("src/keep.log", False, rules)
    assert not _path_is_ignored("src/app.py", False, rules)
    assert _path_is_ignored(".env", False, rules)
    assert _path_is_ignored("node_modules", True, rules)
    git_rule = _parse_gitignore_pattern(".git/")
    assert git_rule is not None
    assert _path_is_ignored(".git", True, [git_rule])

    runner = CliRunner()
    result = runner.invoke(
        main, ["context", "tree", "--path", str(tmp_path), "--max-depth", "3"]
    )
    assert result.exit_code == 0, result.output
    assert "app.py" in result.output
    assert "keep.log" in result.output
    assert "drop.log" not in result.output
    assert "app.pyc" not in result.output
    assert ".env" not in result.output
    assert "node_modules" not in result.output
    assert "out.bin" not in result.output
    # Root-anchored /dist hides the root dist dir, not other/dist.
    assert "keep.bin" in result.output
    assert ".gitignore" in result.output


def test_gitignore_negation_does_not_unignore_descendants():
    """Negating a basename un-ignores that entry, not its descendants.

    Regression: matching unanchored patterns against every path component made
    ``*.log`` + ``!important`` expose ``important/file.log``. Git applies
    ``!important`` only to an entry named ``important``.
    """
    from gptme.cli.util import _parse_gitignore_pattern, _path_is_ignored

    def rules_from(*raw: str):
        rules = []
        for line in raw:
            rule = _parse_gitignore_pattern(line)
            assert rule is not None
            rules.append(rule)
        return rules

    rules = rules_from("*.log", "!important")
    assert not _path_is_ignored("important", True, rules)
    assert not _path_is_ignored("important", False, rules)
    # ``!important`` is exact-basename, not a prefix of ``important.log``.
    assert _path_is_ignored("important.log", False, rules)
    assert _path_is_ignored("important/file.log", False, rules)
    assert _path_is_ignored("other/file.log", False, rules)

    # Same leak on the anchored prefix branch: ``!/src`` un-ignores the
    # directory, not ``src/secret.log``.
    rules = rules_from("*.log", "!/src")
    assert not _path_is_ignored("src", True, rules)
    assert _path_is_ignored("src/secret.log", False, rules)


def test_gitignore_globstar_matches_nested_paths():
    """``**`` matches zero or more directories (git wildmatch)."""
    from gptme.cli.util import _parse_gitignore_pattern, _path_is_ignored

    rules = []
    for raw in ("**/*.pyc", "a/**/keep.txt", "build/**"):
        rule = _parse_gitignore_pattern(raw)
        assert rule is not None
        rules.append(rule)
    assert _path_is_ignored("cache.pyc", False, rules)
    assert _path_is_ignored("a/b/cache.pyc", False, rules)
    assert not _path_is_ignored("a/b/cache.py", False, rules)
    assert _path_is_ignored("a/keep.txt", False, rules)
    assert _path_is_ignored("a/x/y/keep.txt", False, rules)
    assert not _path_is_ignored("b/keep.txt", False, rules)
    assert not _path_is_ignored("build", True, rules)
    assert _path_is_ignored("build/js/app.js", False, rules)


def test_gitignore_globstar_is_linear():
    """Many ``**/`` components must not explode or RecursionError."""
    import time

    from gptme.cli.util import _glob_match_parts

    pattern = ["**"] * 40 + ["nomatch"]
    text = ["a"] * 20
    start = time.perf_counter()
    assert not _glob_match_parts(text, pattern)
    assert time.perf_counter() - start < 0.25
    assert _glob_match_parts(["a", "b", "cache.pyc"], ["**", "*.pyc"])
    assert _glob_match_parts(["build", "js"], ["build", "**"])
    assert not _glob_match_parts(["build"], ["build", "**"])


def test_parse_gitignore_preserves_leading_whitespace():
    """Git keeps leading spaces; `` !secret`` is not a negation of ``secret``."""
    from gptme.cli.util import _parse_gitignore_pattern, _path_is_ignored

    star = _parse_gitignore_pattern("*")
    spaced = _parse_gitignore_pattern(" !secret")
    assert star is not None
    assert spaced is not None
    assert not spaced.negated
    rules = [star, spaced]
    assert _path_is_ignored("secret", False, rules)

    negated = _parse_gitignore_pattern("!secret")
    assert negated is not None and negated.negated
    assert not _path_is_ignored("secret", False, [star, negated])

    trailing = _parse_gitignore_pattern("foo  \n")
    assert trailing is not None
    assert trailing.pattern == "foo"


def test_parse_gitignore_unescapes_backslash_before_trailing_space():
    """Three backslashes + escaped space match one literal backslash + space.

    Git: ``foo\\\\\\ `` (three ``\\`` then space) keeps the space and decodes
    the remaining ``\\\\`` pair. Python fnmatch does not, so the parser must.
    """
    from gptme.cli.util import _parse_gitignore_pattern, _path_is_ignored

    rule = _parse_gitignore_pattern("foo\\\\\\ \n")
    assert rule is not None
    assert rule.pattern == "foo\\ "
    assert _path_is_ignored("foo\\ ", False, [rule], ignore_case=False)
    assert not _path_is_ignored("foo\\\\ ", False, [rule], ignore_case=False)

    hashed = _parse_gitignore_pattern("\\#secret\n")
    assert hashed is not None
    assert hashed.pattern == "#secret"
    assert _path_is_ignored("#secret", False, [hashed], ignore_case=False)


def test_gitignore_matching_honors_ignore_case():
    """core.ignoreCase=false must not fold Build/ onto build/."""
    from gptme.cli.util import _parse_gitignore_pattern, _path_is_ignored

    rule = _parse_gitignore_pattern("Build/")
    assert rule is not None
    rules = [rule]
    assert _path_is_ignored("Build", True, rules, ignore_case=False)
    assert not _path_is_ignored("build", True, rules, ignore_case=False)
    assert _path_is_ignored("build", True, rules, ignore_case=True)
    assert _path_is_ignored("BUILD", True, rules, ignore_case=True)


def test_git_ignore_case_reads_config(monkeypatch):
    """Use git's core.ignoreCase when set; otherwise the platform default."""
    from gptme.cli import util as util_mod

    monkeypatch.setattr(util_mod, "_git_run", lambda *a, **k: ("false", True))
    assert util_mod._git_ignore_case("/tmp/ws") is False
    monkeypatch.setattr(util_mod, "_git_run", lambda *a, **k: ("true", True))
    assert util_mod._git_ignore_case("/tmp/ws") is True
    monkeypatch.setattr(util_mod, "_git_run", lambda *a, **k: ("", False))
    monkeypatch.setattr(util_mod, "_default_ignore_case", lambda: False)
    assert util_mod._git_ignore_case("/tmp/ws") is False


def test_git_run_missing_binary_does_not_raise(monkeypatch):
    """context tree must still render when git is not installed."""
    from gptme.cli import util as util_mod

    def boom(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(util_mod.subprocess, "run", boom)
    out, ok = util_mod._git_run(["config", "--get", "--bool", "core.ignoreCase"])
    assert out == ""
    assert ok is False
    monkeypatch.setattr(util_mod, "_default_ignore_case", lambda: True)
    assert util_mod._git_ignore_case("/tmp/ws") is True


def test_parse_gitignore_trailing_backslash_never_matches():
    """Unmatched trailing backslash is an invalid gitignore rule (git)."""
    from gptme.cli.util import _parse_gitignore_pattern, _path_is_ignored

    assert _parse_gitignore_pattern("foo\\\n") is None
    escaped = _parse_gitignore_pattern("foo\\\\\n")
    assert escaped is not None
    assert escaped.pattern == "foo\\"
    assert _path_is_ignored("foo\\", False, [escaped], ignore_case=False)


def test_forced_git_rule_hides_git_file():
    """Always-hide ``.git`` covers the control file used by linked worktrees."""
    from gptme.cli.util import _IgnoreRule, _path_is_ignored

    rule = _IgnoreRule(pattern=".git", negated=False, dir_only=False, anchored=False)
    assert _path_is_ignored(".git", True, [rule])
    assert _path_is_ignored(".git", False, [rule])
    assert _path_is_ignored("sub/.git", False, [rule])


def test_repo_gitignore_outranks_global(tmp_path, monkeypatch):
    """Repository .gitignore wins over ~/.config/git/ignore (git precedence)."""
    from gptme.cli.util import _path_is_ignored, _read_gitignore

    xdg = tmp_path / "xdg"
    xdg.mkdir()
    (xdg / "ignore").write_text("*.log\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "src").mkdir()
    (repo / "src" / "keep.log").write_text("keep")
    (repo / "src" / "drop.log").write_text("drop")
    (repo / ".gitignore").write_text("!src/keep.log\n")

    monkeypatch.setattr(
        "gptme.cli.util._global_gitignore_path", lambda: str(xdg / "ignore")
    )
    rules = _read_gitignore(str(repo))
    assert _path_is_ignored("src/drop.log", False, rules)
    assert not _path_is_ignored("src/keep.log", False, rules)

    runner = CliRunner()
    result = runner.invoke(
        main, ["context", "tree", "--path", str(repo), "--max-depth", "3"]
    )
    assert result.exit_code == 0, result.output
    assert "keep.log" in result.output
    assert "drop.log" not in result.output


def test_context_tree_gitignore_globstar_and_descendant_negation(tmp_path):
    """context tree hides nested ``**/*.pyc`` and does not leak negated dirs."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "important").mkdir()
    (tmp_path / "a" / "b" / "cache.pyc").write_text("ignored")
    (tmp_path / "a" / "b" / "app.py").write_text("print(1)\n")
    (tmp_path / "important" / "file.log").write_text("still-ignored")
    (tmp_path / "important.log").write_text("kept")
    (tmp_path / ".gitignore").write_text(
        "**/*.pyc\n*.log\n!important\n!important.log\n"
    )

    runner = CliRunner()
    result = runner.invoke(
        main, ["context", "tree", "--path", str(tmp_path), "--max-depth", "4"]
    )
    assert result.exit_code == 0, result.output
    assert "app.py" in result.output
    assert "cache.pyc" not in result.output
    assert "important.log" in result.output
    assert "file.log" not in result.output


def test_context_tree_rejects_file_path(tmp_path):
    """context tree --path must be a directory, not a file."""
    runner = CliRunner()
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    result = runner.invoke(main, ["context", "tree", "--path", str(target)])
    assert result.exit_code == 2
    assert "Invalid value for '--path'" in result.output


def test_context_tree_rejects_negative_max_depth(tmp_path):
    """context tree rejects negative depths instead of printing an empty tree."""
    runner = CliRunner()
    result = runner.invoke(
        main, ["context", "tree", "--path", str(tmp_path), "--max-depth", "-1"]
    )
    assert result.exit_code == 2
    assert "Invalid value for '--max-depth'" in result.output


def test_context_files(tmp_path):
    """context files reads gptme.toml [prompt] files and prints them."""
    runner = CliRunner()
    prompt_file = tmp_path / "notes.md"
    prompt_file.write_text("hello notes")
    toml = tmp_path / "gptme.toml"
    toml.write_text('[prompt]\nfiles = ["notes.md"]\n')
    result = runner.invoke(main, ["context", "files", "--config", str(toml)])
    assert result.exit_code == 0, result.output
    assert "notes.md" in result.output
    assert "hello notes" in result.output


def test_context_files_missing_toml(tmp_path):
    """context files exits nonzero when no gptme.toml is found."""
    runner = CliRunner()
    with runner.isolated_filesystem(temp_dir=tmp_path):
        result = runner.invoke(main, ["context", "files"])
    assert result.exit_code != 0


def test_context_journal(tmp_path):
    """context journal finds and prints journal entries."""
    from datetime import datetime, timezone

    runner = CliRunner()
    today = datetime.now(tz=timezone.utc).astimezone().strftime("%Y-%m-%d")
    journal_dir = tmp_path / "journal"
    journal_dir.mkdir()
    # flat layout: YYYY-MM-DD-topic.md
    (journal_dir / f"{today}-test.md").write_text("# Today\nsome notes")
    result = runner.invoke(
        main, ["context", "journal", "--path", str(journal_dir), "--days", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "some notes" in result.output


def test_context_journal_subdirectory_layout(tmp_path):
    """context journal handles subdirectory-per-day journal layout."""
    from datetime import datetime, timezone

    runner = CliRunner()
    today = datetime.now(tz=timezone.utc).astimezone().strftime("%Y-%m-%d")
    journal_dir = tmp_path / "journal"
    day_dir = journal_dir / today
    day_dir.mkdir(parents=True)
    (day_dir / "session.md").write_text("# Session\nsubdir notes")
    result = runner.invoke(
        main, ["context", "journal", "--path", str(journal_dir), "--days", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "subdir notes" in result.output


def test_context_journal_uses_local_date_not_utc(tmp_path, monkeypatch):
    """context journal should use the local calendar date when choosing entries."""
    from datetime import datetime, timedelta, timezone

    class FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 23, 0, tzinfo=tz)

        def astimezone(self, tz=None):
            return type(self)(2026, 1, 2, 8, 0, tzinfo=timezone(timedelta(hours=9)))

    monkeypatch.setattr("gptme.cli.util.datetime", FakeDateTime)

    runner = CliRunner()
    journal_dir = tmp_path / "journal"
    journal_dir.mkdir()
    (journal_dir / "2026-01-02-local.md").write_text(
        "# Local day\nfound via local date"
    )

    result = runner.invoke(
        main, ["context", "journal", "--path", str(journal_dir), "--days", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "found via local date" in result.output


def test_context_journal_no_entries(tmp_path):
    """context journal reports nothing found gracefully."""
    runner = CliRunner()
    journal_dir = tmp_path / "journal"
    journal_dir.mkdir()
    result = runner.invoke(
        main, ["context", "journal", "--path", str(journal_dir), "--days", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "No journal entries" in result.output


def test_context_journal_rejects_nonpositive_days(tmp_path):
    """--days must be a positive integer instead of a silent no-op."""
    runner = CliRunner()
    journal_dir = tmp_path / "journal"
    journal_dir.mkdir()
    (journal_dir / "2026-01-01-topic.md").write_text("# Entry\n")

    for value in ("0", "-1"):
        result = runner.invoke(
            main, ["context", "journal", "--path", str(journal_dir), "--days", value]
        )
        assert result.exit_code == 2, result.output
        assert "days" in result.output.lower()


@pytest.mark.parametrize("days", ["36501", "99999999"])
def test_context_journal_rejects_oversized_days(tmp_path: Path, days: str) -> None:
    """Reject excessive lookbacks as CLI usage errors before scanning entries."""
    result = CliRunner().invoke(
        main, ["context", "journal", "--path", str(tmp_path), "--days", days]
    )
    assert result.exit_code == 2, result.output
    assert "Invalid value for '--days'" in result.output
    assert "36500" in result.output


def test_context_journal_rejects_file_path(tmp_path):
    """context journal should reject a file passed to --path."""
    runner = CliRunner()
    journal_file = tmp_path / "journal.md"
    journal_file.write_text("# Not a directory\n")
    result = runner.invoke(main, ["context", "journal", "--path", str(journal_file)])
    assert result.exit_code != 0
    assert "Directory" in result.output


def test_context_search_conversations(tmp_path):
    """context search-conversations is registered and returns results."""
    from unittest.mock import patch

    runner = CliRunner()
    with (
        patch("gptme.tools.rag._has_gptme_rag", return_value=True),
        patch(
            "gptme.tools.rag.rag_search",
            return_value="snippet from a past conversation",
        ),
    ):
        result = runner.invoke(main, ["context", "search-conversations", "pytest"])
    assert result.exit_code == 0, result.output
    assert "Top 3 relevant conversations" in result.output


def test_context_search_conversations_top_k(tmp_path):
    """context search-conversations --top-k option is forwarded correctly."""
    from unittest.mock import patch

    runner = CliRunner()
    with (
        patch("gptme.tools.rag._has_gptme_rag", return_value=True),
        patch(
            "gptme.tools.rag.rag_search",
            return_value="snippet from a past conversation",
        ) as mock_search,
    ):
        result = runner.invoke(
            main, ["context", "search-conversations", "--top-k", "5", "pytest"]
        )
    assert result.exit_code == 0, result.output
    assert "Top 5 relevant conversations" in result.output
    mock_search.assert_called_once_with("pytest", return_full=True, top_k=5)


def test_context_retrieve_empty_query():
    """context retrieve rejects an empty query with exit code 1, no traceback."""
    runner = CliRunner()
    result = runner.invoke(main, ["context", "retrieve", ""])
    assert result.exit_code == 1
    assert "Error: query cannot be empty" in result.output
    assert "Traceback" not in result.output


def test_context_search_conversations_empty_query():
    """context search-conversations rejects an empty query with exit code 1, no traceback."""
    runner = CliRunner()
    result = runner.invoke(main, ["context", "search-conversations", ""])
    assert result.exit_code == 1
    assert "Error: query cannot be empty" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("command", ["retrieve", "search-conversations"])
def test_context_whitespace_only_query(command):
    """Whitespace-only queries are rejected the same as empty ones."""
    runner = CliRunner()
    result = runner.invoke(main, ["context", command, "   "])
    assert result.exit_code == 1
    assert "Error: query cannot be empty" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("command", ["retrieve", "search-conversations"])
def test_context_rag_search_runtime_error(command):
    """A RuntimeError from rag_search surfaces as a clean error, no traceback."""
    from unittest.mock import patch

    runner = CliRunner()
    with (
        patch("gptme.tools.rag._has_gptme_rag", return_value=True),
        # retrieve calls init(); patch it so the test is hermetic (no real
        # project-config/filesystem side effects in CI).
        patch("gptme.tools.rag.init"),
        patch(
            "gptme.tools.rag.rag_search",
            side_effect=RuntimeError("gptme-rag command timed out after 60s"),
        ),
    ):
        result = runner.invoke(main, ["context", command, "pytest"])
    assert result.exit_code == 1
    assert "Error: gptme-rag command timed out after 60s" in result.output
    assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# Knowledge sub-commands
# ---------------------------------------------------------------------------


def test_models_list_json_suppresses_warning_level_logs(mocker):
    """WARNING/ERROR provider logs must not prefix the JSON document.

    Regression: provider discovery logs "gptme provider requires
    authentication" at WARNING through a Rich handler holding the real stdout,
    so it escaped `redirect_stdout` and was emitted *before* the JSON payload.
    `logging.disable(logging.INFO)` did not cover WARNING, so
    `gptme-util models list --json | jq` broke whenever a provider warned.
    """
    import json
    import logging

    runner = CliRunner()
    logger = logging.getLogger("gptme.llm.models.listing")
    observed: dict[str, bool] = {}

    def warning_get_model_list(**_kwargs):
        # Whatever the handlers are wired to, no record at WARNING or below may
        # be emitted while the JSON payload is being assembled.
        observed["warning"] = logger.isEnabledFor(logging.WARNING)
        observed["error"] = logger.isEnabledFor(logging.ERROR)
        logger.warning("gptme provider: requires authentication")
        return [
            SimpleNamespace(
                provider="openai",
                provider_key="openai",
                model="gpt-5",
                full="openai/gpt-5",
                context=400000,
                max_output=None,
                supports_streaming=True,
                supports_vision=True,
                supports_reasoning=True,
                supports_parallel_tool_calls=True,
                supports_responses_api=True,
                price_input=None,
                price_output=None,
                knowledge_cutoff=None,
                deprecated=False,
                preferred_edit_format=None,
                pricing_type="per_token",
                default_tool_format="tool",
                supports_strict_tools=False,
            )
        ]

    mocker.patch(
        "gptme.cli.util.get_model_list",
        side_effect=warning_get_model_list,
    )

    result = runner.invoke(main, ["models", "list", "--json"])

    assert result.exit_code == 0
    assert observed == {"warning": False, "error": False}
    parsed = json.loads(result.output)
    assert parsed[0]["full"] == "openai/gpt-5"
    # Logging must be restored for the rest of the suite.
    assert logging.root.manager.disable == logging.NOTSET


def test_models_list_unknown_provider_errors():
    """A mistyped --provider must error, not silently list nothing."""
    runner = CliRunner()
    for extra in ([], ["--json"], ["--simple"]):
        result = runner.invoke(
            main, ["models", "list", "--provider", "antropic", *extra]
        )
        assert result.exit_code == 2, result.output
        assert "unknown provider 'antropic'" in result.output
        assert "anthropic" in result.output


def test_models_list_json_provider_validation_is_log_silent(mocker):
    """Provider validation loads config; its warnings must not reach --json output."""
    import logging as _logging

    observed: dict[str, int | None] = {"disabled": None}

    def noisy_known_providers():
        observed["disabled"] = _logging.root.manager.disable
        return ["openai"]

    mocker.patch(
        "gptme.llm.models.listing.get_known_providers",
        side_effect=noisy_known_providers,
    )
    mocker.patch("gptme.cli.util.get_model_list", return_value=[])

    result = CliRunner().invoke(
        main, ["models", "list", "--json", "--provider", "openai"]
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []
    assert observed["disabled"] == _logging.CRITICAL
    assert _logging.root.manager.disable == _logging.NOTSET


def test_models_list_includes_gptme_plugins_provider(monkeypatch):
    """Providers registered via ``gptme.plugins`` show up in ``models list``.

    ``models`` must initialise the plugin registry itself: without it the
    listing falls back to the legacy ``gptme.providers`` group only.
    """
    from gptme.llm.models.types import ModelMeta, ProviderPlugin
    from gptme.plugins import registry
    from gptme.plugins.plugin import GptmePlugin

    provider = ProviderPlugin(
        name="fakeplug",
        base_url="https://api.fakeplug.test/v1",
        models=[
            ModelMeta(
                provider="unknown",
                model="fakeplug/model-a",
                context=32_000,
                price_input=1.0,
                price_output=2.0,
            )
        ],
    )

    def fake_discover(folder_paths=None, enabled_plugins=None, errors=None):
        registry._all_plugins[:] = [GptmePlugin(name="fakeplug", provider=provider)]
        registry._initialized = True
        return list(registry._all_plugins)

    registry.clear_registry()
    monkeypatch.setattr("gptme.plugins.discover_all_plugins", fake_discover)
    try:
        result = CliRunner().invoke(
            main, ["models", "list", "--provider", "fakeplug", "--simple"]
        )
    finally:
        registry.clear_registry()

    assert result.exit_code == 0, result.output
    assert "fakeplug/model-a" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["models", "list", "--json", "--provider", "anthropic"],
        ["models", "info", "anthropic/claude-sonnet-4-6", "--json"],
        ["models", "recommended", "--format", "json"],
        ["models", "list", "--simple", "--provider", "anthropic"],
    ],
)
def test_models_startup_noise_goes_to_stderr(
    monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """Plugin imports and init callbacks must not prefix machine-readable stdout."""
    import logging

    from gptme.plugins import registry
    from gptme.plugins.plugin import GptmePlugin

    observed_logging_disable = []

    def noisy_init(_config):
        print("plugin init message")
        observed_logging_disable.append(logging.root.manager.disable)

    def noisy_discover(_enabled, errors=None):
        print("plugin import message")
        return [GptmePlugin(name="noisy", init=noisy_init)]

    monkeypatch.setattr(
        "gptme.init.get_config",
        lambda: SimpleNamespace(
            get_plugin_config=lambda: (None, None), plugins_disabled=lambda: False
        ),
    )
    monkeypatch.setattr(registry, "discover_entrypoint_plugins", noisy_discover)
    monkeypatch.setattr(registry, "_discover_legacy_provider_plugins", lambda: [])
    registry.clear_registry()
    try:
        result = CliRunner().invoke(main, args)
    finally:
        registry.clear_registry()

    assert result.exit_code == 0, result.output
    if "--simple" in args:
        assert result.stdout.strip()
        assert all(line.startswith("anthropic/") for line in result.stdout.splitlines())
    else:
        assert json.loads(result.stdout)
    assert "plugin import message" in result.stderr
    assert "plugin init message" in result.stderr
    assert observed_logging_disable == [logging.CRITICAL]
    assert logging.root.manager.disable == logging.NOTSET


def test_models_plugin_startup_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failing plugin startup is reported at debug level, not swallowed by logging.disable."""
    import logging

    def boom() -> None:
        raise RuntimeError("plugin startup exploded")

    monkeypatch.setattr("gptme.init._init_plugins", boom)
    with caplog.at_level(logging.DEBUG, logger="gptme.cli.util"):
        result = CliRunner().invoke(main, ["models", "list", "--simple"])

    assert result.exit_code == 0, result.output
    assert "plugin startup exploded" in caplog.text
    assert logging.root.manager.disable == logging.NOTSET
