"""Tests for chats export functionality."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pytest

from gptme.logmanager import Log
from gptme.message import Message
from gptme.util.export import export_chat_to_markdown
from gptme.util.uri import URI

Role = Literal["system", "user", "assistant"]

_TS = datetime(2026, 3, 7, 12, 0, 0, tzinfo=timezone.utc)


def _make_log(*messages: Message) -> Log:
    """Create a Log from messages."""
    return Log(messages=list(messages))


def _make_msg(role: Role, content: str, **kwargs) -> Message:
    """Create a Message with a fixed timestamp for deterministic tests."""
    return Message(role=role, content=content, timestamp=_TS, **kwargs)


class TestExportMarkdown:
    def test_basic_export(self, tmp_path: Path):
        """Test basic markdown export with user and assistant messages."""
        log = _make_log(
            _make_msg("user", "Hello, how are you?"),
            _make_msg("assistant", "I'm doing well, thanks!"),
        )
        output = tmp_path / "chat.md"
        export_chat_to_markdown("test-chat", log, output)

        content = output.read_text()
        assert "# test-chat" in content
        assert "## User" in content
        assert "## Assistant" in content
        assert "Hello, how are you?" in content
        assert "I'm doing well, thanks!" in content

    def test_unpaired_surrogate(self, tmp_path: Path) -> None:
        log = _make_log(
            _make_msg("user", "before \U0001f600"),
            _make_msg("assistant", "cut \ud83d emoji"),
            _make_msg("user", "after"),
        )
        output = tmp_path / "chat.md"
        export_chat_to_markdown("test-chat", log, output)

        content = output.read_text(encoding="utf-8")
        assert "before \U0001f600" in content
        assert r"cut \ud83d emoji" in content
        assert "after" in content

    def test_attached_files_are_named(self, tmp_path: Path) -> None:
        log = _make_log(
            _make_msg("user", "", files=[Path("/home/me/secret/shot.png")]),
            _make_msg(
                "user",
                "```\nleft open",
                files=[
                    Path("odd `name`\n.md"),
                    URI("https://me:pw@example.com/a/report.pdf?token=abc"),
                ],
            ),
            _make_msg("assistant", "No file here"),
        )
        output = tmp_path / "chat.md"
        export_chat_to_markdown("test-chat", log, output)

        content = output.read_text(encoding="utf-8")
        note = "Attached, not part of this export"
        assert content.count(note) == 2
        assert f"{note}: `shot.png`\n" in content
        # After the block that the message leaves open, not inside it
        assert (
            f"left open\n```\n\n{note}: `` odd `name` .md ``, `report.pdf`\n" in content
        )
        for private in ("/home/me", "secret", "example.com", "pw", "abc"):
            assert private not in content

    def test_timestamp_formatting(self, tmp_path: Path):
        """Test that timestamps are formatted correctly."""
        log = _make_log(_make_msg("user", "Hello"))
        output = tmp_path / "chat.md"
        export_chat_to_markdown("test-chat", log, output)

        content = output.read_text()
        assert "2026-03-07 12:00:00" in content

    def test_hidden_messages_excluded(self, tmp_path: Path):
        """Test that hidden messages are excluded from export."""
        log = _make_log(
            _make_msg("system", "System prompt", hide=True),
            _make_msg("user", "Hello"),
            _make_msg("assistant", "Hi there"),
        )
        output = tmp_path / "chat.md"
        export_chat_to_markdown("test-chat", log, output)

        content = output.read_text()
        assert "System prompt" not in content
        assert "Hello" in content
        assert "Hi there" in content

    def test_system_messages_included(self, tmp_path: Path):
        """Test that non-hidden system messages are included."""
        log = _make_log(
            _make_msg("system", "You are a helpful assistant"),
            _make_msg("user", "Hello"),
        )
        output = tmp_path / "chat.md"
        export_chat_to_markdown("test-chat", log, output)

        content = output.read_text()
        assert "## System" in content
        assert "You are a helpful assistant" in content

    def test_empty_conversation(self, tmp_path: Path):
        """Test export of empty conversation."""
        log = _make_log()
        output = tmp_path / "chat.md"
        export_chat_to_markdown("empty-chat", log, output)

        content = output.read_text()
        assert "# empty-chat" in content
        assert "## User" not in content

    def test_multiline_content(self, tmp_path: Path):
        """Test that multiline content is preserved."""
        code_content = (
            "Here's some code:\n```python\ndef hello():\n    print('hi')\n```"
        )
        log = _make_log(_make_msg("assistant", code_content))
        output = tmp_path / "chat.md"
        export_chat_to_markdown("code-chat", log, output)

        content = output.read_text()
        assert "def hello():" in content
        assert "print('hi')" in content

    def test_role_labels(self, tmp_path: Path):
        """Test that role labels are human-readable."""
        log = _make_log(
            _make_msg("user", "msg1"),
            _make_msg("assistant", "msg2"),
            _make_msg("system", "msg3"),
        )
        output = tmp_path / "chat.md"
        export_chat_to_markdown("test", log, output)

        content = output.read_text()
        assert "## User" in content
        assert "## Assistant" in content
        assert "## System" in content


def _create_test_log(logdir: Path, msgs: list[Message]) -> None:
    """Write messages to a conversation.jsonl file."""
    logfile = logdir / "conversation.jsonl"
    logfile.write_text("".join(json.dumps(msg.to_dict()) + "\n" for msg in msgs))


class TestExportCLI:
    """Test the CLI command for chats export."""

    @pytest.mark.timeout(30)
    def test_export_active_conversation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main
        from gptme.logmanager import LogManager

        logdir = tmp_path / "logs" / "active"
        logdir.mkdir(parents=True)
        _create_test_log(logdir, [Message("user", "Initial message", timestamp=_TS)])
        original = (logdir / "conversation.jsonl").read_bytes()
        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logdir.parent)
        monkeypatch.setattr("gptme.cli.cmd_chats.get_tools", lambda: ["fake"])
        # Both processes must exercise production locking, not pytest's bypass.
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        owner = subprocess.Popen(
            [
                sys.executable,
                "-c",
                """
import sys
from contextlib import redirect_stdout
from pathlib import Path
from gptme.logmanager import LogManager
from gptme.message import Message

with LogManager.load(Path(sys.argv[1])) as manager:
    print("READY", flush=True)
    sys.stdin.readline()
    with redirect_stdout(sys.stderr):
        manager.append(Message("assistant", "Writer continued"))
    print("APPENDED", flush=True)
    sys.stdin.readline()
""",
                str(logdir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )
        try:
            assert owner.stdin is not None and owner.stdout is not None
            assert owner.stdout.readline().strip() == "READY"
            output = tmp_path / "export.md"
            result = CliRunner().invoke(
                main, ["chats", "export", "active", "-o", str(output)]
            )
            assert result.exit_code == 0, (result.output, result.exception)
            assert "Initial message" in output.read_text()
            assert (logdir / "conversation.jsonl").read_bytes() == original
            assert (logdir / ".lock").read_text() == str(owner.pid)
            with pytest.raises(RuntimeError, match="Another gptme instance"):
                LogManager.load(logdir)

            owner.stdin.write("append\n")
            owner.stdin.flush()
            assert owner.stdout.readline().strip() == "APPENDED"
            assert "Writer continued" in (logdir / "conversation.jsonl").read_text()
            assert "Writer continued" not in output.read_text()
        finally:
            try:
                _, stderr = owner.communicate("\n\n", timeout=10)
            except subprocess.TimeoutExpired:
                owner.kill()
                owner.communicate()
                raise
        assert owner.returncode == 0, stderr

    @pytest.mark.parametrize("directory_exists", [False, True])
    def test_export_not_found(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        directory_exists: bool,
    ) -> None:
        """Missing logs fail cleanly without creating a conversation or export."""
        from click.testing import CliRunner

        from gptme.cli.util import main

        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: tmp_path)
        monkeypatch.setattr("gptme.cli.cmd_chats._ensure_tools", lambda: None)
        logdir = tmp_path / "nonexistent"
        if directory_exists:
            logdir.mkdir()
        output = tmp_path / "export.md"

        runner = CliRunner()
        result = runner.invoke(
            main, ["chats", "export", "nonexistent", "-o", str(output)]
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, SystemExit)
        assert "not found" in result.output
        assert logdir.exists() is directory_exists
        assert not (logdir / "conversation.jsonl").exists()
        assert not output.exists()

    def test_export_unreadable_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        logdir = tmp_path / "unreadable"
        logdir.mkdir()
        _create_test_log(logdir, [Message("user", "Test", timestamp=_TS)])
        logfile = logdir / "conversation.jsonl"
        output = tmp_path / "export.md"
        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: tmp_path)
        monkeypatch.setattr("gptme.cli.cmd_chats._ensure_tools", lambda: None)
        logfile.chmod(0)
        try:
            if os.access(logfile, os.R_OK):
                pytest.skip("filesystem/user does not enforce read permissions")
            result = CliRunner().invoke(
                main, ["chats", "export", "unreadable", "-o", str(output)]
            )
        finally:
            logfile.chmod(0o600)
        assert result.exit_code != 0
        assert isinstance(result.exception, SystemExit)
        assert "Cannot read chat 'unreadable'" in result.output
        assert "Permission denied" in result.output
        assert not output.exists()

    def test_export_markdown_cli(self, tmp_path: Path, monkeypatch):
        """Test markdown export via CLI."""
        from click.testing import CliRunner

        from gptme.cli.util import main

        logdir = tmp_path / "logs" / "test-conv"
        logdir.mkdir(parents=True)
        _create_test_log(
            logdir,
            [
                Message("user", "Hello", timestamp=_TS),
                Message("assistant", "Hi!", timestamp=_TS),
            ],
        )

        monkeypatch.setattr(
            "gptme.cli.cmd_chats.get_logs_dir", lambda: tmp_path / "logs"
        )
        monkeypatch.setattr("gptme.cli.cmd_chats.get_tools", lambda: ["fake"])

        runner = CliRunner()
        with runner.isolated_filesystem():
            result = runner.invoke(
                main, ["chats", "export", "test-conv", "-f", "markdown"]
            )
            assert result.exit_code == 0, result.output
            assert "Exported conversation to" in result.output

            output_file = Path("test-conv.md")
            assert output_file.exists()
            content = output_file.read_text(encoding="utf-8")
            assert "Hello" in content
            assert "Hi!" in content

    def test_export_html_cli(self, tmp_path: Path, monkeypatch):
        """Test HTML export via CLI (exercises template-reading code path)."""
        from unittest.mock import patch

        from click.testing import CliRunner

        from gptme.cli.util import main

        logdir = tmp_path / "logs" / "test-conv"
        logdir.mkdir(parents=True)
        _create_test_log(
            logdir,
            [
                Message("user", "Hello", timestamp=_TS),
                Message("assistant", "Hi!", timestamp=_TS),
            ],
        )

        monkeypatch.setattr(
            "gptme.cli.cmd_chats.get_logs_dir", lambda: tmp_path / "logs"
        )
        monkeypatch.setattr("gptme.cli.cmd_chats.get_tools", lambda: ["fake"])

        # Patch export_chat_to_html to avoid needing real template files in tests
        with patch("gptme.util.export.export_chat_to_html") as mock_export:
            runner = CliRunner()
            with runner.isolated_filesystem():
                result = runner.invoke(
                    main, ["chats", "export", "test-conv", "-f", "html"]
                )
                assert result.exit_code == 0, result.output
                assert "Exported conversation to" in result.output
                assert mock_export.called
                _, _, output_path = mock_export.call_args[0]
                assert str(output_path).endswith(".html")

    def test_export_custom_output(self, tmp_path: Path, monkeypatch):
        """Test export with custom output path."""
        from click.testing import CliRunner

        from gptme.cli.util import main

        logdir = tmp_path / "logs" / "test-conv"
        logdir.mkdir(parents=True)
        _create_test_log(logdir, [Message("user", "Test", timestamp=_TS)])

        monkeypatch.setattr(
            "gptme.cli.cmd_chats.get_logs_dir", lambda: tmp_path / "logs"
        )
        monkeypatch.setattr("gptme.cli.cmd_chats.get_tools", lambda: ["fake"])

        custom_output = tmp_path / "custom-output.md"
        runner = CliRunner()
        result = runner.invoke(
            main,
            ["chats", "export", "test-conv", "-o", str(custom_output)],
        )
        assert result.exit_code == 0, result.output
        assert custom_output.exists()
        content = custom_output.read_text()
        assert "Test" in content


class TestExportJsonl:
    def test_visible_transcript(self, tmp_path: Path) -> None:
        from gptme.util.export import export_chat_to_jsonl

        text = 'Café\n## Assistant\r\n"quoted" 🐍'
        log = _make_log(
            _make_msg("system", "private context", hide=True),
            _make_msg("user", text),
            _make_msg("assistant", "hidden reply", hide=True),
            _make_msg("assistant", "visible reply"),
        )
        output = tmp_path / "transcript.jsonl"
        export_chat_to_jsonl(log, output)

        raw = output.read_bytes()
        assert raw.endswith(b"\n")
        assert "Café".encode() in raw
        assert raw.count(b"\n") == 2
        assert [json.loads(line) for line in raw.splitlines()] == [
            {"role": "user", "timestamp": _TS.isoformat(), "content": text},
            {
                "role": "assistant",
                "timestamp": _TS.isoformat(),
                "content": "visible reply",
            },
        ]

    def test_unpaired_surrogate(self, tmp_path: Path) -> None:
        from gptme.util.export import export_chat_to_jsonl

        text = "cut \ud83d emoji"
        log = _make_log(_make_msg("user", "Café"), _make_msg("assistant", text))
        output = tmp_path / "transcript.jsonl"
        export_chat_to_jsonl(log, output)

        lines = output.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["content"] for line in lines] == ["Café", text]

    def test_no_visible_messages(self, tmp_path: Path) -> None:
        from gptme.util.export import export_chat_to_jsonl

        output = tmp_path / "transcript.jsonl"
        output.write_text("stale data")
        log = _make_log(_make_msg("system", "private", hide=True))
        export_chat_to_jsonl(log, output)
        assert output.read_bytes() == b""

    @pytest.fixture
    def conversation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        logdir = tmp_path / "logs" / "conversation"
        logdir.mkdir(parents=True)
        _create_test_log(logdir, [_make_msg("user", "Hello")])
        monkeypatch.setattr("gptme.cli.cmd_chats.get_logs_dir", lambda: logdir.parent)
        monkeypatch.setattr("gptme.cli.cmd_chats.get_tools", lambda: ["fake"])
        monkeypatch.chdir(tmp_path)
        return logdir / "conversation.jsonl"

    @pytest.mark.parametrize("custom", [False, True])
    def test_cli_output(self, conversation: Path, custom: bool) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        original = conversation.read_bytes()
        args = ["chats", "export", "conversation", "-f", "jsonl"]
        output = Path("custom.txt" if custom else "conversation.jsonl")
        if custom:
            args.extend(["-o", str(output)])
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert json.loads(output.read_text(encoding="utf-8"))["content"] == "Hello"
        assert conversation.read_bytes() == original

    @pytest.mark.parametrize(
        ("config", "title"),
        [
            ('[chat]\nname = "Fix the [slug] page"\n', "Fix the [slug] page"),
            ("[chat]\n", "conversation"),
            (None, "conversation"),
            ("[chat\n", "conversation"),  # broken: the export still works
        ],
    )
    def test_title_is_the_name_of_the_conversation(
        self, conversation: Path, config: str | None, title: str
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        if config is not None:
            (conversation.parent / "config.toml").write_text(config, encoding="utf-8")
        result = CliRunner().invoke(
            main, ["chats", "export", "conversation", "-o", "chat.md"]
        )
        assert result.exit_code == 0, result.output
        text = Path("chat.md").read_text(encoding="utf-8")
        assert text.splitlines()[0] == f"# {title}"
        assert not (conversation.parent / "workspace").exists()

    @pytest.mark.parametrize("fmt", ["markdown", "jsonl"])
    def test_dash_prints_the_same_bytes_as_a_file(
        self, conversation: Path, fmt: str
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        args = ["chats", "export", "conversation", "--safety-check", "-f", fmt, "-o"]
        to_file = CliRunner().invoke(main, [*args, "chat.txt"])
        assert to_file.exit_code == 0, to_file.output
        result = CliRunner().invoke(main, [*args, "-"])
        assert result.exit_code == 0, result.output
        assert result.stdout_bytes == Path("chat.txt").read_bytes()
        assert "Safety" in result.stderr
        assert not Path("-").exists()

    def test_dash_keeps_errors_off_stdout(
        self, conversation: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        result = CliRunner().invoke(main, ["chats", "export", "missing", "-o", "-"])
        assert (result.exit_code, result.stdout) == (1, "")
        assert "Chat 'missing' not found" in result.stderr

        def fail(_name: str, _log: Log, path: Path) -> None:
            path.write_text("half an export", encoding="utf-8")
            raise OSError("disk full")

        monkeypatch.setattr("gptme.util.export.export_chat_to_markdown", fail)
        result = CliRunner().invoke(
            main, ["chats", "export", "conversation", "-o", "-"]
        )
        assert (result.exit_code, result.stdout) == (1, "")
        assert "Error: Export failed: disk full" in result.stderr

    @pytest.mark.parametrize(
        ("fmt", "output"),
        [
            ("markdown", "missing/chat.txt"),
            ("jsonl", "missing/chat.txt"),
            ("markdown", "x" * 300),  # too long: fails before the file is opened
        ],
    )
    def test_unwritable_output_is_a_clean_error(
        self, conversation: Path, fmt: str, output: str
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        result = CliRunner().invoke(
            main,
            ["chats", "export", "conversation", "-f", fmt, "-o", output],
        )
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Error: Export failed:" in result.output

    def test_html_asset_failure_is_a_clean_error(
        self, conversation: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        def fail(*args: object, **kwargs: object) -> None:
            raise RuntimeError("could not fetch display assets")

        monkeypatch.setattr("gptme.util.export.export_chat_to_html", fail)
        result = CliRunner().invoke(
            main, ["chats", "export", "conversation", "-f", "html"]
        )
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Error: Export failed: could not fetch display assets" in result.output

    @pytest.mark.parametrize("alias", [False, True])
    def test_source_collision(
        self, conversation: Path, monkeypatch: pytest.MonkeyPatch, alias: bool
    ) -> None:
        from click.testing import CliRunner

        from gptme.cli.util import main

        original = conversation.read_bytes()
        args = ["chats", "export", "conversation", "-f", "jsonl"]
        if alias:
            Path("alias.jsonl").hardlink_to(conversation)
            args.extend(["-o", "alias.jsonl"])
        else:
            monkeypatch.chdir(conversation.parent)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 1
        assert "Cannot overwrite the source conversation log" in result.output
        assert conversation.read_bytes() == original
