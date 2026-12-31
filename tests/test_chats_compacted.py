"""Commands about past chats see what was said before a compaction."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.commands.base import CommandContext
from gptme.commands.export import cmd_export
from gptme.commands.snapshot import cmd_snapshot
from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.prompts.chat_history import prompt_chat_history


@pytest.fixture
def compacted(tmp_path: Path, monkeypatch) -> LogManager:
    """A chat whose third message is only in the full history, not in the view."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    m = LogManager.load(get_logs_dir() / "demo", create=True)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    m.append(Message("system", "You are gptme.", quiet=True, timestamp=start))
    for role, text in [
        ("user", "hello"),
        ("user", "the db is zebracode-42"),
    ]:
        m.append(Message(role, text, quiet=True))  # type: ignore[arg-type]
    m.create_view("compacted-001", [Message("system", "Summary.")])
    m.switch_view("compacted-001")
    m.append(Message("user", "and after compaction", quiet=True))
    m.write()
    assert "zebracode" not in str([msg.content for msg in m.log])
    return m


def _run(*args: str) -> str:
    result = CliRunner().invoke(main, ["chats", *args])
    assert result.exit_code == 0, result.output
    return result.output


def test_search_and_read_agree_on_the_message_number(compacted):
    assert "Match 1 (message 3, user)" in _run("search", "zebracode-42")
    found = json.loads(_run("search", "zebracode-42", "--json"))
    assert found[0]["snippets"][0]["message_number"] == 3
    page = _run("read", "demo", "--start", "3", "--full")
    assert "3. user:\nthe db is zebracode-42" in page
    assert "4. user:\nand after compaction" in page


@pytest.mark.parametrize("fmt", ["jsonl", "markdown"])
def test_export_has_the_whole_chat(compacted, tmp_path, fmt):
    out = tmp_path / "out"
    _run("export", "demo", "-f", fmt, "-o", str(out))
    text = out.read_text()
    assert "zebracode-42" in text
    assert "and after compaction" in text
    assert "Summary." not in text


def test_safety_check_looks_at_what_is_exported(compacted, mocker):
    check = mocker.patch("gptme.util.safety.check_messages")
    check.return_value.to_dict.return_value = {}
    _run("export", "demo", "--safety-json")
    assert "the db is zebracode-42" in [m.content for m in check.call_args.args[0]]


def test_export_command_has_the_whole_chat(compacted, tmp_path, mocker):
    mocker.patch(
        "gptme.util.export._embed_cdn_resources", side_effect=lambda html: html
    )
    out = tmp_path / "out.html"
    cmd_export(CommandContext([str(out)], str(out), compacted))
    assert "zebracode-42" in out.read_text(encoding="utf-8")


def test_stats_count_the_whole_chat(compacted):
    stats = json.loads(_run("stats", "demo", "--json"))
    assert stats["messages"] == {"total": 4, "by_role": {"system": 1, "user": 3}}
    assert stats["started"] == "2026-01-01T00:00:00+00:00"


def test_snapshot_diff_counts_messages_across_a_compaction(
    compacted, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    n_before = len(compacted.full_log)
    cmd_snapshot(CommandContext(["create"], "create", compacted))
    sha = capsys.readouterr().out.split("Snapshot recorded: ")[1].split()[0]
    compacted.create_view("compacted-002", [Message("system", "Shorter.")])
    compacted.switch_view("compacted-002")
    compacted.append(Message("user", "one more", quiet=True))
    assert len(compacted.full_log) == n_before + 1
    cmd_snapshot(CommandContext(["diff", sha], f"diff {sha}", compacted))
    assert "+1 message since snapshot" in capsys.readouterr().out


def test_chat_history_prompt_starts_with_the_first_request(compacted, monkeypatch):
    monkeypatch.setenv("GPTME_CHAT_HISTORY", "true")
    [msg] = prompt_chat_history()
    assert "User: hello" in msg.content
