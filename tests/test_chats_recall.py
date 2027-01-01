"""Asking about an old chat from a new one: find it, and read it to its end."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.dirs import get_logs_dir
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.chats import read_chat, search_chats


def _write(name: str, *messages: Message) -> LogManager:
    manager = LogManager.load(get_logs_dir() / name, create=True)
    for msg in messages:
        manager.append(msg)
    return manager


@pytest.fixture
def chats(tmp_path: Path, monkeypatch) -> LogManager:
    """An old chat about a trip, and the new chat that asks about it (current)."""
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    _write(
        "trip",
        Message("system", "You are gptme.", hide=True, quiet=True),
        Message("user", "We go to Lisbon with two kids. Plan each day.", quiet=True),
        Message("assistant", "Thursday: Belem.\nFriday: Oceanarium.", quiet=True),
        Message("user", "Our child cannot walk far. Change Thursday.", quiet=True),
        Message("assistant", "Thursday: a taxi to the river.", quiet=True),
    )
    return _write(
        "now",
        Message("user", "What is the plan for Thursday in Lisbon?", quiet=True),
        Message("assistant", "search_chats('Sintra'), then 'Lisbon child'", quiet=True),
    )


def test_search_does_not_find_itself(chats, capsys):
    search_chats("Sintra")
    assert capsys.readouterr().out == "No results found for query: 'Sintra'\n"
    search_chats("Lisbon")
    out = capsys.readouterr().out
    assert "1. trip" in out
    assert "now" not in out
    # Searching must not change which chat is the current one.
    assert LogManager.get_current_log() is chats


def test_search_finds_what_a_compaction_removed_from_the_current_chat(chats, capsys):
    chats.append(Message("user", "the code is zebra-42", quiet=True))
    chats.create_view("compacted-001", [Message("system", "Summary.", quiet=True)])
    chats.switch_view("compacted-001")
    search_chats("zebra-42")
    assert "1. now" in capsys.readouterr().out


def test_search_falls_back_to_all_words(chats, capsys):
    search_chats("Lisbon child")
    out = capsys.readouterr().out
    assert "No chat contains the exact phrase 'Lisbon child'" in out
    assert "1. trip (2 matches)" in out
    assert "We go to **Lisbon**" in out

    search_chats("Lisbon Sintra")  # one of the words is nowhere
    assert capsys.readouterr().out.startswith("No results found")

    search_chats("change thursday")  # the phrase itself still wins
    out = capsys.readouterr().out
    assert "exact phrase" not in out
    assert "**Change Thursday**" in out


def test_read_says_that_there_is_more(chats, capsys):
    read_chat("trip", max_results=2)
    out = capsys.readouterr().out
    assert "Belem" in out
    assert "full=True shows their whole text" in out
    assert "2 more, continue with start_message=4]" in out

    read_chat("trip", start_message=4, max_results=2)
    out = capsys.readouterr().out
    assert "a taxi to the river" in out
    assert "[" not in out


def test_cli_read_hints_name_cli_flags(chats):
    result = CliRunner().invoke(main, ["chats", "read", "trip", "--limit", "2"])
    assert result.exit_code == 0, result.output
    assert "--full shows their whole text" in result.output
    assert "2 more, continue with --start 4]" in result.output
