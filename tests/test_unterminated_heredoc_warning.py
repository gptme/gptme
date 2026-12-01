"""An unterminated heredoc drops code blocks; the loss must not be silent."""

import importlib
import logging

import pytest

from gptme.codeblock import (
    Codeblock,
    UnterminatedHeredoc,
    _extract_codeblocks,
    find_unterminated_heredocs,
)
from gptme.message import Message

# `gptme.chat` the attribute is the chat() function; import the module itself.
chat = importlib.import_module("gptme.chat")

FENCE = "`" * 3

# Fences are balanced (four fence lines), so fence parity cannot detect this:
# only the heredoc scan knows the shell block never closed.
DROPPED = (
    f"{FENCE}shell\ncat <<EOF\nline one\n{FENCE}\n\n"
    f"{FENCE}python\nprint('after')\n{FENCE}\n"
)
NORMAL = f"{FENCE}shell\ncat <<EOF\nline one\nEOF\n{FENCE}\n"


def test_dropped_blocks_are_reported():
    assert Codeblock.iter_from_markdown(DROPPED) == []
    assert find_unterminated_heredocs(DROPPED) == [
        UnterminatedHeredoc(lang="shell", line=1, delimiter="EOF")
    ]


def test_trailing_space_after_delimiter_is_reported():
    msg = DROPPED.replace("line one\n", "line one\nEOF \n")
    assert Codeblock.iter_from_markdown(msg) == []
    assert [loss.delimiter for loss in find_unterminated_heredocs(msg)] == ["EOF"]


def test_terminated_heredoc_is_not_reported():
    assert len(Codeblock.iter_from_markdown(NORMAL)) == 1
    assert find_unterminated_heredocs(NORMAL) == []


def test_streaming_partial_is_not_reported():
    partial = f"{FENCE}shell\ncat <<EOF\nline one\n{FENCE}\n"
    losses: list[UnterminatedHeredoc] = []
    assert (
        list(_extract_codeblocks(partial, streaming=True, heredoc_losses=losses)) == []
    )
    assert losses == []


@pytest.mark.parametrize(
    ("content", "warned"),
    [(DROPPED, True), (NORMAL, False), ("no code here", False)],
)
def test_chat_warns_once_per_reply(caplog, content, warned):
    with caplog.at_level(logging.WARNING, logger="gptme.chat"):
        chat._warn_unterminated_heredocs(Message("assistant", content))
    records = [r for r in caplog.records if "Unterminated heredoc" in r.getMessage()]
    assert len(records) == (1 if warned else 0)
    if warned:
        assert "<<EOF" in records[0].getMessage()


def test_chat_does_not_warn_in_xml_format(caplog, monkeypatch):
    monkeypatch.setattr(chat, "get_tool_format", lambda: "xml")
    with caplog.at_level(logging.WARNING, logger="gptme.chat"):
        chat._warn_unterminated_heredocs(Message("assistant", DROPPED))
    assert not caplog.records


@pytest.mark.parametrize("tag", ["think", "thinking"])
def test_line_counts_leading_reasoning(tag):
    # Reasoning sections are stripped before extraction; the reported line
    # must still point into the reply as the user sees it.
    reasoning = f"<{tag}>\nstep one\nstep two\nstep three\n</{tag}>\n\nHere:\n\n"
    msg = reasoning + DROPPED
    losses = find_unterminated_heredocs(msg)
    assert len(losses) == 1
    opener = msg.split("\n").index(f"{FENCE}shell") + 1
    assert losses[0].line == opener == 9
