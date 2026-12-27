"""A model reply is shown as it is, not read as Rich markup."""

import re

import pytest

from gptme.llm import _reply_stream, reply
from gptme.message import Message

# Rich would drop ``[int]`` and ``[red]``, turn ``:bug:`` into an emoji, and raise
# MarkupError for the closing tag, which used to end the session.
MARKUP_LIKE = "x: list[int] a[i] [red] key:bug:value [/-] end"


@pytest.mark.parametrize("stream", [True, False])
def test_reply_shows_markup_like_text(stream: bool, capsys):
    msg = reply([Message("user", MARKUP_LIKE)], "mock/echo", stream=stream)
    assert MARKUP_LIKE in msg.content
    assert MARKUP_LIKE in _plain(capsys.readouterr().out)


def test_lone_closing_tag_does_not_end_the_session(capsys):
    msg = reply([Message("user", "a [/env] b")], "mock/echo", stream=True)
    assert "[/env]" in _plain(capsys.readouterr().out)
    assert msg.content


@pytest.mark.parametrize("closed", [True, False])
def test_thinking_shows_markup_like_text(closed: bool, capsys, monkeypatch):
    from gptme.llm import _StreamWithMetadata

    text = f"<think>\n{MARKUP_LIKE}" + ("\n</think>\nok" if closed else "")
    monkeypatch.setattr(
        "gptme.llm._stream",
        lambda *a, **kw: _StreamWithMetadata(iter_text(text), "mock/echo"),
    )
    _reply_stream([Message("user", "hi")], "mock/echo", None)
    assert MARKUP_LIKE in _plain(capsys.readouterr().out)


def _plain(out: str) -> str:
    """Drop colour codes: the highlighter may put them between brackets."""
    return re.sub(r"\x1b\[[0-9;]*m", "", out).replace("\n", " ")


def iter_text(text: str):
    yield text
