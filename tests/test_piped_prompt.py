"""Input piped into gptme that is too long for the model."""

from types import SimpleNamespace

import pytest

from gptme.message import Message, format_msgs
from gptme.util.piped_prompt import fit_piped_input, shorten_piped_input
from gptme.util.tokens import len_tokens

MODEL = "gpt-4o"


def test_input_that_fits_stays_whole(tmp_path):
    """Tokens count, not characters: this has more characters than the window has tokens."""
    text = "the quick brown fox jumps over the lazy dog " * 1000
    assert len_tokens(text, MODEL) < 13_000 * 3 // 4 < len(text)
    assert shorten_piped_input(text, tmp_path, 13_000, MODEL) == text
    assert not list(tmp_path.iterdir())


def test_a_padded_table_that_fits_stays_whole(tmp_path):
    """Columns padded with spaces have many characters per token."""
    text = f"{'web-1':<120}{'Running':<120}{'3d':<120}\n" * 500
    tokens = len_tokens(text, MODEL)
    assert len(text) > 16 * tokens
    assert shorten_piped_input(text, tmp_path, tokens * 3 // 2, MODEL) == text
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "line", ["2026-12-27 GET /shop 200\n", "今天的日志里有错误😀\n"]
)
def test_too_long_input_is_kept_as_a_file(tmp_path, capsys, line):
    """The model sees the start and the end, and where the rest is."""
    text = "START\n" + line * 20_000 + "1 failed"
    short = shorten_piped_input(text, tmp_path, 8_000, MODEL)

    assert short.startswith("START")
    assert short.endswith("1 failed")
    assert len_tokens(short, MODEL) < 8_000
    (saved,) = (tmp_path / "tool-outputs" / "stdin").iterdir()
    assert saved.read_text(encoding="utf-8") == text
    assert str(saved) in short
    assert "too long for the model" in capsys.readouterr().err


def test_a_tiny_window_still_shortens(tmp_path):
    assert len(shorten_piped_input("x y " * 5000, tmp_path, 1, MODEL)) < 1000


def test_an_unknown_window_leaves_the_input_whole(tmp_path):
    """Models without a known window have a context of 0."""
    text = "x y " * 5000
    assert shorten_piped_input(text, tmp_path, 0, MODEL) == text
    assert not list(tmp_path.iterdir())


def test_only_the_piped_part_is_shortened(tmp_path):
    text = "a line of a log\n" * 20_000
    msgs = [
        Message("user", f"which errors?\n\n```stdin\n{text}\n```"),
        Message("user", "b"),
    ]
    model = SimpleNamespace(context=8_000, model=MODEL)

    first, second = fit_piped_input(msgs, text, tmp_path, model)  # type: ignore[arg-type]

    assert first.content.startswith("which errors?\n\n```stdin\na line")
    assert first.content.endswith("\n```")
    assert "left out here" in first.content
    assert second is msgs[1]
    assert fit_piped_input(msgs, None, tmp_path, model) == msgs  # type: ignore[arg-type]


def test_the_terminal_shows_the_start_and_end_of_a_long_log(tmp_path):
    """The model gets all of it; printed back, it would bury the answer."""
    text = "\n".join(f"line {i}" for i in range(1, 3001))
    prompt = Message("user", f"why did it fail?\n\n```stdin\n{text}\n```")
    model = SimpleNamespace(context=1_000_000, model=MODEL)

    (msg,) = fit_piped_input([prompt], text, tmp_path, model)  # type: ignore[arg-type]

    assert msg.content == prompt.content
    (shown,) = format_msgs([msg])
    assert len(shown.splitlines()) < 40
    assert "why did it fail?" in shown
    assert "line 10\n" in shown
    assert "line 11\n" not in shown
    assert "[2,980 of 3,000 lines not shown here]" in shown
    assert shown.endswith("line 3000\n```")


def test_the_terminal_shows_all_of_a_short_input(tmp_path):
    text = "\n".join(f"line {i}" for i in range(1, 41))
    prompt = Message("user", f"```stdin\n{text}\n```")
    model = SimpleNamespace(context=1_000_000, model=MODEL)

    (msg,) = fit_piped_input([prompt], text, tmp_path, model)  # type: ignore[arg-type]

    assert msg.terminal_display_content is None


@pytest.mark.parametrize("count", [1, 30, 500])
def test_the_terminal_shows_only_the_start_of_long_lines(tmp_path, count):
    """A few lines of JSON can fill as many rows as a long log."""
    text = "\n".join(f'{{"id": {i}, "text": "{"word " * 1000}"}}' for i in range(count))
    prompt = Message("user", f"what is this?\n\n```stdin\n{text}\n```")
    model = SimpleNamespace(context=10_000_000, model=MODEL)

    (msg,) = fit_piped_input([prompt], text, tmp_path, model)  # type: ignore[arg-type]

    assert msg.content == prompt.content
    (shown,) = format_msgs([msg])
    assert '{"id": 0, "text": "word' in shown
    assert "more characters not shown here]" in shown
    assert len(shown) < 20_000
