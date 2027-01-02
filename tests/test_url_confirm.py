"""The question before the links in a message are opened."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gptme.util import prompt, url_confirm
from gptme.util.url_confirm import (
    confirm_urls,
    display_url,
    has_pasted_urls,
    note_paste,
)

LINK = "https://example.com/cancel?booking=4471"


@pytest.fixture(autouse=True)
def no_earlier_pastes(monkeypatch):
    monkeypatch.setattr(url_confirm, "_pasted_texts", [])


@pytest.mark.parametrize(
    ("pasted", "message"),
    [
        (f"Hi Sam, to cancel: {LINK}", "{}"),
        (f"Hi Sam,\nto cancel: {LINK}\nMarta", "Write a reply. {}"),
        (f"Your booking. Cancel: {LINK}", "{}\n\nWrite a reply."),
        (f"Hi Sam,\r\nto cancel: {LINK}\r\nMarta", "Write a reply. {}"),
    ],
)
def test_a_link_in_a_pasted_text_counts_as_pasted_wherever_it_stands(pasted, message):
    content = message.format(pasted.replace("\r\n", "\n"))
    assert not has_pasted_urls(content)  # its place alone doesn't tell
    note_paste(pasted)
    assert has_pasted_urls(content)


@pytest.mark.parametrize("pasted", [LINK, f" {LINK}\n", f"{LINK}\n{LINK}/b"])
def test_a_link_pasted_by_itself_is_part_of_the_request(pasted):
    note_paste(pasted)
    assert not has_pasted_urls(f"Summarize {pasted.strip()}")


def test_another_link_than_the_pasted_ones_is_part_of_the_request():
    note_paste(f"To cancel: {LINK}")
    note_paste("Hi Sam")
    assert not has_pasted_urls("Summarize https://example.org/news")


@pytest.mark.parametrize(
    ("pasted", "typed"),
    [
        ("https://example.com/org/repo/pull/9", "https://example.com/org/repo"),
        ("https://example.com/org/repo/pull/9", "https://example.com/org/repo/"),
        ("https://example.com/a?b=1", "https://example.com/a"),
        ("https://example.com.example.org/a", "https://example.com"),
    ],
)
def test_the_beginning_of_a_pasted_link_is_another_link(pasted, typed):
    note_paste(f"To cancel: {pasted}")
    assert not has_pasted_urls(f"Summarize {typed}")


@pytest.mark.parametrize(
    "pasted",
    [
        f"To cancel: {LINK}.",
        f"To cancel: {LINK}?!",
        f"To cancel: {LINK}... or call",
        f"Cancel (at {LINK}).",
        f"Cancel: <{LINK}>",
        f"[Cancel]({LINK}), Marta",
        f'<a href="{LINK}">Cancel</a>',
        f"Shorter: https://example.com/cancel {LINK}/b {LINK}",
    ],
)
def test_a_pasted_link_is_known_by_what_stands_around_it(pasted):
    note_paste(pasted)
    assert has_pasted_urls(f"Open {LINK}")


@pytest.mark.parametrize(
    "blank",
    [
        "\n\n",
        "\r\r",
        "\r\n\r\n",
        "\u2028\u2028",
        "\u2029\n",
        "\n\u200b\n",
        "\n\xa0\u200c \n",
    ],
)
def test_every_kind_of_empty_line_ends_the_request(blank):
    assert has_pasted_urls(f"Write a reply.{blank}To cancel: {LINK}")


@pytest.mark.parametrize(
    "url",
    [
        LINK,
        "http://127.0.0.1:8477/a",
        "http://[::1]:8477/a",
        "https://example.com",
        "https://example.com/@sam",
        "https://example.com?to=sam@example.org",
    ],
)
def test_an_ordinary_address_is_shown_as_it_is(url):
    assert display_url(url) == url


@pytest.mark.parametrize(
    ("url", "site"),
    [
        ("https://sam@example.com/a", "example.com"),
        ("https://sam:pw@example.com:8080/a", "example.com:8080"),
        ("https://straße.example/a", "xn--strae-oqa.example"),
        ("https://g\u0131thub.com/a", "xn--gthub-n4a.com"),  # a dotless i
        ("https://\u212aernel.org/a", "kernel.org"),  # the Kelvin sign
        ("https://example.com\\@example.org/a", "example.com"),
    ],
)
def test_the_site_is_named_if_the_address_is_easy_to_misread(url, site):
    assert display_url(url) == f"{url}  (opens {site})"


@pytest.mark.parametrize(
    "code",
    ["00ad", "061c", "200b", "200d", "200f", "202e", "2060", "2066", "feff"]
    + ["115f", "17b4", "180b", "2800", "3164", "fe0f", "ffa0", "000e0061"],
)
def test_invisible_characters_in_an_address_are_shown(code):
    url = f"https://example.com/a{chr(int(code, 16))}b"
    shown = url.encode("ascii", "backslashreplace").decode()
    assert display_url(url) == shown != url


@pytest.mark.parametrize("more", [[], [LINK]])
def test_brackets_in_an_address_are_shown(capsys, more):
    """`[/b]` raised a MarkupError, and `[bold]` was missing from the address."""
    url = "https://example.com/[bold]a[/b]"
    with patch("gptme.util.prompt.prompt_alert", return_value="y"):
        assert confirm_urls([url, *more]) == [url, *more]
    assert url in capsys.readouterr().out


@pytest.mark.parametrize("at_once", [[], [""], ["", "yes"], ["1", "", "n"]])
@pytest.mark.parametrize(("answer", "opened"), [("", [LINK]), ("y", [LINK]), ("n", [])])
def test_a_line_that_comes_at_once_is_no_answer(
    monkeypatch, capsys, at_once, answer, opened
):
    """Such as the "Yes" in an email pasted into a terminal that doesn't say so."""
    now = 0.0
    lines = iter([*((line, 0.01) for line in at_once), (answer, 1.0)])

    def typed(_question):
        nonlocal now
        line, seconds = next(lines)
        now += seconds
        return line

    monkeypatch.setattr(url_confirm, "READ_DELAY", 0.2)
    monkeypatch.setattr(url_confirm, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(prompt, "prompt_alert", typed)
    assert confirm_urls([LINK]) == opened
    assert next(lines, None) is None
    # the user is told what the model doesn't get; empty lines are no loss
    lost = sum(map(bool, at_once))
    out = " ".join(capsys.readouterr().out.split())
    assert ("Not sent" in out) == bool(lost)
    if lost:
        assert f"Not sent: {lost} line" in out


@pytest.mark.parametrize("answer", ["", "y", "1"])
def test_endless_answers_that_come_at_once_open_nothing(monkeypatch, capsys, answer):
    """Something answers by itself: it asked forever."""
    monkeypatch.setattr(url_confirm, "READ_DELAY", 60)
    monkeypatch.setattr(prompt, "prompt_alert", lambda _question: answer)
    assert confirm_urls([LINK]) == []
    assert ("Not sent" in capsys.readouterr().out) == bool(answer)


def test_no_line_of_a_long_paste_is_left_for_the_next_prompt(monkeypatch):
    """There, each would be sent as a message of its own."""
    now = 0.0
    lines = iter([*(f"line {i}" for i in range(30)), "n"])

    def typed(_question):
        nonlocal now
        line = next(lines)
        now += 1.0 if line == "n" else 0.01
        return line

    monkeypatch.setattr(url_confirm, "_MAX_SAME_ANSWERS", 10)
    monkeypatch.setattr(url_confirm, "READ_DELAY", 0.2)
    monkeypatch.setattr(url_confirm, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(prompt, "prompt_alert", typed)
    assert confirm_urls([LINK]) == []
    assert next(lines, None) is None


def test_old_pastes_make_room_but_the_latest_stays(monkeypatch):
    monkeypatch.setattr(url_confirm, "_MAX_PASTED_CHARS", 100)
    links = [f"https://example.com/{i}" for i in range(4)]
    for link in links[:3]:
        note_paste(f"To cancel: {link}{' ' * 15}")
    assert [has_pasted_urls(link) for link in links[:3]] == [False, True, True]
    note_paste(f"To cancel: {links[3]}{' ' * 200}")
    assert [has_pasted_urls(link) for link in links] == [False, False, False, True]


@pytest.mark.parametrize("key", ["bracketed", "ctrl-v"])
def test_the_command_line_notes_a_paste(monkeypatch, tmp_path, key):
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    monkeypatch.setattr(prompt, "_prompt_session", None)
    monkeypatch.setattr(prompt, "get_pt_history_file", lambda: tmp_path / "history")
    monkeypatch.setattr("gptme.util.clipboard.paste_image", lambda: None)
    pasted = f"Hi Sam, to cancel: {LINK}"
    monkeypatch.setattr("gptme.util.clipboard.paste_text", lambda: pasted)
    with (
        create_pipe_input() as source,
        create_app_session(input=source, output=DummyOutput()),
    ):
        source.send_text(
            f"\x1b[200~{pasted}\x1b[201~\r" if key == "bracketed" else "\x16\r"
        )
        text = prompt.get_prompt_session().prompt()
    assert text == pasted
    assert has_pasted_urls(text)
