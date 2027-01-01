"""``chats search/list --summarize`` after a compaction (gptme/gptme#8135).

The summarizer reads the active view, and it keeps only the start and end of a
long input. These chats are long enough for that truncation to apply, so what
reaches the model is checked, not just what the summary call was given.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx2
import openai
import pytest
from click.testing import CliRunner

from gptme.cli.util import main
from gptme.commands import execute_cmd
from gptme.dirs import get_logs_dir
from gptme.llm import _summarize_helper, llm_openai, summarize
from gptme.llm.models import get_model
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.tools.chats import (
    _SUMMARY_CONTEXT_CHARS,
    _clip,
    _opening_request_context,
    _summary_context,
)

FILLER = " ".join(f"word{i}" for i in range(300))


def _filler(n: int, role: str = "assistant") -> list[Message]:
    return [Message(role, f"filler {k}: {FILLER}", quiet=True) for k in range(n)]  # type: ignore[arg-type]


@pytest.fixture
def summarizer_input():
    """What the summarizing model is sent, after the helper's truncation."""
    _summarize_helper.cache_clear()
    sent: list[str] = []

    def fake(content: str) -> str:
        sent.append(content)
        return "- a summary"

    with (
        patch("gptme.init.init"),
        patch("gptme.llm._summarize_str", side_effect=fake),
    ):
        yield sent
    _summarize_helper.cache_clear()


@pytest.fixture
def logs(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path / "logs"))
    # These tests search from outside, as the command does, not from within the
    # chat they have just written.
    monkeypatch.setattr(LogManager, "get_current_log", classmethod(lambda _cls: None))
    return get_logs_dir()


def _compacted(logs: Path) -> LogManager:
    """The unique 'zebracode-42' is in the middle of the history, not in the view."""
    m = LogManager.load(logs / "demo", create=True)
    for msg in [
        Message("system", "You are gptme.", quiet=True),
        Message("user", "please migrate the database", quiet=True),
        *_filler(5),
        Message("user", "the db is zebracode-42", quiet=True),
        *_filler(5),
    ]:
        m.append(msg)
    tail = _filler(4)
    m.create_view("compacted-001", [Message("system", "Summary.", quiet=True), *tail])
    m.switch_view("compacted-001")
    m.write()
    return LogManager.load(logs / "demo", lock=False)


def _run(*args: str) -> str:
    result = CliRunner().invoke(main, ["chats", *args])
    assert result.exit_code == 0, result.output
    return result.output


def test_fixture_defeats_a_plain_full_log_substitution(logs, summarizer_input):
    m = _compacted(logs)
    assert "zebracode" not in str([msg.content for msg in m.log.messages])
    assert "zebracode" in str([msg.content for msg in m.full_log.messages])
    summarize(m.full_log.messages)
    assert "zebracode" not in summarizer_input[0]


def test_search_summary_receives_the_match_from_before_compaction(
    logs, summarizer_input
):
    _compacted(logs)
    out = _run("search", "zebracode-42", "--summarize")
    assert "Match 1 (message 8, user)" in out
    assert "- a summary" in out
    [sent] = summarizer_input
    assert "[message 8, user] the db is zebracode-42" in sent
    # Still the view: its summary of the middle and its recent tail.
    assert "Summary." in sent
    assert sent.endswith("filler 3: " + FILLER)


def test_search_summary_context_is_bounded(logs, summarizer_input):
    m = LogManager.load(logs / "many", create=True)
    for k in range(20):
        m.append(Message("user", f"needle {k} {FILLER}", quiet=True))
    m.write()
    _run("search", "needle", "--summarize", "--matches", "20")
    [sent] = summarizer_input
    head, _, tail = sent.partition("\n...\n")
    assert tail, "the input should be long enough to be truncated"
    assert "[message 1, user] needle 0" in head
    # Later matches stop once the excerpt budget is used up, so they can't
    # crowd the conversation's own start out of the truncated input.
    note, _, _ = head.partition("User: needle 0")
    # The head is 400 words; the note must leave most of it to the chat.
    assert len(note.split()) <= 250
    assert "User: needle 0" in head


@pytest.mark.parametrize(
    "query",
    [
        " ".join(f"q{i}" for i in range(300)),
        # Single-letter words: a character budget alone would not bound this.
        " ".join("a" for _ in range(600)),
    ],
    ids=["long-words", "short-words"],
)
def test_search_summary_context_is_bounded_for_a_long_query(
    logs, summarizer_input, query
):
    """The query is user text too: a long one must not fill the truncated head."""
    m = LogManager.load(logs / "long-query", create=True)
    for msg in [
        Message("system", "You are gptme.", quiet=True),
        Message("user", "please migrate the database", quiet=True),
        Message("user", query, quiet=True),
        *_filler(4),
    ]:
        m.append(msg)
    m.write()
    _run("search", query, "--summarize")
    [sent] = summarizer_input
    head, _, tail = sent.partition("\n...\n")
    assert tail, "the input should be long enough to be truncated"
    # The note is all ahead of the conversation, so what is in front of the
    # chat's own start is the note and nothing else.
    note, _, _ = head.partition("User: please migrate the database")
    assert "User: please migrate the database" in head, head[:200]
    # The note budget is 250 words; what is measured here also holds the
    # "System: You are gptme." line that opens the conversation.
    assert len(note.split()) <= 260


@pytest.mark.parametrize("overflow", [0, 1], ids=["exact-fit", "one-over"])
def test_search_summary_keeps_only_whole_later_matches_at_character_boundary(
    logs, summarizer_input, overflow
):
    m = LogManager.load(logs / "boundary", create=True)
    query = "zebracode-42"
    first = "x" * (299 - len(query)) + query
    for _ in range(3):
        m.append(Message("user", first, quiet=True))
    heading = (
        f"The search for {query!r} matched these messages"
        " (some may predate a compaction):"
    )
    used = (
        len(heading)
        + 1
        + sum(len(f"[message {i}, user] {first}") + 1 for i in range(1, 4))
    )
    room = _SUMMARY_CONTEXT_CHARS - used - len("[message 4, user] ")
    assert len(query) < room < 300
    boundary = "y" * (room + overflow - len(query)) + query
    m.append(Message("user", boundary, quiet=True))
    m.append(Message("user", f"later {query}", quiet=True))
    m.create_view("compacted-001", [Message("system", "Summary.", quiet=True)])
    m.switch_view("compacted-001")
    m.write()

    out = _run("search", query, "--summarize", "--matches", "5")
    assert "Match 4 (message 4, user)" in out
    [sent] = summarizer_input
    assert "Summary." in sent
    assert "[message 3, user]" in sent
    if overflow:
        assert "[message 4, user]" not in sent
    else:
        assert f"[message 4, user] {boundary}" in sent
    assert "[message 5, user]" not in sent


@pytest.mark.parametrize(("chars", "words"), [(5, 2), (5, 3), (6, 2)])
def test_clip_preserves_text_that_fits(chars, words):
    assert _clip("aa bb", chars, words) == "aa bb"


def test_clip_never_exceeds_its_character_budget():
    """The ellipsis is held back, so a word-cut cannot overshoot the budget."""
    assert _clip("aa bb cc", 5, 2) == "aa b…"
    for chars in range(1, 12):
        for words in range(1, 4):
            assert len(_clip("aa bb cc dd", chars, words)) <= chars


def test_summary_context_drops_a_later_excerpt_it_cannot_keep_whole():
    """A clipped later excerpt may lose the match it is in the note for."""
    message = Message("user", "text", quiet=True)
    note = _summary_context(
        "h",
        [
            (0, message, "first"),
            (1, message, "y " * (_SUMMARY_CONTEXT_CHARS // 2)),
            (2, message, "third"),
        ],
    )
    assert "[message 1, user] first" in note
    assert "[message 2" not in note
    # It goes with its follower: the room it would have taken is not spent.
    assert "[message 3" not in note


def test_opening_request_context_reports_a_later_dropped_request(logs):
    """A view can still hold the opener and be missing a request after it."""
    m = LogManager.load(logs / "partial", create=True)
    m.append(Message("user", "start", quiet=True))
    shown_opener = m.log.messages[-1]
    m.append(Message("user", "second request", quiet=True))
    m.create_view(
        "compacted-001", [shown_opener, Message("system", "Summary.", quiet=True)]
    )
    m.switch_view("compacted-001")
    m.write()
    context = _opening_request_context(m)
    assert context is not None
    assert "second request" in context


def test_opening_request_context_survives_non_text_messages(logs):
    """A non-text message is unhashable, so the "already shown" check must skip it."""
    m = LogManager.load(logs / "non-text", create=True)
    m.append(Message("user", "the original request", quiet=True))
    m.create_view("compacted-001", [Message("system", "Summary.", quiet=True)])
    m.switch_view("compacted-001")
    # Not reachable through the CLI today, but the log format allows it and the
    # check used to raise TypeError on the unhashable content.
    m.log.messages.append(
        Message("user", [{"type": "text", "text": "x"}], quiet=True)  # type: ignore[arg-type]
    )
    context = _opening_request_context(m)
    assert context is not None
    assert "the original request" in context


def test_list_summary_receives_the_opening_request_dropped_by_compaction(
    logs, summarizer_input
):
    _compacted(logs)
    _run("list", "--summarize")
    [sent] = summarizer_input
    assert "[message 2, user] please migrate the database" in sent
    assert "Summary." in sent


def test_list_summary_notes_an_opener_retyped_after_compaction(logs, summarizer_input):
    m = LogManager.load(logs / "demo", create=True)
    for msg in [Message("user", "continue", quiet=True), *_filler(4)]:
        m.append(msg)
    m.create_view("compacted-001", [Message("system", "Summary.", quiet=True)])
    m.switch_view("compacted-001")
    m.append(Message("user", "continue", quiet=True))
    m.write()
    _run("list", "--summarize")
    [sent] = summarizer_input
    assert "[message 1, user] continue" in sent


def test_list_summary_of_an_uncompacted_chat_is_unchanged(logs, summarizer_input):
    m = LogManager.load(logs / "plain", create=True)
    for msg in [
        Message("user", "please migrate the database", quiet=True),
        *_filler(6),
    ]:
        m.append(msg)
    m.write()
    _run("list", "--summarize")
    _summarize_helper.cache_clear()
    summarize(LogManager.load(logs / "plain", lock=False).log.messages)
    first, again = summarizer_input
    assert first == again
    assert "before a compaction" not in first


def test_no_summary_output_is_unchanged(logs, summarizer_input):
    _compacted(logs)
    search = _run("search", "zebracode-42")
    listing = _run("list")
    assert summarizer_input == []
    assert "Summary:" not in search + listing
    assert "Match 1 (message 8, user)" in search


def test_search_summary_receives_the_match_when_no_matches_are_shown(
    logs, summarizer_input
):
    _compacted(logs)
    out = _run("search", "zebracode-42", "--summarize", "--matches", "0")
    assert "Match 1" not in out
    [sent] = summarizer_input
    assert "[message 8, user] the db is zebracode-42" in sent


@pytest.mark.parametrize("args", [("list",), ("search", "topic")])
def test_one_failed_summary_does_not_end_the_listing(logs, args):
    for name in ("one", "two", "three"):
        m = LogManager.load(logs / name, create=True)
        m.append(Message("user", f"topic {name}", quiet=True))
        m.write()

    def flaky(content: str) -> str:
        if "topic two" in content:
            raise RuntimeError("rate limit\x1b[31m reached")
        return "- a summary"

    _summarize_helper.cache_clear()
    with (
        patch("gptme.init.init"),
        patch("gptme.llm._summarize_str", side_effect=flaky),
    ):
        out = _run(*args, "--summarize")
    _summarize_helper.cache_clear()
    assert out.count("- a summary") == 2
    assert out.count("Summary failed: rate limit") == 1
    assert "\x1b" not in out
    assert all(name in out for name in ("one", "two", "three"))


def test_a_refused_key_is_explained_and_not_repeated(logs, monkeypatch, capsys):
    m = LogManager.load(logs / "one", create=True)
    m.append(Message("user", "topic one", quiet=True))
    m.write()
    key = "sk-or-v1-0123456789abcdef0123456789abcdef"
    refused = openai.AuthenticationError(
        f"User not found for {key}",
        response=httpx2.Response(401, request=httpx2.Request("POST", "http://x")),
        body=None,
    )
    monkeypatch.setitem(llm_openai.clients, "openrouter", SimpleNamespace(api_key=key))
    model = get_model("openrouter/some/model")
    _summarize_helper.cache_clear()
    with (
        patch("gptme.init.init"),
        patch("gptme.llm.get_default_model_summary", return_value=model),
        patch("gptme.llm._chat_complete", side_effect=refused),
    ):
        listed = _run("list", "--summarize")
        # The same request, made by /summarize in a chat.
        command = Message("user", "/summarize", quiet=True)
        assert execute_cmd(command, m, from_user=True, report_errors=True)
    in_chat = capsys.readouterr().out
    assert "Summary failed: openrouter rejected the API key (401" in listed
    assert "/summarize failed: openrouter rejected the API key (401" in in_chat
    assert key not in listed + in_chat


@pytest.mark.parametrize("args", [("list",), ("search", "topic")])
def test_json_says_that_summaries_are_left_out(logs, summarizer_input, args):
    m = LogManager.load(logs / "one", create=True)
    m.append(Message("user", "topic one", quiet=True))
    m.write()
    result = CliRunner().invoke(main, ["chats", *args, "--json", "--summarize"])
    assert result.exit_code == 0
    assert "--summarize is not supported with --json" in result.stderr
    assert [c["id"] for c in json.loads(result.stdout)] == ["one"]
    assert summarizer_input == []
    plain = CliRunner().invoke(main, ["chats", *args, "--json"])
    assert plain.exit_code == 0
    assert "not supported" not in plain.stderr
