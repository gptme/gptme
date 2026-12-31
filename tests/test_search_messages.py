"""Finding conversations by what was said in them (logmanager/search.py)."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptme.logmanager import LogManager
from gptme.logmanager import search as search_module
from gptme.logmanager.conversations import get_user_conversations
from gptme.logmanager.search import search_text
from gptme.message import Message


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setenv("GPTME_LOGS_HOME", str(tmp_path))
    return tmp_path


def _conv(logs: Path, name: str, *messages, age: int = 0, ascii_only=False) -> Path:
    path = logs / name / "conversation.jsonl"
    path.parent.mkdir()
    rows = []
    for message in messages:
        role, content, *extra = message
        row = {"role": role, "content": content, "timestamp": "2026-01-01T00:00:00"}
        rows.append(
            json.dumps(row | (extra[0] if extra else {}), ensure_ascii=ascii_only)
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    os.utime(path, (1_800_000_000 - age, 1_800_000_000 - age))
    return path


def _search(query: str, **kwargs):
    return search_text(get_user_conversations(detail=False), query, **kwargs)


def test_finds_a_word_from_the_middle_with_its_line(logs):
    _conv(
        logs,
        "letter",
        ("system", "boiler plate prompt"),
        ("user", "Hello.\nThe Boiler has been broken for two weeks.\nThanks"),
        ("assistant", "About the boiler: ..."),
        ("assistant", "Here is the shorter letter."),
    )
    (hit,) = _search("boiler").hits
    assert (hit.message_index, hit.role) == (1, "user")
    assert (hit.before, hit.match) == ("The ", "Boiler")
    assert hit.after == " has been broken for two weeks."


def test_a_passage_over_a_line_break_is_found(logs):
    _conv(
        logs, "pasted", ("user", "Dear landlord,\nthe boiler is broken\nagain today.")
    )
    (hit,) = _search("landlord,\nthe boiler").hits
    assert (hit.message_index, hit.role) == (0, "user")
    assert (hit.before, hit.match, hit.after) == ("Dear landlord,", "", "")


def test_a_passage_over_a_line_break_shows_the_line_it_starts_on(logs):
    _conv(
        logs,
        "pasted-late",
        ("user", "Hi there\nDear landlord,\nthe boiler is broken\nagain today."),
    )
    (hit,) = _search("landlord,\nthe boiler").hits
    assert (hit.before, hit.match, hit.after) == ("Dear landlord,", "", "")


def test_a_passage_over_a_line_break_is_found_after_a_dotted_capital_i(logs):
    _conv(
        logs,
        "istanbul",
        ("user", "\u0130stanbul\nDear landlord,\nthe boiler is broken"),
    )
    (hit,) = _search("landlord,\nthe boiler").hits
    assert (hit.before, hit.match, hit.after) == ("Dear landlord,", "", "")


def test_a_passage_over_a_unicode_line_separator_shows_its_line(logs):
    _conv(
        logs,
        "separator",
        ("user", "Intro\u2028Dear landlord,\nthe boiler is broken"),
    )
    (hit,) = _search("landlord,\nthe boiler").hits
    assert (hit.before, hit.match, hit.after) == ("Dear landlord,", "", "")


@pytest.mark.parametrize("ascii_only", [True, False])
@pytest.mark.parametrize(
    ("content", "query"),
    [
        ("Bring the Kitchen list", "kitchen list"),
        ("300 \u212a is warm", "300 k"),  # KELVIN SIGN lowercases to k
        ("Tax\u0130 stand", "xi"),  # dotted capital I lowercases to i + dot
        ("Fr\u00fchst\u00fcck um 8", "FR\u00dcHST\u00dcCK UM"),
        ('she said "yes" to C:\\temp', 'said "yes" to c:\\temp'),
        ("\u5929\u6c17\u306f\u6674\u308c", "\u6674\u308c"),
    ],
)
def test_raw_bytes_never_hide_a_match(logs, content, query, ascii_only):
    _conv(logs, "conv", ("user", content), ascii_only=ascii_only)
    assert len(_search(query).hits) == 1


def test_hidden_messages_and_other_conversations_do_not_match(logs):
    _conv(logs, "hidden", ("user", "hi"), ("assistant", "lantern", {"hide": True}))
    _conv(logs, "other", ("user", "nothing here"), ("system", "lantern"))
    result = _search("lantern")
    assert (result.hits, result.searched, result.stopped_at) == ([], 2, None)


def test_after_a_compaction_a_hit_is_a_place_on_the_page(logs):
    path = _conv(
        logs, "long", ("user", "The boiler broke."), ("user", "It leaks oil too.")
    )
    manager = LogManager.load(path.parent, lock=False)
    manager.create_view(
        "compacted-001",
        [Message("system", "Summary."), Message("user", "Now the radiator leaks.")],
    )
    manager.switch_view("compacted-001")

    (hit,) = _search("radiator").hits
    shown = LogManager.load(path.parent, lock=False).log
    assert shown[hit.message_index].content == "Now the radiator leaks."
    # The page has no place for what the summary replaced.
    assert not _search("boiler").hits


@pytest.mark.parametrize("name", ["OPENAI_API_KEY=", ""])
def test_secrets_are_neither_shown_nor_confirmed(logs, name):
    _conv(
        logs,
        "conv",
        ("assistant", f"I ran it with {name}sk-proj-abc123defGHI456jkl789"),
    )
    (hit,) = _search("ran it with").hits
    assert "abc123" not in hit.before + hit.match + hit.after
    assert _search("sk-proj-abc").hits == []


def test_stops_in_time_and_goes_on_from_there(logs, monkeypatch):
    for i in range(4):
        _conv(logs, f"conv-{i}", ("user", f"lantern {i}"), age=i)
    clock = iter(range(100))
    # The module's own name only: the logs are read with the real clock.
    fake_time = SimpleNamespace(monotonic=lambda: next(clock))
    monkeypatch.setattr(search_module, "time", fake_time)
    result = _search("lantern", timeout=2)
    assert result.stopped_at is not None
    assert result.searched == len(result.hits) == 2
    assert result.stopped_at.id == "conv-1"


def test_one_broken_log_does_not_end_the_search(logs, monkeypatch):
    _conv(logs, "gone", ("user", "lantern"), age=0)
    _conv(logs, "good", ("user", "lantern"), age=1)
    conversations = list(get_user_conversations(detail=False))
    (logs / "gone" / "conversation.jsonl").unlink()
    result = search_text(conversations, "lantern")
    assert [hit.conversation.id for hit in result.hits] == ["good"]


class TestEndpoint:
    @pytest.fixture(autouse=True)
    def _flask(self):
        pytest.importorskip("flask", reason="install server extras (-E server)")

    def test_pages_through_all_hits_once(self, client, logs):
        for i in range(5):
            _conv(logs, f"conv-{i}", ("user", f"the lantern {i}"), age=i // 2)
        found, cursor = [], None
        for _ in range(5):
            query = {"q": "lantern", "limit": 2} | (
                {"cursor": cursor} if cursor else {}
            )
            page = client.get("/api/v2/search/messages", query_string=query).get_json()
            found += [hit["id"] for hit in page["hits"]]
            if not (cursor := page["next_cursor"]):
                break
        assert sorted(found) == [f"conv-{i}" for i in range(5)]
        assert page["hits"][0].keys() == {
            *("id", "name", "modified", "message_index", "role"),
            *("before", "match", "after"),
        }

    @pytest.mark.parametrize(
        ("content", "query", "visible"),
        [
            (
                "opening " * 125 + "landlord,\nthe boiler is broken",
                "landlord,\nthe boiler",
                "landlord,",
            ),
            (
                "İstanbul " + "opening " * 250 + "the boiler is broken",
                "boiler",
                "boiler",
            ),
        ],
    )
    def test_long_excerpt_keeps_the_matched_words(
        self, client, logs, content, query, visible
    ):
        _conv(logs, "long-passage", ("user", content))
        response = client.get("/api/v2/search/messages", query_string={"q": query})
        assert response.status_code == 200
        (hit,) = response.get_json()["hits"]
        excerpt = hit["before"] + hit["match"] + hit["after"]
        assert visible in excerpt
        assert excerpt.startswith("…")
        assert len(excerpt) <= 162
        assert hit["message_index"] == 0

    @pytest.mark.parametrize(
        "row",
        [
            {"content": "lantern"},
            {"role": "user", "content": "lantern", "metadata": 42},
        ],
    )
    def test_malformed_rows_do_not_hide_other_conversations(self, client, logs, row):
        path = _conv(logs, "broken", ("user", "lantern"))
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        _conv(logs, "good", ("user", "lantern"), age=1)
        response = client.get("/api/v2/search/messages", query_string={"q": "lantern"})
        assert response.status_code == 200
        assert [hit["id"] for hit in response.get_json()["hits"]] == ["good"]

    def test_index_is_the_one_of_the_conversation_api(self, client, logs):
        _conv(logs, "conv", ("system", "s"), ("user", "a"), ("assistant", "lantern"))
        page = client.get("/api/v2/search/messages?q=lantern").get_json()
        log = client.get("/api/v2/conversations/conv").get_json()["log"]
        assert "lantern" in log[page["hits"][0]["message_index"]]["content"]

    @pytest.mark.parametrize(
        ("changing", "step", "expected"),
        [
            # Not searched yet: found although it moved above the first page.
            (["conv-2"], 1, ["conv-2", "conv-1", "conv-3"]),
            # Several, more than a page holds, each once.
            (["conv-3", "conv-2"], 1, ["conv-3", "conv-2", "conv-1"]),
            # At the same moment, the order is the one of their ids.
            (["conv-3", "conv-2"], 0, ["conv-2", "conv-3", "conv-1"]),
            # Already listed: searched again, the others still follow.
            (["conv-0"], 1, ["conv-0", "conv-1", "conv-2", "conv-3"]),
        ],
    )
    def test_conversations_that_change_between_pages_are_found(
        self, client, logs, changing, step, expected
    ):
        for i in range(4):
            _conv(logs, f"conv-{i}", ("user", f"the lantern {i}"), age=10 + i)

        def search(cursor=None):
            query = {"q": "lantern", "limit": 1} | (
                {"cursor": cursor} if cursor else {}
            )
            page = client.get("/api/v2/search/messages", query_string=query).get_json()
            return [hit["id"] for hit in page["hits"]], page["next_cursor"]

        found, cursor = search()
        assert found == ["conv-0"]
        for i, name in enumerate(changing):
            changed_at = 1_800_000_000 + i * step
            os.utime(logs / name / "conversation.jsonl", (changed_at, changed_at))
        found = []
        for _ in range(10):
            hits, cursor = search(cursor)
            found += hits
            if not cursor:
                break
        assert cursor is None
        assert found == expected

    @pytest.mark.parametrize(
        "query",
        [
            "",
            "q=%20",
            "q=a&limit=0",
            "q=a&cursor=x",
            "q=a&cursor=1|a",
            "q=a&cursor=1|a|x|b",
        ],
    )
    def test_bad_requests(self, client, logs, query):
        assert client.get(f"/api/v2/search/messages?{query}").status_code == 400
