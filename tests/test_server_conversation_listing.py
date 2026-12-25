"""The first page of a long conversation list opens only the newest conversations."""

import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip(
    "flask", reason="flask not installed, install server extras (-E server)"
)

from flask.testing import FlaskClient

import gptme.server.api_v2 as api_v2
from gptme.logmanager import conversations
from gptme.server.conversation_listing import ConversationListing

N = 40
NOW = time.time()


def _write(logs: Path, name: str, age: float) -> None:
    (logs / name).mkdir(exist_ok=True)
    log = logs / name / "conversation.jsonl"
    msg = {"role": "user", "content": name, "timestamp": "2026-01-01T00:00:00+00:00"}
    log.write_text(json.dumps(msg) + "\n", encoding="utf-8")
    os.utime(log, (NOW - age, NOW - age))


@pytest.fixture
def opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """A store of N conversations; the ids of those opened, in order."""
    for i in range(N):
        _write(tmp_path, f"c{i:02d}", age=1000 + i // 2)  # pairs share their time
    monkeypatch.setattr(conversations, "get_logs_dir", lambda: tmp_path)
    read: list[str] = []
    real = conversations._meta_from_file

    def counting(conv_fn: Path, **kwargs):
        read.append(conv_fn.parent.name)
        return real(conv_fn, **kwargs)

    monkeypatch.setattr(conversations, "_meta_from_file", counting)
    api_v2._invalidate_conversations_cache()
    yield read
    api_v2._invalidate_conversations_cache()


def _page(client: FlaskClient, limit: int, cursor: str | None = None) -> dict:
    query = {"paginated": "1", "limit": str(limit)}
    if cursor:
        query["cursor"] = cursor
    response = client.get("/api/v2/conversations", query_string=query)
    assert response.status_code == 200
    return response.get_json()


def _ids(page: dict) -> list[str]:
    return [c["id"] for c in page["conversations"]]


def _expected() -> list[str]:
    ids = [f"c{i:02d}" for i in range(N)]
    return sorted(ids, key=lambda c: (-(int(c[1:]) // 2), c), reverse=True)


def test_pages_open_only_what_they_show(client: FlaskClient, opened: list[str]):
    first = _page(client, 5)
    assert _ids(first) == _expected()[:5]
    assert opened == _expected()[:6]  # one more, to know that a page follows

    second = _page(client, 5, first["next_cursor"])
    assert _ids(second) == _expected()[5:10]
    assert opened == _expected()[:11]  # none of them twice


def test_connection_check_of_the_web_ui_opens_one_conversation(
    client: FlaskClient, opened: list[str]
):
    """The web UI asks for ``?limit=1`` before it asks for the first page."""
    listed = client.get("/api/v2/conversations?limit=1").get_json()
    assert [c["id"] for c in listed] == opened == _expected()[:1]
    _page(client, 5)
    assert opened == _expected()[:6]


@pytest.mark.parametrize("limit", [1, 7, 20, 39, 40, 500])
def test_all_pages_together_are_the_whole_list(
    client: FlaskClient, opened: list[str], limit: int
):
    seen: list[str] = []
    cursor = None
    while True:
        page = _page(client, limit, cursor)
        seen += _ids(page)
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == _expected()
    assert len(opened) == N
    # The list is complete now and serves every other request.
    assert api_v2._conversations_listing is None
    assert api_v2._conversations_cache is not None
    _page(client, 500)
    assert len(opened) == N


def test_saved_message_moves_its_conversation_to_the_top(
    client: FlaskClient, opened: list[str], tmp_path: Path
):
    _page(client, 5)
    listed = _expected()[3]
    _write(tmp_path, listed, age=0)
    api_v2._update_conversation_in_cache(listed)
    assert _ids(_page(client, 5))[0] == listed
    assert len(opened) == 6 + 1  # only the changed one again

    # One that was not read yet: the files are listed again.
    unread = _expected()[-1]
    _write(tmp_path, unread, age=-1)
    api_v2._update_conversation_in_cache(unread)
    assert _ids(_page(client, 5))[:2] == [unread, listed]


def test_conversation_deleted_between_two_pages(
    client: FlaskClient, opened: list[str], tmp_path: Path
):
    first = _page(client, 5)
    (tmp_path / _expected()[6] / "conversation.jsonl").unlink()
    second = _page(client, 5, first["next_cursor"])
    assert _ids(second) == [_expected()[5], *_expected()[7:11]]


def test_search_after_a_page_reads_the_rest_once(
    client: FlaskClient, opened: list[str]
):
    _page(client, 5)
    last = _expected()[-1]
    for _ in range(2):
        found = client.get(f"/api/v2/conversations?paginated=1&q={last}").get_json()
        assert _ids(found) == [last]
        assert len(opened) == N


def test_catalog_stops_at_the_first_conversation_before_its_window(
    client: FlaskClient,
    opened: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(api_v2, "get_external_session_provider", lambda: None)
    for i in range(N - 4):
        _write(tmp_path, f"c{i:02d}", age=90 * 86400 + i)
    response = client.get("/api/v2/session-catalog?days=30&limit=5")
    assert response.status_code == 200
    assert len(opened) == 5


@pytest.mark.parametrize("ttl", [30.0, 0.0])
def test_metrics_scrape_finishes_the_list(
    client: FlaskClient, opened: list[str], monkeypatch: pytest.MonkeyPatch, ttl: float
):
    # Also when scrapes are further apart than a listing lives (ttl 0).
    monkeypatch.setattr(api_v2, "_CONVERSATIONS_CACHE_TTL", ttl)
    pytest.importorskip("prometheus_client")
    counted: list[tuple[int, int]] = []
    monkeypatch.setattr(
        api_v2, "update_conversation_metrics", lambda *n: counted.append(n)
    )
    _page(client, 5)
    assert counted == []
    api_v2._finish_listing_for_metrics()
    deadline = time.monotonic() + 30
    while not counted and time.monotonic() < deadline:
        time.sleep(0.01)
    assert counted == [(N, N)]


def test_failed_scan_is_not_taken_for_a_short_list(tmp_path: Path):
    class Conv:
        def __init__(self, i: int):
            self.modified, self.id = float(-i), str(i)

    scans = 0

    def scan():
        nonlocal scans
        scans += 1
        yield Conv(1)
        if scans == 1:
            raise RuntimeError("disk")
        yield Conv(2)

    listing = ConversationListing(tmp_path, scan)
    with pytest.raises(RuntimeError):
        listing.read(lambda convs: 2 - len(convs))
    convs, _ = listing.read(lambda convs: 3 - len(convs))
    assert [c.id for c in convs] == ["1", "2"]


def test_metrics_scrape_tries_again_after_a_failure(
    client: FlaskClient, opened: list[str], monkeypatch: pytest.MonkeyPatch
):
    _page(client, 5)
    listing = api_v2._conversations_listing
    assert listing is not None
    attempts: list[int] = []

    def failing(missing):
        attempts.append(1)
        raise OSError("disk")

    monkeypatch.setattr(api_v2, "_cached_conversations", failing)
    for n in (1, 2):
        api_v2._finish_listing_for_metrics()
        deadline = time.monotonic() + 30
        while listing._finishing and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(attempts) == n


def test_save_while_the_complete_listing_is_published(
    client: FlaskClient,
    opened: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """The saved entry must reach the cache, whichever of the two is first."""
    _page(client, 5)
    saved = _expected()[3]
    _write(tmp_path, saved, age=0)

    read, publishing = threading.Event(), threading.Event()
    real_meta = api_v2.get_conversation_meta_direct

    def meta(*args, **kwargs):
        result = real_meta(*args, **kwargs)
        read.set()
        assert publishing.wait(20)
        return result

    monkeypatch.setattr(api_v2, "get_conversation_meta_direct", meta)
    saver = threading.Thread(target=api_v2._update_conversation_in_cache, args=(saved,))
    saver.start()
    assert read.wait(20)  # it has the new entry, but has not swapped it in yet

    real_snapshot = ConversationListing.snapshot

    def snapshot(self):
        result = real_snapshot(self)
        if api_v2._conversations_cache_lock.locked() and not publishing.is_set():
            publishing.set()
            saver.join(0.5)  # as far as it gets while the list is published
        return result

    monkeypatch.setattr(ConversationListing, "snapshot", snapshot)
    _page(client, 500)
    assert publishing.is_set()
    saver.join(20)
    assert _ids(_page(client, 5))[0] == saved


def test_slow_full_read_is_still_cached_afterwards(
    client: FlaskClient, opened: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The time a read takes does not count against the life of its result."""
    real = conversations._meta_from_file

    def slow(conv_fn: Path, **kwargs):
        time.sleep(0.03)
        return real(conv_fn, **kwargs)

    monkeypatch.setattr(conversations, "_meta_from_file", slow)
    monkeypatch.setattr(api_v2, "_CONVERSATIONS_CACHE_TTL", 1.0)  # read: 1.2 s
    _page(client, 500)
    _page(client, 500)
    assert len(opened) == N


def test_a_page_does_not_wait_for_a_full_read(tmp_path: Path):
    class Conv:
        def __init__(self, i: int):
            self.modified, self.id = float(-i), str(i)

    def scan():
        for i in range(1000):
            time.sleep(0.001)
            yield Conv(i)

    listing = ConversationListing(tmp_path, scan)
    full = threading.Thread(target=listing.read, args=(lambda convs: 10**6,))
    full.start()
    convs, complete = listing.read(lambda convs: 10 - len(convs))
    full.join()
    assert len(convs) < 500
    assert not complete
