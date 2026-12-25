"""Tests for review-watch fetch-failure handling: cursor safety and bounded retries."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from click.testing import CliRunner

from gptme.cli import cmd_review_watch
from gptme.cli.util import main as util_main


@pytest.fixture(autouse=True)
def _no_reviews(monkeypatch):
    """These tests cover comment endpoints; the reviews fetch has its own tests."""
    monkeypatch.setattr(cmd_review_watch, "get_new_reviews", lambda *a, **kw: [])


def _make_pr_state(*, state: str = "OPEN") -> dict:
    return {
        "state": state,
        "reviewDecision": "",
        "title": "Test PR",
        "headRefName": "feat/x",
        "isDraft": False,
    }


# Initial polling cursor vs. every later ``datetime.now`` (the fix-session
# start). An hour apart, so the post-session cursor (start minus 1s) can never
# collapse onto the initial cursor the way two real same-second reads can.
_INITIAL_NOW = datetime(2026, 8, 5, 10, 0, 0, tzinfo=timezone.utc)
_LATER_NOW = datetime(2026, 8, 5, 11, 0, 0, tzinfo=timezone.utc)
_INITIAL_CURSOR = "2026-08-05T10:00:00Z"
_POST_SESSION_CURSOR = "2026-08-05T10:59:59Z"


def _patch_clock(monkeypatch) -> None:
    """Make review-watch's ``datetime.now`` deterministic: the first call
    (the initial cursor) returns ``_INITIAL_NOW``, every later call
    ``_LATER_NOW``."""
    calls = [0]

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            calls[0] += 1
            return _INITIAL_NOW if calls[0] == 1 else _LATER_NOW

    monkeypatch.setattr(cmd_review_watch, "datetime", _FakeDatetime)


def _record_sleeps(monkeypatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(cmd_review_watch.time, "sleep", sleeps.append)
    return sleeps


@pytest.mark.parametrize("failing_source", ["inline", "conversation"])
def test_review_watch_failed_fetch_does_not_process_partial_set(
    monkeypatch, failing_source
):
    """A failed comment fetch must not spawn a session on the partial set or
    advance the cursor past comments that were never fetched.

    Regression for gptme#5897: when one endpoint fails, the other endpoint's
    comments used to be processed and the cursor advanced, so the failed
    endpoint's comments were never retried.
    """
    inline = {
        "id": 101,
        "path": "f.py",
        "original_line": 1,
        "body": "inline comment body",
        "user": {"login": "maintainer", "type": "User"},
        "author_association": "MEMBER",
        "updated_at": "2026-08-05T00:00:00Z",
    }
    conversation = {
        "id": 202,
        "body": "conversation comment body",
        "user": {"login": "maintainer", "type": "User"},
        "author_association": "MEMBER",
        "updated_at": "2026-08-05T00:00:00Z",
    }
    calls = {"inline": 0, "conversation": 0}
    since_values: list[tuple[str, str]] = []

    def fake_gh_json(args, **kwargs):
        # Exercise the real get_new_* helpers so a failed fetch is represented
        # the same way it is in production: _gh_json returns None.
        joined = " ".join(args)
        since = joined.split("since=")[1].split("&")[0]
        if "/pulls/" in joined:
            source = "inline"
            data = [inline]
        else:
            source = "conversation"
            data = [conversation]
        since_values.append((source, since))
        calls[source] += 1
        if source == failing_source and calls[source] == 1:
            return None
        return data

    poll_count = [0]

    def fake_state(*a):
        poll_count[0] += 1
        if poll_count[0] > 3:
            return _make_pr_state(state="CLOSED")
        return _make_pr_state()

    spawn_calls: list[dict] = []

    def fake_spawn(**kw):
        spawn_calls.append(kw)
        return {"exit_reason": "done", "duration_s": 0.1}

    monkeypatch.setattr(cmd_review_watch, "_gh_available", lambda: True)
    monkeypatch.setattr(cmd_review_watch, "get_pr_state", fake_state)
    monkeypatch.setattr(cmd_review_watch, "_gh_json", fake_gh_json)
    monkeypatch.setattr(cmd_review_watch, "spawn_review_session", fake_spawn)
    _patch_clock(monkeypatch)
    sleeps = _record_sleeps(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(
        util_main, ["review-watch", "1", "--repo", "o/r", "--poll-interval", "5"]
    )
    assert result.exit_code == 0
    assert len(spawn_calls) == 1, (
        "A failed fetch must not spawn a fix session on the partial set"
    )
    prompt = spawn_calls[0]["prompt"]
    assert "inline comment body" in prompt
    assert "conversation comment body" in prompt
    # Each poll fetches inline then conversation. Polls 1 and 2 must both use
    # the initial cursor: a session on poll 1's partial set would have moved
    # it to _POST_SESSION_CURSOR. Poll 3 runs after poll 2's successful
    # session, so it proves the clock really distinguishes the two cursors.
    assert [since for _, since in since_values] == [
        _INITIAL_CURSOR,
        _INITIAL_CURSOR,
        _INITIAL_CURSOR,
        _INITIAL_CURSOR,
        _POST_SESSION_CURSOR,
        _POST_SESSION_CURSOR,
    ], "Cursor must not advance when a comment fetch fails"
    assert "Could not fetch" in result.output, (
        "A failed fetch must be surfaced to the user"
    )
    # Three open polls, three sleeps. A first failure waits the plain
    # interval; doubling starts at the second consecutive failure.
    assert sleeps == [5, 5, 5]


def test_fetch_retry_delay_doubles_and_is_capped():
    delays = [cmd_review_watch._fetch_retry_delay(60, n) for n in range(1, 7)]
    assert delays == [60, 120, 240, 480, 600, 600]
    # An interval above the cap is never shortened by backoff.
    assert cmd_review_watch._fetch_retry_delay(900, 3) == 900


@pytest.mark.parametrize("failure", ["state", "inline", "conversation"])
def test_review_watch_persistent_fetch_failure_gives_up(monkeypatch, failure):
    """Persistent fetch failures back off, then exit nonzero without ever
    advancing the cursor or spawning on a partial comment set."""
    comment = {
        "id": 101,
        "body": "needs fix",
        "user": {"login": "maintainer", "type": "User"},
        "author_association": "MEMBER",
    }
    since_values: list[str] = []

    def fake_comments(source):
        def fetch(owner, repo, pr_num, since):
            since_values.append(since)
            return None if source == failure else [comment]

        return fetch

    spawn_calls: list[dict] = []
    monkeypatch.setattr(cmd_review_watch, "_gh_available", lambda: True)
    monkeypatch.setattr(
        cmd_review_watch,
        "get_pr_state",
        lambda *a: None if failure == "state" else _make_pr_state(),
    )
    monkeypatch.setattr(
        cmd_review_watch, "get_new_review_comments", fake_comments("inline")
    )
    monkeypatch.setattr(
        cmd_review_watch, "get_new_issue_comments", fake_comments("conversation")
    )
    monkeypatch.setattr(
        cmd_review_watch, "spawn_review_session", lambda **kw: spawn_calls.append(kw)
    )
    _patch_clock(monkeypatch)
    sleeps = _record_sleeps(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(
        util_main, ["review-watch", "1", "--repo", "o/r", "--poll-interval", "5"]
    )

    assert result.exit_code == 1
    assert "Giving up after 5 consecutive failed GitHub fetches" in result.output
    assert sleeps == [5, 10, 20, 40], "Backoff must double between failed polls"
    assert spawn_calls == [], "No fix session may run on a partial set"
    assert set(since_values) <= {_INITIAL_CURSOR}, "Cursor must never advance"


def test_review_watch_successful_fetch_resets_failure_count(monkeypatch):
    """A fully successful poll resets the consecutive-failure counter, so
    failures separated by a success never reach the cap."""
    # 4 failures, success, 4 failures, success with a comment, then closed.
    # Without the reset the 6th failure would exceed the cap of 5.
    script = ["fail"] * 4 + ["ok"] + ["fail"] * 4 + ["comment", "closed"]
    poll = [-1]
    comment = {
        "id": 101,
        "body": "needs fix",
        "user": {"login": "maintainer", "type": "User"},
        "author_association": "MEMBER",
    }

    def fake_state(*a):
        poll[0] += 1
        return _make_pr_state(state="CLOSED" if script[poll[0]] == "closed" else "OPEN")

    def fake_inline(*a):
        step = script[poll[0]]
        if step == "fail":
            return None
        return [comment] if step == "comment" else []

    spawn_calls: list[dict] = []

    def fake_spawn(**kw):
        spawn_calls.append(kw)
        return {"exit_reason": "done", "duration_s": 0.1}

    monkeypatch.setattr(cmd_review_watch, "_gh_available", lambda: True)
    monkeypatch.setattr(cmd_review_watch, "get_pr_state", fake_state)
    monkeypatch.setattr(cmd_review_watch, "get_new_review_comments", fake_inline)
    monkeypatch.setattr(cmd_review_watch, "get_new_issue_comments", lambda *a: [])
    monkeypatch.setattr(cmd_review_watch, "spawn_review_session", fake_spawn)
    _patch_clock(monkeypatch)
    sleeps = _record_sleeps(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(
        util_main, ["review-watch", "1", "--repo", "o/r", "--poll-interval", "5"]
    )

    assert result.exit_code == 0, result.output
    assert len(spawn_calls) == 1
    assert sleeps == [5, 10, 20, 40, 5, 5, 10, 20, 40, 5]


@pytest.mark.parametrize("failure", ["state", "inline", "conversation"])
def test_review_watch_once_fails_immediately_on_fetch_failure(monkeypatch, failure):
    """--once fails on the first failed fetch (PR state or either comment
    endpoint) instead of exiting 0 with nothing processed: no retries."""
    monkeypatch.setattr(cmd_review_watch, "_gh_available", lambda: True)
    monkeypatch.setattr(
        cmd_review_watch,
        "get_pr_state",
        lambda *a: None if failure == "state" else _make_pr_state(),
    )
    monkeypatch.setattr(
        cmd_review_watch,
        "get_new_review_comments",
        lambda *a: None if failure == "inline" else [],
    )
    monkeypatch.setattr(
        cmd_review_watch,
        "get_new_issue_comments",
        lambda *a: None if failure == "conversation" else [],
    )
    spawn_calls: list[dict] = []
    monkeypatch.setattr(
        cmd_review_watch, "spawn_review_session", lambda **kw: spawn_calls.append(kw)
    )
    sleeps = _record_sleeps(monkeypatch)

    runner = CliRunner()
    result = runner.invoke(util_main, ["review-watch", "1", "--repo", "o/r", "--once"])

    assert result.exit_code == 1
    assert "no comments were processed" in result.output
    assert sleeps == []
    assert spawn_calls == []
