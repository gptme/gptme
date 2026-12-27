"""Regression tests for server wake admission on degraded/unreadable config.toml.

When a conversation's config.toml is degraded (invalid saved values dropped,
_degraded=True) or unreadable/corrupt (_logdir=None), step() refuses to execute.
The server wake admission paths (request_watch_wake, request_shell_wake,
request_peer_wake, and flush_pending_wakes) must refuse *before* draining queued
progress/watch/subagent/peer inputs into conversation.jsonl or clearing stop
flags, so queued events stay intact and deliver cleanly once config.toml is
repaired.
"""

from __future__ import annotations

import unittest.mock
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("flask")

import gptme.dirs as dirs
import gptme.logmanager.manager as lm_mod
import gptme.server.session_models as sm_mod
import gptme.server.session_step as step_mod
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.prompt_queue import queue_prompt
from gptme.server.session_models import SessionManager
from gptme.tools.subagent.types import _completion_queue, _progress_queue
from gptme.tools.watch import (
    requeue_watch_event,
    take_queued_watch_events_with_branches,
)

if TYPE_CHECKING:
    from pathlib import Path

DEGRADED_TOML = "[chat]\nmax_tokens = -1\nwatch_autowake = true\n"
CORRUPT_TOML = "watch_autowake = false\n[chat\nbroken = !!!\n"
VALID_TOML = '[chat]\nmodel = "local/test"\nwatch_autowake = true\n'


@pytest.fixture
def logs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(dirs, "get_logs_dir", lambda: logs)
    monkeypatch.setattr(lm_mod, "get_logs_dir", lambda: logs)
    monkeypatch.setattr(step_mod, "get_logs_dir", lambda: logs)
    monkeypatch.setattr(sm_mod, "_resolve_watch_wake_model", lambda _m: "local/test")
    return logs


def _make_conv(logs: Path, cid: str, config_toml: str) -> Path:
    logdir = logs / cid
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "workspace").mkdir(exist_ok=True)
    (logdir / "config.toml").write_text(config_toml, encoding="utf-8")
    mgr = LogManager.load(
        logdir=logdir, initial_msgs=[Message("system", "sys")], create=True
    )
    mgr.write(sync=True)
    return logdir


def _drain_queue(q) -> list:
    items = []
    while not q.empty():
        items.append(q.get_nowait())
    return items


@pytest.mark.parametrize(
    ("label", "config_toml"),
    [("degraded", DEGRADED_TOML), ("corrupt", CORRUPT_TOML)],
    ids=["degraded", "corrupt"],
)
def test_watch_wake_defers_without_draining_on_bad_config(
    logs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    config_toml: str,
) -> None:
    cid = f"watch-{label}"
    logdir = _make_conv(logs_dir, cid, config_toml)
    session = SessionManager.create_session(cid)
    session.interrupted = True
    session.shell_wake_stopped = True
    started = unittest.mock.MagicMock(return_value=True)
    monkeypatch.setattr(step_mod, "_start_step_thread", started)
    _progress_queue.put((logdir.resolve(), "sub-1", "50% done"))

    try:
        woke = SessionManager.request_watch_wake(
            cid, Message("system", "Watch w1 fired"), branch="main"
        )
        assert woke is False
        started.assert_not_called()
        msgs = list(LogManager.load(cid, lock=False).log.messages)
        assert len(msgs) == 1
        assert session.interrupted is True
        assert session.shell_wake_stopped is True
        assert session.generating is False
        left = _drain_queue(_progress_queue)
        assert any(entry[1] == "sub-1" for entry in left)
    finally:
        _drain_queue(_progress_queue)
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize(
    ("label", "config_toml"),
    [("degraded", DEGRADED_TOML), ("corrupt", CORRUPT_TOML)],
    ids=["degraded", "corrupt"],
)
def test_shell_wake_defers_without_draining_on_bad_config(
    logs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    config_toml: str,
) -> None:
    cid = f"shell-{label}"
    logdir = _make_conv(logs_dir, cid, config_toml)
    session = SessionManager.create_session(cid)
    started = unittest.mock.MagicMock(return_value=True)
    monkeypatch.setattr(step_mod, "_start_step_thread", started)
    _progress_queue.put((logdir.resolve(), "sub-2", "75% done"))

    try:
        woke = SessionManager.request_shell_wake(
            cid,
            Message("system", "Job j1 exited 0"),
            branch="main",
            session_id=session.id,
        )
        assert woke is False
        started.assert_not_called()
        msgs = list(LogManager.load(cid, lock=False).log.messages)
        assert len(msgs) == 1
        assert session.generating is False
        left = _drain_queue(_progress_queue)
        assert any(entry[1] == "sub-2" for entry in left)
    finally:
        _drain_queue(_progress_queue)
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize(
    ("label", "config_toml"),
    [("degraded", DEGRADED_TOML), ("corrupt", CORRUPT_TOML)],
    ids=["degraded", "corrupt"],
)
def test_peer_wake_defers_without_draining_prompt_queue_on_bad_config(
    logs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    config_toml: str,
) -> None:
    cid = f"peer-{label}"
    logdir = _make_conv(logs_dir, cid, config_toml)
    session = SessionManager.create_session(cid)
    started = unittest.mock.MagicMock(return_value=True)
    monkeypatch.setattr(step_mod, "_start_step_thread", started)
    queue_prompt(logdir, "hello from peer", peer_sender="other-conv")

    try:
        woke = SessionManager.request_peer_wake(cid, branch="main")
        assert woke is False
        started.assert_not_called()
        assert (logdir / "prompt-queue.jsonl").exists()
        msgs = list(LogManager.load(cid, lock=False).log.messages)
        assert len(msgs) == 1
        assert session.writer_manager is None
        assert session.generating is False
    finally:
        SessionManager.remove_session(session.id)


def test_retry_deferred_watch_wakes_requeues_events_on_bad_config(
    logs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cid = "flush-degraded"
    logdir = _make_conv(logs_dir, cid, DEGRADED_TOML)
    resolved = logdir.resolve()
    session = SessionManager.create_session(cid)
    started = unittest.mock.MagicMock(return_value=True)
    monkeypatch.setattr(step_mod, "_start_step_thread", started)

    requeue_watch_event(resolved, "w-9", "file changed", branch="main", status="fired")
    _completion_queue.put((resolved, "sub-9", "success", "done", "main"))

    try:
        SessionManager.retry_deferred_watch_wakes(cid)
        started.assert_not_called()
        msgs = list(LogManager.load(cid, lock=False).log.messages)
        assert len(msgs) == 1
        watch_left = take_queued_watch_events_with_branches(resolved)
        assert len(watch_left) == 1
        assert watch_left[0][0] == "w-9"
        comp_left = _drain_queue(_completion_queue)
        assert any(entry[1] == "sub-9" for entry in comp_left)
    finally:
        take_queued_watch_events_with_branches(resolved)
        _drain_queue(_completion_queue)
        SessionManager.remove_session(session.id)


@pytest.mark.parametrize(
    ("label", "config_toml"),
    [("degraded", DEGRADED_TOML), ("corrupt", CORRUPT_TOML)],
    ids=["degraded", "corrupt"],
)
def test_peer_and_watch_deliver_after_config_repair(
    logs_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    config_toml: str,
) -> None:
    started = unittest.mock.MagicMock(return_value=True)
    monkeypatch.setattr(step_mod, "_start_step_thread", started)

    cid_p = f"repair-peer-{label}"
    logdir_p = _make_conv(logs_dir, cid_p, config_toml)
    sess_p = SessionManager.create_session(cid_p)
    queue_prompt(logdir_p, "deliver after repair", peer_sender="other-conv")
    try:
        assert SessionManager.request_peer_wake(cid_p, branch="main") is False
        assert (logdir_p / "prompt-queue.jsonl").exists()

        (logdir_p / "config.toml").write_text(VALID_TOML, encoding="utf-8")
        assert SessionManager.request_peer_wake(cid_p, branch="main") is True
        assert not (logdir_p / "prompt-queue.jsonl").exists()
        msgs = [m.content for m in LogManager.load(cid_p, lock=False).log.messages]
        assert any("deliver after repair" in c for c in msgs)
        assert started.call_count == 1
    finally:
        SessionManager.remove_session(sess_p.id)

    cid_w = f"repair-watch-{label}"
    logdir_w = _make_conv(logs_dir, cid_w, config_toml)
    sess_w = SessionManager.create_session(cid_w)
    _progress_queue.put((logdir_w.resolve(), "sub-r", "90% done"))
    try:
        assert (
            SessionManager.request_watch_wake(
                cid_w, Message("system", "Watch r1 fired"), branch="main"
            )
            is False
        )
        assert len(list(LogManager.load(cid_w, lock=False).log.messages)) == 1

        (logdir_w / "config.toml").write_text(VALID_TOML, encoding="utf-8")
        assert (
            SessionManager.request_watch_wake(
                cid_w, Message("system", "Watch r1 fired"), branch="main"
            )
            is True
        )
        msgs = [m.content for m in LogManager.load(cid_w, lock=False).log.messages]
        assert any("90% done" in c for c in msgs)
        assert any("Watch r1 fired" in c for c in msgs)
        assert started.call_count == 2
    finally:
        _drain_queue(_progress_queue)
        SessionManager.remove_session(sess_w.id)
