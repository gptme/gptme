"""Tests for deferred wake recovery on config repair / PATCH and retry FIFO order."""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

flask = pytest.importorskip("flask")

from typing import TYPE_CHECKING, Any

from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server import auth as server_auth
from gptme.server.api_v2 import v2_api
from gptme.server.session_models import SessionManager, _config_toml_stat
from gptme.server.session_step import _run_peer_wake_check
from gptme.tools.shell_background import (
    BackgroundJob,
    _background_jobs,
    wake_server_for_completed_jobs,
)
from gptme.tools.shell_background import (
    _completion_queue as _shell_completion_queue,
)
from gptme.tools.subagent.hooks import take_queued_completions
from gptme.tools.subagent.types import (
    _completion_queue as _subagent_completion_queue,
)
from gptme.tools.watch import (
    requeue_watch_event,
    take_queued_watch_events_with_branches,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

_HEADERS = {"Authorization": "Bearer test-token"}


@pytest.fixture
def env_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    monkeypatch.setenv("GPTME_LOGS_HOME", str(logs_dir))
    monkeypatch.setenv("GPTME_SERVER_TOKEN", "test-token")
    # get_server_token() caches the first token it sees in a module global, so
    # an earlier test on the same worker would otherwise decide the token here.
    monkeypatch.setattr(server_auth, "_server_token", None)
    while not _subagent_completion_queue.empty():
        _subagent_completion_queue.get_nowait()
    while not _shell_completion_queue.empty():
        _shell_completion_queue.get_nowait()
    _background_jobs.clear()
    getattr(SessionManager, "_degraded_event_wake_stats", {}).clear()
    getattr(SessionManager, "_repaired_wake_polls", {}).clear()
    yield logs_dir
    while not _subagent_completion_queue.empty():
        _subagent_completion_queue.get_nowait()
    while not _shell_completion_queue.empty():
        _shell_completion_queue.get_nowait()
    _background_jobs.clear()
    getattr(SessionManager, "_degraded_event_wake_stats", {}).clear()


@pytest.fixture
def client(env_logs: Path):
    app = flask.Flask(__name__)
    app.register_blueprint(v2_api)
    return app.test_client()


def _recorder(dispatched: list[str]) -> Callable[..., bool]:
    """A _dispatch_reserved_step stand-in that records the conversation id."""

    def dispatch(conversation_id: str, *args: object, **kwargs: object) -> bool:
        dispatched.append(conversation_id)
        return True

    return dispatch


def _create_conv(logs_dir: Path, cid: str, toml_text: str) -> Path:
    logdir = logs_dir / cid
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "workspace").mkdir(exist_ok=True)
    (logdir / "config.toml").write_text(toml_text, encoding="utf-8")
    mgr = LogManager(
        [Message("system", "sys"), Message("user", "hi")],
        logdir=logdir,
        lock=False,
    )
    mgr.write(sync=True)
    return logdir


def _rewrite_config(logdir: Path, toml_text: str) -> None:
    cfg_path = logdir / "config.toml"
    old_stat = cfg_path.stat()
    cfg_path.write_text(toml_text, encoding="utf-8")
    # Ensure mtime advances even on coarse-granularity filesystems.
    new_ns = max(time.time_ns(), old_stat.st_mtime_ns + 1_000_000)
    os.utime(cfg_path, ns=(new_ns, new_ns))


def _drain_subagent_ids(logdir: Path) -> list[str]:
    return [item[0] for item in take_queued_completions(logdir, play_cues=False)]


def test_patch_config_resets_watch_autowake_to_null(env_logs: Path, client) -> None:
    cid = "patch-reset-null"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nwatch_autowake = false\n',
    )
    resp = client.patch(
        f"/api/v2/conversations/{cid}/config",
        headers=_HEADERS,
        json={"chat": {"watch_autowake": None}},
    )
    assert resp.status_code == 200
    saved = ChatConfig.from_logdir(logdir, create_workspace=False)
    assert saved.watch_autowake is None


def test_patch_config_enabling_watch_autowake_wakes_deferred_watch(
    env_logs: Path, client
) -> None:
    cid = "patch-enable-watch"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nwatch_autowake = false\n',
    )
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        requeue_watch_event(logdir, "w1", "changed", branch="main", status="triggered")
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            resp = client.patch(
                f"/api/v2/conversations/{cid}/config",
                headers=_HEADERS,
                json={"chat": {"watch_autowake": True}},
            )
        assert resp.status_code == 200
        assert dispatched == [cid]
        assert take_queued_watch_events_with_branches(logdir) == []
    finally:
        SessionManager.remove_session(sess.id)


def test_patch_config_resetting_watch_autowake_null_wakes_deferred_subagent(
    env_logs: Path, client
) -> None:
    cid = "patch-null-subagent"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nwatch_autowake = false\n',
    )
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-1", "success", "done", "main")
        )
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            resp = client.patch(
                f"/api/v2/conversations/{cid}/config",
                headers=_HEADERS,
                json={"chat": {"watch_autowake": None}},
            )
        assert resp.status_code == 200
        assert dispatched == [cid]
        assert _drain_subagent_ids(logdir.resolve()) == []
    finally:
        SessionManager.remove_session(sess.id)


def test_patch_config_setting_model_wakes_deferred_watch(
    env_logs: Path, client
) -> None:
    cid = "patch-set-model"
    logdir = _create_conv(env_logs, cid, "[chat]\n")
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        requeue_watch_event(logdir, "w2", "event", branch="main", status="triggered")
        with (
            patch(
                "gptme.server.session_models._resolve_watch_wake_model",
                side_effect=lambda m: m,
            ),
            patch.object(
                SessionManager,
                "_dispatch_reserved_step",
                side_effect=_recorder(dispatched),
            ),
        ):
            resp = client.patch(
                f"/api/v2/conversations/{cid}/config",
                headers=_HEADERS,
                json={"chat": {"model": "openai/gpt-4o"}},
            )
        assert resp.status_code == 200
        assert dispatched == [cid]
        assert take_queued_watch_events_with_branches(logdir) == []
    finally:
        SessionManager.remove_session(sess.id)


def test_patch_config_retry_failure_still_returns_200(env_logs: Path, client) -> None:
    cid = "patch-retry-err"
    _create_conv(env_logs, cid, '[chat]\nmodel = "openai/gpt-4o"\n')
    with patch.object(
        SessionManager,
        "retry_deferred_watch_wakes",
        side_effect=RuntimeError("boom"),
    ):
        resp = client.patch(
            f"/api/v2/conversations/{cid}/config",
            headers=_HEADERS,
            json={"chat": {"watch_autowake": True}},
        )
    assert resp.status_code == 200


def test_patch_config_leaving_autowake_false_skips_retry(
    env_logs: Path, client
) -> None:
    cid = "patch-keep-false"
    _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nwatch_autowake = false\n',
    )
    called: list[str] = []
    with patch.object(
        SessionManager,
        "retry_deferred_watch_wakes",
        side_effect=called.append,
    ):
        resp = client.patch(
            f"/api/v2/conversations/{cid}/config",
            headers=_HEADERS,
            json={"chat": {"watch_autowake": False}},
        )
    assert resp.status_code == 200
    assert called == []


def test_disk_repair_of_degraded_config_wakes_deferred_watch(env_logs: Path) -> None:
    cid = "disk-repair-watch"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n',
    )
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        assert not SessionManager.request_watch_wake(
            cid, Message("system", "watch fired"), branch="main"
        )
        requeue_watch_event(
            logdir, "w3", "watch fired", branch="main", status="triggered"
        )
        _rewrite_config(logdir, '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = 4096\n')
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            _run_peer_wake_check()
        assert dispatched == [cid]
        assert take_queued_watch_events_with_branches(logdir) == []
    finally:
        SessionManager.remove_session(sess.id)


def test_repair_racing_the_degraded_load_is_still_retried(env_logs: Path) -> None:
    """A repair landing between the config load and the stat is not missed."""
    cid = "disk-repair-race"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n',
    )
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    real_load = ChatConfig.load_or_create

    def load_then_repair(path):
        config = real_load(path)
        # The repair lands after this load already read the broken file.
        _rewrite_config(logdir, '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = 4096\n')
        return config

    try:
        with patch.object(ChatConfig, "load_or_create", side_effect=load_then_repair):
            assert not SessionManager.request_watch_wake(
                cid, Message("system", "watch fired"), branch="main"
            )
        requeue_watch_event(
            logdir, "w-race", "watch fired", branch="main", status="triggered"
        )
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            _run_peer_wake_check()
        assert dispatched == [cid]
        assert take_queued_watch_events_with_branches(logdir) == []
    finally:
        SessionManager.remove_session(sess.id)


def test_disk_repair_of_corrupt_toml_wakes_deferred_subagent(env_logs: Path) -> None:
    cid = "disk-repair-subagent"
    logdir = _create_conv(env_logs, cid, "[chat\nmodel = broken\n")
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        assert not SessionManager.request_watch_wake(
            cid, Message("system", "subagent done"), branch="main"
        )
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-2", "success", "ok", "main")
        )
        _rewrite_config(logdir, '[chat]\nmodel = "openai/gpt-4o"\n')
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            _run_peer_wake_check()
        assert dispatched == [cid]
        assert _drain_subagent_ids(logdir.resolve()) == []
    finally:
        SessionManager.remove_session(sess.id)


def test_disk_repair_of_degraded_config_wakes_deferred_shell_job(
    env_logs: Path,
) -> None:
    cid = "disk-repair-shell"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n',
    )
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        job = BackgroundJob(
            id=1,
            command="echo hi",
            process=SimpleNamespace(poll=lambda: 0, returncode=0),
            start_time=time.time(),
            conversation_id=cid,
            branch="main",
            server_session_id=sess.id,
        )
        job.stdout_buffer.append("hi\n")
        _background_jobs[cid] = {1: job}
        _shell_completion_queue.put(job)
        wake_server_for_completed_jobs(cid)
        assert not _shell_completion_queue.empty()

        _rewrite_config(logdir, '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = 4096\n')
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            _run_peer_wake_check()
        assert dispatched == [cid]
        assert _shell_completion_queue.empty()
    finally:
        SessionManager.remove_session(sess.id)


def test_unedited_degraded_config_does_not_reparse_on_monitor_ticks(
    env_logs: Path,
) -> None:
    cid = "disk-no-thrash"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n',
    )
    sess = SessionManager.create_session(cid)
    try:
        SessionManager.request_watch_wake(
            cid, Message("system", "watch"), branch="main"
        )
        requeue_watch_event(logdir, "w4", "watch", branch="main", status="triggered")
        loads = 0
        orig_load = ChatConfig.load_or_create

        def _counting_load(*a, **kw):
            nonlocal loads
            loads += 1
            return orig_load(*a, **kw)

        with patch.object(ChatConfig, "load_or_create", side_effect=_counting_load):
            _run_peer_wake_check()
            _run_peer_wake_check()
        assert loads == 0
        assert len(take_queued_watch_events_with_branches(logdir)) == 1
    finally:
        SessionManager.remove_session(sess.id)


def test_edit_still_broken_re_arms_for_next_repair(env_logs: Path) -> None:
    cid = "disk-broken-then-repaired"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n',
    )
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        assert not SessionManager.request_watch_wake(
            cid, Message("system", "watch"), branch="main"
        )
        requeue_watch_event(logdir, "w5", "watch", branch="main", status="triggered")
        # Edit to a different still-broken config
        _rewrite_config(logdir, '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -99\n')
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            _run_peer_wake_check()
        assert dispatched == []
        assert cid in getattr(SessionManager, "_degraded_event_wake_stats", {})

        # Now actually repair config.toml
        _rewrite_config(logdir, '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = 4096\n')
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            _run_peer_wake_check()
        assert dispatched == [cid]
        assert cid not in getattr(SessionManager, "_degraded_event_wake_stats", {})
    finally:
        SessionManager.remove_session(sess.id)


def test_retry_watch_wake_skips_subagent_and_preserves_fifo(env_logs: Path) -> None:
    cid = "retry-watch-fifo"
    logdir = _create_conv(env_logs, cid, '[chat]\nmodel = "openai/gpt-4o"\n')
    sess = SessionManager.create_session(cid)
    dispatched: list[str] = []
    try:
        requeue_watch_event(logdir, "w6", "watch", branch="main", status="triggered")
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-A", "success", "A", "main")
        )
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-B", "success", "B", "main")
        )
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            SessionManager.retry_deferred_watch_wakes(cid)
        assert dispatched == [cid]
        assert _drain_subagent_ids(logdir.resolve()) == ["sub-A", "sub-B"]
    finally:
        SessionManager.remove_session(sess.id)


def test_retry_failed_subagent_wake_preserves_fifo(env_logs: Path) -> None:
    cid = "retry-failed-subagent-fifo"
    logdir = _create_conv(
        env_logs,
        cid,
        '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n',
    )
    sess = SessionManager.create_session(cid)
    try:
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-A", "success", "A", "main")
        )
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-B", "success", "B", "main")
        )
        SessionManager.retry_deferred_watch_wakes(cid)
        assert _drain_subagent_ids(logdir.resolve()) == ["sub-A", "sub-B"]
    finally:
        SessionManager.remove_session(sess.id)


@pytest.mark.parametrize(
    ("accepted", "expected"),
    [(False, ["sub-A", "sub-B", "sub-C"]), (True, ["sub-B", "sub-C"])],
)
def test_retry_keeps_fifo_when_a_completion_arrives_mid_retry(
    env_logs: Path, accepted: bool, expected: list[str]
) -> None:
    """A producer queuing between the take and the requeue must not jump ahead."""
    cid = "retry-producer-race-fifo"
    logdir = _create_conv(env_logs, cid, '[chat]\nmodel = "openai/gpt-4o"\n')
    sess = SessionManager.create_session(cid)

    def put(agent_id: str) -> None:
        _subagent_completion_queue.put(
            (logdir.resolve(), agent_id, "success", agent_id, "main")
        )

    def take_then_produce(*args: Any, **kwargs: Any) -> list:
        taken = take_queued_completions(*args, **kwargs)
        put("sub-C")
        return taken

    try:
        put("sub-A")
        put("sub-B")
        with (
            patch(
                "gptme.tools.subagent.hooks.take_queued_completions",
                side_effect=take_then_produce,
            ),
            patch.object(SessionManager, "request_watch_wake", return_value=accepted),
        ):
            SessionManager.retry_deferred_watch_wakes(cid)
        assert _drain_subagent_ids(logdir.resolve()) == expected
    finally:
        SessionManager.remove_session(sess.id)


def test_signature_sees_same_size_rewrite_with_unchanged_stat(
    env_logs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-size in-place edit inside the timestamp granularity still differs."""
    logdir = _create_conv(env_logs, "sig-content", "[chat]\nmax_tokens = -5\n")
    cfg = logdir / "config.toml"
    before = _config_toml_stat(logdir)
    frozen = cfg.stat()
    cfg.write_text("[chat]\nmax_tokens = 50\n", encoding="utf-8")  # same length
    assert cfg.stat().st_size == frozen.st_size
    # A coarse-timestamp filesystem reports identical stat fields for the edit.
    monkeypatch.setattr("pathlib.Path.stat", lambda self, **kw: frozen)
    after = _config_toml_stat(logdir)
    assert before is not None and after is not None
    assert before[:4] == after[:4]
    assert before != after


def _degrade_then_repair(env_logs: Path, cid: str) -> tuple[Path, Any]:
    logdir = _create_conv(
        env_logs, cid, '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = -1\n'
    )
    sess = SessionManager.create_session(cid)
    assert not SessionManager.request_watch_wake(
        cid, Message("system", "watch fired"), branch="main"
    )
    _rewrite_config(logdir, '[chat]\nmodel = "openai/gpt-4o"\nmax_tokens = 4096\n')
    return logdir, sess


def test_event_queued_after_the_repair_poll_is_still_delivered(
    env_logs: Path,
) -> None:
    """The failing caller records the marker before it queues its event."""
    cid = "repair-before-queue"
    logdir, sess = _degrade_then_repair(env_logs, cid)
    dispatched: list[str] = []
    try:
        with patch.object(
            SessionManager,
            "_dispatch_reserved_step",
            side_effect=_recorder(dispatched),
        ):
            _run_peer_wake_check()  # repair seen, nothing queued yet
            assert dispatched == []
            assert cid in SessionManager._degraded_event_wake_stats
            # The subagent now finishes queueing the completion it deferred.
            _subagent_completion_queue.put(
                (logdir.resolve(), "sub-late", "success", "late", "main")
            )
            _run_peer_wake_check()
        assert dispatched == [cid]
        assert cid not in SessionManager._degraded_event_wake_stats
    finally:
        SessionManager.remove_session(sess.id)


def test_repaired_marker_is_dropped_after_bounded_empty_polls(env_logs: Path) -> None:
    cid = "repair-bounded"
    _logdir, sess = _degrade_then_repair(env_logs, cid)
    try:
        for _ in range(SessionManager._REPAIRED_WAKE_MAX_POLLS):
            assert cid in SessionManager._degraded_event_wake_stats
            _run_peer_wake_check()
        assert cid not in SessionManager._degraded_event_wake_stats
        assert cid not in SessionManager._repaired_wake_polls
    finally:
        SessionManager.remove_session(sess.id)


def test_cleared_unreadable_marker_leaves_no_poll_counter(env_logs: Path) -> None:
    """A marker recorded for an unreadable config.toml holds None.

    When the retry clears it, "marker removed" must not read as "marker still
    holds None", or a poll counter is left behind for a conversation with no
    marker.
    """
    cid = "repair-unreadable-marker"
    logdir, sess = _degrade_then_repair(env_logs, cid)
    try:
        SessionManager._degraded_event_wake_stats[cid] = None

        def wake_gets_past_the_config_check(conversation_id: str) -> None:
            SessionManager._degraded_event_wake_stats.pop(conversation_id, None)

        with patch.object(
            SessionManager,
            "retry_deferred_watch_wakes",
            side_effect=wake_gets_past_the_config_check,
        ):
            _run_peer_wake_check()
        assert cid not in SessionManager._degraded_event_wake_stats
        assert cid not in SessionManager._repaired_wake_polls
    finally:
        SessionManager.remove_session(sess.id)


def test_failed_repair_retry_keeps_the_marker_for_the_next_tick(
    env_logs: Path,
) -> None:
    cid = "repair-retry-raises"
    _logdir, sess = _degrade_then_repair(env_logs, cid)
    try:
        with patch.object(
            SessionManager,
            "retry_deferred_watch_wakes",
            side_effect=OSError("queue file unreadable"),
        ):
            _run_peer_wake_check()
        assert cid in SessionManager._degraded_event_wake_stats
    finally:
        SessionManager.remove_session(sess.id)


def test_concurrent_retries_do_not_deliver_subagents_out_of_order(
    env_logs: Path,
) -> None:
    cid = "retry-concurrent-fifo"
    logdir = _create_conv(env_logs, cid, '[chat]\nmodel = "openai/gpt-4o"\n')
    sess = SessionManager.create_session(cid)
    delivered: list[str] = []
    in_first_attempt = threading.Event()
    release_first = threading.Event()
    calls = 0

    def wake(conversation_id: str, message: Message, **kwargs: object) -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            in_first_attempt.set()
            release_first.wait(timeout=10)
            return False  # conversation busy: the first attempt fails
        delivered.append(message.content)
        return True

    try:
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-A", "success", "A", "main")
        )
        _subagent_completion_queue.put(
            (logdir.resolve(), "sub-B", "success", "B", "main")
        )
        with patch.object(SessionManager, "request_watch_wake", side_effect=wake):
            first = threading.Thread(
                target=SessionManager.retry_deferred_watch_wakes, args=(cid,)
            )
            first.start()
            assert in_first_attempt.wait(timeout=10)
            second = threading.Thread(
                target=SessionManager.retry_deferred_watch_wakes, args=(cid,)
            )
            second.start()
            time.sleep(0.3)  # an unserialized second retry would deliver B now
            release_first.set()
            first.join(timeout=10)
            second.join(timeout=10)
        assert len(delivered) == 1 and "sub-A" in delivered[0]
        assert _drain_subagent_ids(logdir.resolve()) == ["sub-B"]
    finally:
        release_first.set()
        SessionManager.remove_session(sess.id)


def test_eviction_keeps_the_retry_lock_a_retry_may_still_hold(
    env_logs: Path,
) -> None:
    """Eviction must not replace a lock a retry holds, or two retries overlap."""
    cid = "retry-lock-survives-eviction"
    logdir = _create_conv(env_logs, cid, '[chat]\nmodel = "openai/gpt-4o"\n')
    in_retry = threading.Event()
    release = threading.Event()
    locks_seen: list[object] = []

    def slow_locked(conversation_id: str) -> None:
        locks_seen.append(SessionManager._retry_wake_locks[conversation_id])
        in_retry.set()
        release.wait(timeout=10)

    try:
        with patch.object(
            SessionManager,
            "_retry_deferred_watch_wakes_locked",
            side_effect=slow_locked,
        ):
            first = threading.Thread(
                target=SessionManager.retry_deferred_watch_wakes, args=(cid,)
            )
            first.start()
            assert in_retry.wait(timeout=10)
            SessionManager._evict_idle_conversation_state(cid, logdir)
            # A retry arriving after eviction must queue behind the holder.
            second = threading.Thread(
                target=SessionManager.retry_deferred_watch_wakes, args=(cid,)
            )
            second.start()
            time.sleep(0.3)
            assert len(locks_seen) == 1  # second is blocked on the same lock
            release.set()
            first.join(timeout=10)
            second.join(timeout=10)
        assert len(locks_seen) == 2 and locks_seen[0] is locks_seen[1]
    finally:
        release.set()
