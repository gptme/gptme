"""Tests for deferred wake recovery on config repair / PATCH and retry FIFO order."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

flask = pytest.importorskip("flask")

from typing import TYPE_CHECKING

from gptme.config import ChatConfig
from gptme.logmanager import LogManager
from gptme.message import Message
from gptme.server.api_v2 import v2_api
from gptme.server.session_models import SessionManager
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
    while not _subagent_completion_queue.empty():
        _subagent_completion_queue.get_nowait()
    while not _shell_completion_queue.empty():
        _shell_completion_queue.get_nowait()
    _background_jobs.clear()
    getattr(SessionManager, "_degraded_event_wake_stats", {}).clear()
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
